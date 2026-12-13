import os
# Fix for Windows symlink error in huggingface_hub
os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"

from concurrent.futures import ProcessPoolExecutor

from src.logger import logger
from src.config import load_config, project_path
from src.input_scan import is_within

# DocumentConverter は生成のたびにレイアウト解析モデル等をロードするため、
# プロセス内で再利用する（実測: 分割パースで約18%短縮、ピークメモリも減少）。
# do_ocr が変われば別インスタンスを使う。
_converter_cache = {}


def _get_converter(do_ocr: bool):
    if do_ocr not in _converter_cache:
        from docling.document_converter import DocumentConverter
        from docling.datamodel.base_models import InputFormat

        converter = DocumentConverter()
        if InputFormat.PDF in converter.format_to_options:
            converter.format_to_options[InputFormat.PDF].pipeline_options.do_ocr = do_ocr
        _converter_cache[do_ocr] = converter
    return _converter_cache[do_ocr]


def convert_to_markdown(input_path: str, output_dir: str = "parsed") -> str:
    logger.info(f"Starting parsing of {input_path}...")

    config = load_config()
    do_ocr = bool(config.get("do_ocr", False))
    logger.info(f"OCR enabled from config: {do_ocr}")

    converter = _get_converter(do_ocr)
    result = converter.convert(input_path)
    md_content = result.document.export_to_markdown()

    abs_output_dir = project_path(output_dir) if not os.path.isabs(output_dir) else output_dir
    filename = os.path.basename(input_path)
    name, _ = os.path.splitext(filename)
    # input/ 配下のファイルは相対パスをミラー配置する
    # （input/sub/doc.pdf -> parsed/sub/doc.md）。別フォルダの同名ファイルが
    # 衝突しない。直下ファイルは従来どおり parsed/doc.md。
    input_root = project_path("input")
    if is_within(input_path, input_root):
        rel_dir = os.path.dirname(os.path.relpath(os.path.abspath(input_path), input_root))
        abs_output_dir = os.path.join(abs_output_dir, rel_dir)
    os.makedirs(abs_output_dir, exist_ok=True)
    output_path = os.path.join(abs_output_dir, f"{name}.md")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    logger.info(f"Saved parsed markdown to {output_path}")
    return output_path


def resolve_parse_workers(configured, cpu_count=None) -> int:
    """parse_workers 設定を実効ワーカー数に解決する。

    0（または未設定・None）は自動: min(3, cpu_count // 2)、最低1。
    ワーカー1つで約2GBのメモリを使うため、16GB機（OS等で約8GB使用想定）
    でも収まるよう自動の上限は3（10コアなら3）。明示指定はそのまま尊重する。
    正の値はそのまま使う（明示指定を尊重する）。
    """
    try:
        configured = int(configured) if configured is not None else 0
    except (TypeError, ValueError):
        configured = 0
    if configured > 0:
        return configured
    if cpu_count is None:
        cpu_count = os.cpu_count() or 1
    return max(1, min(3, cpu_count // 2))


def _convert_one(input_path: str):
    """並列ワーカー用。例外を文字列化して返し、全体を止めない。"""
    try:
        return (input_path, convert_to_markdown(input_path), None)
    except Exception as e:  # ワーカー境界を越えるため文字列で返す
        return (input_path, None, f"{type(e).__name__}: {e}")


def convert_files_parallel(input_files, workers: int):
    """複数ファイルをパースし、入力順の [(file, parsed_path, error), ...] を返す。

    workers<=1 または1ファイルなら逐次実行（Converter再利用のみ）。
    workers>1 は ProcessPoolExecutor でファイル単位に並列化し、各ワーカー
    プロセスが自分の Converter を1回だけ生成して再利用する。
    1ファイルの失敗は error に入れて返し、他ファイルの処理は続ける。
    """
    files = list(input_files)
    if workers <= 1 or len(files) <= 1:
        return [_convert_one(f) for f in files]
    logger.info(f"Parsing {len(files)} files with {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as executor:
        # map は入力順を保つため、結果の順序は決定論的になる
        return list(executor.map(_convert_one, files))


def split_pdf(input_path: str, pages_per_file: int = 20, output_dir: str = "input") -> list[str]:
    from pypdf import PdfReader, PdfWriter

    if pages_per_file <= 0:
        raise ValueError("pages_per_file must be greater than 0.")

    logger.info(f"Splitting {input_path} every {pages_per_file} pages...")

    reader = PdfReader(input_path)
    total_pages = len(reader.pages)

    filename = os.path.basename(input_path)
    name, ext = os.path.splitext(filename)

    output_files = []

    abs_output_dir = project_path(output_dir) if not os.path.isabs(output_dir) else output_dir
    # input/ 配下のPDFは、パートを元ファイルと同じサブフォルダへ出す。
    # 別フォルダの同名PDFのパート同士が衝突せず、sync の列挙範囲
    # （input_depth）にも元ファイルと同じ深さで入る。
    input_root = project_path("input")
    if is_within(input_path, input_root):
        abs_output_dir = os.path.dirname(os.path.abspath(input_path))
    os.makedirs(abs_output_dir, exist_ok=True)

    for start in range(0, total_pages, pages_per_file):
        writer = PdfWriter()
        end = min(start + pages_per_file, total_pages)

        for page_idx in range(start, end):
            writer.add_page(reader.pages[page_idx])

        output_filename = f"{name}_part{start // pages_per_file + 1}{ext}"
        output_path = os.path.join(abs_output_dir, output_filename)

        with open(output_path, "wb") as f:
            writer.write(f)

        logger.info(f"Saved {output_path} (Pages {start+1} to {end})")
        output_files.append(output_path)

    # Rename original file to avoid re-processing by sync
    org_path = input_path + ".org"
    try:
        os.rename(input_path, org_path)
        logger.info(f"Renamed original file {input_path} to {org_path}")
    except Exception as e:
        logger.warning(f"Failed to rename original file {input_path}: {e}")

    return output_files
