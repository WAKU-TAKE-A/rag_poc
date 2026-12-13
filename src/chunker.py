import json
import os
import re
from src.models import ChunkMetadata
from src.logger import logger
from src.config import project_path
from src.input_scan import is_within, relative_posix

def _split_text_by_chars(text: str, max_chars: int) -> list[str]:
    """長すぎるテキストを句点（。）や改行で分割する最終フォールバック。"""
    if len(text) <= max_chars:
        return [text]

    parts = []
    remaining = text

    while len(remaining) > max_chars:
        # max_chars以内で最後の句点（。）を探す
        split_pos = remaining.rfind("。", 0, max_chars)
        if split_pos == -1:
            # 句点がなければ最後の改行を探す
            split_pos = remaining.rfind("\n", 0, max_chars)
        if split_pos == -1:
            # 改行もなければ最後のスペースを探す
            split_pos = remaining.rfind(" ", 0, max_chars)
        if split_pos == -1:
            # どれもなければ max_chars で強制的に切る
            split_pos = max_chars - 1

        parts.append(remaining[:split_pos + 1].strip())
        remaining = remaining[split_pos + 1:].strip()

    if remaining:
        parts.append(remaining)

    return parts

def _split_by_heading(text: str, level: int) -> list[dict]:
    """テキストを指定レベルの見出しで分割する。
    戻り値: [{"heading": str, "text": str}, ...]
    見出しが見つからなければ、元のテキスト1つだけを返す。
    """
    pattern = re.compile(r"^(#{" + str(level) + r"})\s+(.*)$", re.MULTILINE)

    matches = list(pattern.finditer(text))
    if not matches:
        return [{"heading": None, "text": text}]

    parts = []
    # 最初の見出しの前にテキストがあれば、それも保持する
    if matches[0].start() > 0:
        before_text = text[:matches[0].start()].strip()
        if before_text:
            parts.append({"heading": None, "text": before_text})

    for i, match in enumerate(matches):
        heading_text = match.group(2).strip()
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        if section_text:
            parts.append({"heading": heading_text, "text": section_text})

    return parts

def _recursive_split(text: str, current_level: int, max_level: int, max_chars: int) -> list[str]:
    """見出しレベルを段階的に掘り下げて分割し、最後は文字数で分割する再帰関数。

    ## で分割（chunk_level）→ 1000文字超えたら ###で再分割
    → まだ超えてたら #### → ##### → 最終的に文字数で強制分割
    """
    # もう十分短ければそのまま返す
    if len(text) <= max_chars:
        return [text]

    # まだ掘れる見出しレベルがあれば、そのレベルで分割を試みる
    if current_level <= max_level:
        sub_parts = _split_by_heading(text, current_level)

        # 見出しが見つからなかった場合（1つだけで heading=None）
        if len(sub_parts) == 1 and sub_parts[0]["heading"] is None:
            # 次のレベルを試す
            return _recursive_split(text, current_level + 1, max_level, max_chars)

        # 見出しで分割できた場合、各パートを再帰的にさらに処理
        result = []
        for part in sub_parts:
            result.extend(_recursive_split(part["text"], current_level + 1, max_level, max_chars))
        return result

    # 見出しレベルを使い切った場合、文字数で強制分割（最終フォールバック）
    return _split_text_by_chars(text, max_chars)

def _is_heading_only(text: str) -> bool:
    """本文がなく見出し行だけのテキストか。

    空行は無視する。本文のある短いチャンク（注意書き等）は False になり、
    決して抑制対象にならない。
    """
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return bool(lines) and all(re.match(r"^#{1,6}\s+\S", line) for line in lines)


def _merge_heading_only_chunks(chunks: list[dict]) -> list[dict]:
    """見出しのみのチャンクを単独で残さず、隣のチャンクへ結合する。

    見出しテキスト自体は情報なので捨てない。次チャンクがあればその冒頭へ、
    文書末尾なら前チャンクの末尾へ付ける。文書全体が見出しのみなら保持する。
    chunk_id は元のものを維持する（結合で消えた番号は欠番になるが一意性は保たれる）。
    """
    if len(chunks) <= 1:
        return chunks
    merged = []
    pending = []  # 次チャンク冒頭へ付ける見出しテキスト
    for chunk in chunks:
        if _is_heading_only(chunk["text"]):
            pending.append(chunk["text"].strip())
            continue
        if pending:
            chunk = dict(chunk)
            chunk["text"] = "\n\n".join(pending + [chunk["text"].strip()])
            pending = []
        merged.append(chunk)
    if pending:
        if merged:
            merged[-1] = dict(merged[-1])
            merged[-1]["text"] = "\n\n".join(
                [merged[-1]["text"].strip()] + pending
            )
        else:
            # 全チャンクが見出しのみ: 情報保持のため元のまま返す
            return chunks
    return merged


def chunk_markdown(md_path: str, output_dir: str = "chunks", chunk_level: int = 2, chunk_max_chars: int = 0) -> str:
    logger.info(f"Chunking {md_path} at heading level {chunk_level}...")
    if chunk_max_chars > 0:
        logger.info(f"Adaptive split enabled: max {chunk_max_chars} chars per chunk (heading cascade ### -> #### -> ##### -> char split).")

    abs_output_dir = project_path(output_dir) if not os.path.isabs(output_dir) else output_dir
    with open(md_path, "r", encoding="utf-8") as f:
        lines = f.readlines()
        
    chunks = []
    current_heading = "Document Start"
    current_path = []
    current_text = []
    chunk_counter = 1
    
    filename = os.path.basename(md_path)
    # parsed/ 配下なら相対パスを識別子にする（parsed/sub/doc.md ->
    # source_file="sub/doc.md", chunk_id="sub/doc.md-chunk-1"）。
    # 直下は従来どおり "doc.md" / "doc.md-chunk-1" で後方互換。
    # parsed/ 外のファイルは従来どおりファイル名のみ。
    parsed_root = project_path("parsed")
    if is_within(md_path, parsed_root):
        source_file = relative_posix(os.path.abspath(md_path), parsed_root)
        rel_dir = os.path.dirname(os.path.relpath(os.path.abspath(md_path), parsed_root))
    else:
        source_file = filename
        rel_dir = ""
    
    heading_pattern = re.compile(r"^(#{1,6})\s+(.*)$")
    
    def save_chunk():
        nonlocal chunk_counter, current_text, current_heading, current_path
        text = "".join(current_text).strip()
        if text:
            # 適応的分割：まず下位の見出しで分割を試み、最後に文字数分割
            if chunk_max_chars > 0 and len(text) > chunk_max_chars:
                # chunk_level の次のレベル（例: ##なら###）から掘り下げ開始
                start_level = chunk_level + 1
                max_level = 5  # ##### まで
                sub_texts = _recursive_split(text, start_level, max_level, chunk_max_chars)
                if len(sub_texts) > 1:
                    logger.info(f"  Chunk '{current_heading[:30]}...' ({len(text)} chars) -> split into {len(sub_texts)} sub-chunks.")
            else:
                sub_texts = [text]

            for i, sub_text in enumerate(sub_texts):
                suffix = f"-{i+1}" if len(sub_texts) > 1 else ""
                chunk = ChunkMetadata(
                    chunk_id=f"{source_file}-chunk-{chunk_counter}{suffix}",
                    source_file=source_file,
                    heading=current_heading,
                    heading_level=len(current_path) if current_path else 0,
                    section_path=current_path.copy(),
                    text=sub_text
                )
                chunks.append(chunk.model_dump())
            chunk_counter += 1
        current_text = []

    for line in lines:
        match = heading_pattern.match(line)
        if match:
            level = len(match.group(1))
            heading_text = match.group(2).strip()
            
            if level <= chunk_level:
                save_chunk()
                current_heading = heading_text
                current_path = current_path[:level-1] + [heading_text]
                current_text.append(line)
            else:
                current_text.append(line)
        else:
            current_text.append(line)
            
    save_chunk()

    chunks = _merge_heading_only_chunks(chunks)

    # parsed/ の相対パスを chunks/ へミラー配置（同名衝突回避）
    abs_output_dir = os.path.join(abs_output_dir, rel_dir)
    os.makedirs(abs_output_dir, exist_ok=True)
    name, _ = os.path.splitext(filename)
    output_path = os.path.join(abs_output_dir, f"{name}.json")
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
        
    logger.info(f"Saved {len(chunks)} chunks to {output_path}")
    return output_path
