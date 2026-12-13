import argparse
import sys
import os
import json
# Imports from src are deferred to function level to allow running without heavy dependencies.
from src.logger import logger
from src.state import StateTracker, calculate_file_hash, calculate_dict_hash
from src.config import load_config, project_path
from src import config as config_module

def positive_int(value):
    int_value = int(value)
    if int_value <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return int_value

def non_negative_int(value):
    int_value = int(value)
    if int_value < 0:
        raise argparse.ArgumentTypeError("Value must be a non-negative integer.")
    return int_value

def score_value(value):
    float_value = float(value)
    if not -1.0 <= float_value <= 1.0:
        raise argparse.ArgumentTypeError("Score must be between -1.0 and 1.0.")
    return float_value

def input_depth_value(value):
    from src.input_scan import validate_input_depth
    try:
        return validate_input_depth(int(value))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError(
            "input_depth must be an integer >= -1 (0=top only, 1=one level, -1=unlimited).")

def _configured_input_depth(config):
    from src.input_scan import DEFAULT_INPUT_DEPTH, validate_input_depth
    return validate_input_depth(config.get("input_depth", DEFAULT_INPUT_DEPTH))

def heading_level(value):
    int_value = positive_int(value)
    if int_value > 6:
        raise argparse.ArgumentTypeError("Heading level must be between 1 and 6.")
    return int_value

def parse_cmd(args):
    from src.parser import convert_to_markdown
    failures = 0
    if os.path.isdir(args.file):
        from src.input_scan import collect_files
        try:
            depth = _configured_input_depth(load_config())
        except ValueError as e:
            logger.error(str(e))
            return 2
        files = collect_files(args.file, depth=depth)

        if not files:
            logger.error(f"No supported files found in directory: {args.file}")
            return 1

        logger.info(f"Found {len(files)} files to parse in directory: {args.file}")
        for f in files:
            try:
                convert_to_markdown(f)
            except Exception as e:
                logger.error(f"Error parsing {f}: {e}")
                failures += 1
    else:
        try:
            convert_to_markdown(args.file)
        except Exception as e:
            logger.error(f"Error parsing {args.file}: {e}")
            failures += 1
    return 1 if failures else 0

def chunk_cmd(args):
    from src.chunker import chunk_markdown
    failures = 0
    config = load_config()
    chunk_level = config.get("chunk_level", 2)
    chunk_max_chars = config.get("chunk_max_chars", 0)
    if args.level:
        chunk_level = args.level

    if os.path.isdir(args.file):
        from src.input_scan import collect_files
        try:
            depth = _configured_input_depth(config)
        except ValueError as e:
            logger.error(str(e))
            return 2
        files = collect_files(args.file, depth=depth, extensions=(".md",))
        if not files:
            logger.error(f"No .md files found in directory: {args.file}")
            return 1

        logger.info(f"Found {len(files)} markdown files to chunk in directory: {args.file}")
        for f in files:
            try:
                chunk_markdown(f, chunk_level=chunk_level, chunk_max_chars=chunk_max_chars)
            except Exception as e:
                logger.error(f"Error chunking {f}: {e}")
                failures += 1
    else:
        try:
            chunk_markdown(args.file, chunk_level=chunk_level, chunk_max_chars=chunk_max_chars)
        except Exception as e:
            logger.error(f"Error chunking {args.file}: {e}")
            failures += 1
    return 1 if failures else 0

def embed_cmd(args):
    from src.embedder import embed_chunks
    from src.searcher import index_all_chunks
    files_embedded = False
    failures = 0

    if os.path.isdir(args.file):
        from src.input_scan import collect_files
        try:
            depth = _configured_input_depth(load_config())
        except ValueError as e:
            logger.error(str(e))
            return 2
        files = collect_files(args.file, depth=depth, extensions=(".json",))
        if not files:
            logger.error(f"No .json files found in directory: {args.file}")
            return 1

        logger.info(f"Found {len(files)} JSON files to embed in directory: {args.file}")
        for f in files:
            try:
                if embed_chunks(f, force=args.force):
                    files_embedded = True
                else:
                    logger.error(f"Embedding failed for {f}")
                    failures += 1
            except Exception as e:
                logger.error(f"Error embedding {f}: {e}")
                failures += 1
    else:
        try:
            if embed_chunks(args.file, force=args.force):
                files_embedded = True
            else:
                logger.error(f"Embedding failed for {args.file}")
                failures += 1
        except Exception as e:
            logger.error(f"Error embedding {args.file}: {e}")
            failures += 1

    if files_embedded:
        logger.info("Updating search index after embedding updates...")
        index_all_chunks()
    return 1 if failures else 0

def sync_cmd(args):
    from src.parser import convert_to_markdown, split_pdf
    from src.chunker import chunk_markdown
    from src.embedder import embed_chunks
    from src.searcher import index_all_chunks

    tracker = StateTracker()

    config = load_config()

    # 1. Handle Configuration Changes
    current_config_hash = calculate_dict_hash(config)
    last_config = tracker.state.get("config", {})
    critical_keys = ["chunk_level", "chunk_max_chars", "do_ocr", "pdf_split_pages",
                     "embedding_provider", "embedding_model"]
    critical_changed = False

    if last_config:
        for key in critical_keys:
            if config.get(key) != last_config.get(key):
                critical_changed = True
                break

    if critical_changed and not getattr(args, "rebuild", False):
        logger.warning(
            "Configuration affecting chunks/parsing/embedding has changed (e.g. chunk_level, chunk_max_chars, do_ocr, pdf_split_pages, embedding_provider, or embedding_model). "
            "If you want to regenerate existing files and rebuild the index, please run: sync --rebuild"
        )

    if tracker.get_config_hash() != current_config_hash:
        if tracker.get_config_hash() != "":
            logger.info("Configuration changed (hash updated).")
        tracker.set_config_hash(current_config_hash)
        tracker.state["config"] = config
        tracker.save_state()

    # Force full re-process if --rebuild is specified
    if getattr(args, "rebuild", False):
        logger.warning("Forcing full re-process as requested by --rebuild.")
        tracker.clear_state()
    chunk_level = config.get("chunk_level", 2)
    chunk_max_chars = config.get("chunk_max_chars", 0)

    input_dir = project_path("input")
    if not os.path.exists(input_dir):
        logger.error(f"Input directory '{input_dir}' does not exist.")
        return 1

    from src.input_scan import collect_files, relative_posix
    try:
        input_depth = getattr(args, "input_depth", None)
        if input_depth is None:
            input_depth = _configured_input_depth(config)
        else:
            from src.input_scan import validate_input_depth
            input_depth = validate_input_depth(input_depth)
    except ValueError as e:
        logger.error(str(e))
        return 2
    current_input_files = collect_files(input_dir, depth=input_depth)
    logger.info(f"Scanning input/ with input_depth={input_depth}: "
                f"{len(current_input_files)} file(s) found.")

    # 2. Handle Deletions
    # ファイルが実在するのに列挙範囲外（depthを浅くした、隠し化した等）の
    # 場合は削除として扱わず、生成物・索引を保持して警告する（安全側）。
    # depthを戻せば差分syncが再開する。実在しない場合のみ削除追随する。
    tracked_files = tracker.get_all_tracked_files()
    for tracked_file in tracked_files:
        abs_tracked_file = os.path.normpath(project_path(*tracked_file.split("/")))
        if abs_tracked_file not in current_input_files:
            if os.path.exists(abs_tracked_file):
                logger.warning(
                    f"Tracked file is outside the current input_depth={input_depth} "
                    f"scan range; keeping its parsed/chunk/index entries: {tracked_file}. "
                    "Increase input_depth to resume syncing it, or delete the file "
                    "to remove it from the index.")
                continue
            logger.info(f"File deleted: {tracked_file}. Cleaning up generated files...")
            record = tracker.get_file_record(tracked_file)
            parsed_file = record.get("parsed_file")
            chunk_file = record.get("chunk_file")

            if parsed_file:
                abs_parsed = project_path(*parsed_file.split("/")) if not os.path.isabs(parsed_file) else parsed_file
                if os.path.exists(abs_parsed):
                    os.remove(abs_parsed)
            if chunk_file:
                abs_chunk = project_path(*chunk_file.split("/")) if not os.path.isabs(chunk_file) else chunk_file
                if os.path.exists(abs_chunk):
                    os.remove(abs_chunk)

            tracker.remove_file_record(tracked_file)

    # 3. Plan: 処理対象を決める（未変更スキップ・巨大PDFの自動分割）
    #    パースだけを並列化し、チャンク化・埋め込み・状態更新は入力順に
    #    逐次行うことで、差分syncの状態管理と結果の決定論を保つ。
    files_processed = False
    failures = 0
    tasks = []  # [(input_file, rel_input_file, current_hash)]
    queue = list(current_input_files)
    while queue:
        input_file = queue.pop(0)
        rel_input_file = relative_posix(input_file, config_module.PROJECT_ROOT)
        current_hash = calculate_file_hash(input_file)
        record = tracker.get_file_record(rel_input_file)

        parsed_file = record.get("parsed_file")
        chunk_file = record.get("chunk_file")

        is_unchanged = (record.get("hash") == current_hash)

        abs_parsed = project_path(*parsed_file.split("/")) if (parsed_file and not os.path.isabs(parsed_file)) else parsed_file
        abs_chunk = project_path(*chunk_file.split("/")) if (chunk_file and not os.path.isabs(chunk_file)) else chunk_file

        outputs_exist = (abs_parsed and os.path.exists(abs_parsed)) and \
                        (abs_chunk and os.path.exists(abs_chunk))

        if is_unchanged and outputs_exist and record.get("status") == "embedded":
            logger.info(f"Skipping unchanged file: {input_file}")
            continue

        # Auto-split large PDFs if they exceed the split size.
        # pdf_split_pages=0 は自動分割の無効化（分割なし一括パース）。
        if input_file.lower().endswith(".pdf"):
            try:
                pages_per_file = config.get("pdf_split_pages", 20)
                pages_per_file = int(pages_per_file) if pages_per_file is not None else 20
                if pages_per_file > 0:
                    from pypdf import PdfReader
                    reader = PdfReader(input_file)
                    total_pages = len(reader.pages)
                    if total_pages > pages_per_file:
                        logger.warning(f"{input_file} has {total_pages} pages, exceeding split size of {pages_per_file}. Auto-splitting...")
                        new_parts = split_pdf(input_file, pages_per_file=pages_per_file)
                        queue.extend([os.path.normpath(p) for p in new_parts])
                        logger.info(f"Auto-split completed. Added {len(new_parts)} parts to processing queue. Skipping original file.")
                        continue
            except Exception as e:
                logger.error(f"Error checking page count or splitting {input_file}: {e}")

        tasks.append((input_file, rel_input_file, current_hash))

    # 3b. Parse: ファイル単位で並列化（ワーカーごとに Converter を再利用）
    from src.parser import convert_files_parallel, resolve_parse_workers
    configured_workers = getattr(args, "parse_workers", None)
    if configured_workers is None:
        configured_workers = config.get("parse_workers", 0)
    workers = resolve_parse_workers(configured_workers)
    workers = min(workers, len(tasks)) if tasks else 1
    if tasks:
        files_processed = True
        logger.info(f"Processing {len(tasks)} file(s) with parse_workers={workers}.")
    if workers > 1:
        parse_results = convert_files_parallel([t[0] for t in tasks], workers)
    else:
        parse_results = []
        for input_file, _rel, _hash in tasks:
            try:
                parse_results.append((input_file, convert_to_markdown(input_file), None))
            except Exception as e:
                parse_results.append((input_file, None, f"{type(e).__name__}: {e}"))

    # 3c. Finalize: 入力順にチャンク化・埋め込み・状態更新（逐次・決定論）
    for (input_file, rel_input_file, current_hash), (_f, parsed_path, parse_error) in zip(tasks, parse_results):
        if parse_error is not None or not parsed_path:
            logger.error(f"Error processing {input_file}: {parse_error or 'parse returned no output'}")
            failures += 1
            continue
        try:
            chunk_path = chunk_markdown(parsed_path, chunk_level=chunk_level, chunk_max_chars=chunk_max_chars)

            embedded = False
            if chunk_path:
                embedded = embed_chunks(chunk_path)
            if not embedded:
                # 埋め込み未完了。次回 sync で再試行されるが、今回の実行は失敗扱い
                failures += 1

            rel_parsed_path = relative_posix(parsed_path, config_module.PROJECT_ROOT) if parsed_path else None
            rel_chunk_path = relative_posix(chunk_path, config_module.PROJECT_ROOT) if chunk_path else None

            tracker.update_file_record(rel_input_file, {
                "hash": current_hash,
                "parsed_file": rel_parsed_path,
                "chunk_file": rel_chunk_path,
                "status": "embedded" if embedded else "chunked"
            })
        except Exception as e:
            logger.error(f"Error processing {input_file}: {e}")
            failures += 1

    # 4. Update Search Index (incremental; no-op when nothing changed)
    index_all_chunks(force_rebuild=bool(getattr(args, "rebuild", False)))

    if failures:
        logger.error(f"Sync completed with {failures} failure(s).")
        return 1
    logger.info("Sync completed.")
    return 0

def _load_batch_queries(path):
    """--batch ファイルを読む。1行1クエリ（テキスト）または JSONL
    （{"query": "..."}）の混在可。空行は無視する。"""
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            if line.startswith("{"):
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{lineno}: JSONとして読めません: {e}") from e
                query = item.get("query") if isinstance(item, dict) else None
                if not isinstance(query, str) or not query.strip():
                    raise ValueError(f"{path}:{lineno}: 'query'（文字列）が必要です")
                queries.append(query)
            else:
                queries.append(line)
    if not queries:
        raise ValueError(f"{path}: クエリが1件もありません")
    return queries


def _print_search_result(result, summary=False):
    if not result["hits"]:
        print("該当する情報が見つかりませんでした。")
        return
    for hit in result["hits"]:
        section = " > ".join(hit["section_path"]) if hit["section_path"] else (hit["heading"] or "")
        print(
            f"{hit['rank']}. [{hit['source_file']}] {section} "
            f"(score={hit['rrf_score']:.4f}, bm25={hit['bm25_rank']}, vector={hit['vector_rank']})"
        )
        if summary:
            print(f"   {hit.get('snippet', '')}")


def search_cmd(args):
    from src.searcher import search_batch, search_detailed, summarize_result
    summary = getattr(args, "summary", False)
    batch_path = getattr(args, "batch", None)
    if batch_path:
        # 複数クエリ一括: モデルロードと索引確認は1回だけ。出力はJSON配列。
        queries = _load_batch_queries(batch_path)
        results = search_batch(
            queries,
            limit=getattr(args, "limit", None),
            candidates=getattr(args, "candidates", None),
            bm25_only=getattr(args, "bm25_only", False),
            min_score=getattr(args, "min_score", None),
            summary=summary,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    result = search_detailed(
        args.query,
        limit=getattr(args, "limit", None),
        candidates=getattr(args, "candidates", None),
        bm25_only=getattr(args, "bm25_only", False),
        min_score=getattr(args, "min_score", None),
    )
    if summary:
        result = summarize_result(result)
    if getattr(args, "json", False):
        # stdout は純粋なJSONのみ（ログは stderr へ分離済み）
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_search_result(result, summary=summary)
    return 0


def get_cmd(args):
    """chunk_id 指定で本文を取得する。見つからないIDがあれば終了コード1。"""
    from src.searcher import get_chunks
    result = get_chunks(args.chunk_ids)
    if getattr(args, "json", False):
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for chunk in result["chunks"]:
            section = " > ".join(chunk["section_path"]) if chunk["section_path"] else (chunk["heading"] or "")
            print(f"[{chunk['source_file']}] {section} ({chunk['chunk_id']})")
            print(chunk["text"])
            print()
    if result["missing"]:
        logger.error(f"Chunk ID not found: {', '.join(result['missing'])}")
        return 1
    return 0


def config_cmd(args):
    config_path = project_path("config.json")
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    updated = False
    if args.max_size is not None:
        config["log_max_bytes"] = args.max_size
        updated = True
    if args.backup_count is not None:
        config["log_backup_count"] = args.backup_count
        updated = True
    if args.ocr is not None:
        config["do_ocr"] = (args.ocr == 'true')
        updated = True
    if args.split_pages is not None:
        config["pdf_split_pages"] = args.split_pages
        updated = True
    if args.chunk_level is not None:
        config["chunk_level"] = args.chunk_level
        updated = True
    if args.llm_model is not None:
        config["llm_model"] = args.llm_model
        updated = True
    if args.llm_temperature is not None:
        config["llm_temperature"] = args.llm_temperature
        updated = True
    if args.llm_system_prompt is not None:
        config["llm_system_prompt"] = args.llm_system_prompt
        updated = True
    if args.llm_user_prompt is not None:
        config["llm_user_prompt_template"] = args.llm_user_prompt
        updated = True
    if args.search_limit is not None:
        config["search_limit"] = args.search_limit
        updated = True
    if args.embed_workers is not None:
        config["embed_workers"] = args.embed_workers
        updated = True
    if args.chunk_max_chars is not None:
        config["chunk_max_chars"] = args.chunk_max_chars
        updated = True
    if getattr(args, "embedding_provider", None) is not None:
        config["embedding_provider"] = args.embedding_provider
        updated = True
    if getattr(args, "embedding_model", None) is not None:
        config["embedding_model"] = args.embedding_model
        updated = True
    if getattr(args, "search_candidates", None) is not None:
        config["search_candidates"] = args.search_candidates
        updated = True
    if getattr(args, "min_vector_score", None) is not None:
        config["min_vector_score"] = args.min_vector_score
        updated = True
    if getattr(args, "parse_workers", None) is not None:
        config["parse_workers"] = args.parse_workers
        updated = True
    if getattr(args, "input_depth", None) is not None:
        config["input_depth"] = args.input_depth
        updated = True

    if updated:
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, ensure_ascii=False)
        logger.info(f"Updated config: {config}")
        logger.info("Changes will take effect on the next run.")
    else:
        logger.info(f"Current config: {config}")
    return 0

def split_cmd(args):
    from src.parser import split_pdf
    config = load_config()
    pages_per_file = config.get("pdf_split_pages", 20)

    if args.pages is not None:
        pages_per_file = args.pages

    try:
        split_pdf(args.file, pages_per_file=pages_per_file)
    except Exception as e:
        logger.error(f"Error splitting PDF {args.file}: {e}")
        return 1
    return 0

def eval_cmd(args):
    from src.evaluator import evaluate, load_questions
    questions = load_questions(args.file)
    result = evaluate(
        questions,
        k=args.k,
        bm25_only=getattr(args, "bm25_only", False),
        min_score=getattr(args, "min_score", None),
        candidates=getattr(args, "candidates", None),
    )
    if getattr(args, "json", False):
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        recall = result["recall_at_k"]
        mrr = result["mrr"]
        print(f"questions: {result['questions']} (relevant: {result['relevant_questions']}, no-answer: {result['no_answer']['total']})")
        print(f"Recall@{result['k']}: {recall:.3f}" if recall is not None else f"Recall@{result['k']}: n/a")
        print(f"MRR: {mrr:.3f}" if mrr is not None else "MRR: n/a")
        na = result["no_answer"]
        if na["total"]:
            print(f"No-answer accuracy: {na['correct']}/{na['total']} ({na['accuracy']:.3f})")
        for r in result["results"]:
            if r["relevant_count"]:
                print(f"  rank={r['first_relevant_rank']} recall={r['recall']:.2f}  {r['query']}")
            else:
                mark = "OK" if r["no_answer_correct"] else "NG"
                print(f"  no-answer {mark}  {r['query']}")
    return 0

def ask_cmd(args):
    from src.searcher import search
    from src.answerer import generate_answer, build_prompt
    hit_ids = search(
        args.query,
        limit=getattr(args, "limit", None),
        candidates=getattr(args, "candidates", None),
        bm25_only=getattr(args, "bm25_only", False),
        min_score=getattr(args, "min_score", None),
    )

    if not hit_ids:
        print("\n該当する情報が見つかりませんでした。")
        return 0

    if args.dry_run:
        prompt = build_prompt(args.query, hit_ids)
        if not prompt:
            logger.error("検索ヒットはあるがコンテキストを読み込めませんでした。索引と chunks/ の不整合が疑われます。")
            return 1
        print(prompt)
    else:
        print("\n回答を生成中...")
        answer = generate_answer(args.query, hit_ids)

        print("\n=== 回答 ===")
        print(answer)
        print("============")
    return 0

def main():
    parser = argparse.ArgumentParser(description="RAG PoC CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # sync cmd
    sync_parser = subparsers.add_parser("sync", help="Automatically process new/modified/deleted files in input/")
    sync_parser.add_argument("--rebuild", action="store_true", help="Force full re-process of all files")
    sync_parser.add_argument("--parse-workers", type=non_negative_int, help="Parallel parse workers (0=auto: min(3, cpu//2); overrides config parse_workers)")
    sync_parser.add_argument("--input-depth", type=input_depth_value, help="Subfolder depth under input/ to scan (0=top only, 1=one level [default], -1=unlimited; overrides config input_depth)")

    # parse cmd
    parse_parser = subparsers.add_parser("parse", help="Convert PDF/PPTX to Markdown (Supports file or directory)")
    parse_parser.add_argument("file", help="Path to input file or directory")

    # chunk cmd
    chunk_parser = subparsers.add_parser("chunk", help="Chunk Markdown by heading (Supports file or directory)")
    chunk_parser.add_argument("file", help="Path to markdown file or directory")
    chunk_parser.add_argument("--level", type=int, help="Heading level to chunk at (overrides config.json)")

    # embed cmd
    embed_parser = subparsers.add_parser("embed", help="Embed chunks (Supports file or directory)")
    embed_parser.add_argument("file", help="Path to chunk JSON file or directory")
    embed_parser.add_argument("--force", action="store_true", help="Force re-embedding of all chunks")

    # search cmd
    search_parser = subparsers.add_parser("search", help="Execute search")
    search_parser.add_argument("query", nargs="?", help="Search query string (omit when using --batch)")
    search_parser.add_argument("--summary", action="store_true", help="Lightweight output: snippet instead of full text (with --json / --batch)")
    search_parser.add_argument("--batch", metavar="FILE", help="File with one query per line (text or JSONL); prints a JSON array")
    search_parser.add_argument("--limit", type=positive_int, help="Number of hits to return (overrides config search_limit)")
    search_parser.add_argument("--candidates", type=positive_int, help="Candidates fetched per engine before RRF fusion (default: max(30, limit*5) or config search_candidates)")
    search_parser.add_argument("--bm25-only", action="store_true", help="Skip vector search for this call (does not change config)")
    search_parser.add_argument("--json", action="store_true", help="Print structured results as JSON to stdout")
    search_parser.add_argument("--min-score", type=score_value, help="Minimum cosine similarity for vector-only hits (no-answer threshold; default: config min_vector_score)")

    # config cmd
    config_parser = subparsers.add_parser("config", help="Get/Set configuration")
    config_parser.add_argument("--max-size", type=positive_int, help="Max log file size in bytes")
    config_parser.add_argument("--backup-count", type=positive_int, help="Backup file count")
    config_parser.add_argument("--ocr", choices=['true', 'false'], help="Enable/Disable OCR (true/false)")
    config_parser.add_argument("--split-pages", type=non_negative_int, help="Pages per split PDF file (0=disable auto-split in sync)")
    config_parser.add_argument("--chunk-level", type=heading_level, help="Heading level to chunk at")
    config_parser.add_argument("--llm-model", help="OpenAI model for answer generation")
    config_parser.add_argument("--llm-temperature", type=float, help="Temperature for answer generation")
    config_parser.add_argument("--llm-system-prompt", help="System prompt for answer generation")
    config_parser.add_argument("--llm-user-prompt", help="User prompt template for answer generation")
    config_parser.add_argument("--search-limit", type=positive_int, help="Number of chunks to retrieve for search")
    config_parser.add_argument("--embed-workers", type=positive_int, help="Number of parallel workers for embedding")
    config_parser.add_argument("--chunk-max-chars", type=non_negative_int, help="Max characters per chunk (0=disabled, recommended: 1000)")
    config_parser.add_argument("--embedding-provider", choices=['local', 'openai', 'none'], help="Embedding provider (local=ruri-v3 ONNX, no API key; openai; none=BM25 only)")
    config_parser.add_argument("--embedding-model", help="Embedding model name (local: ruri-v3-30m)")
    config_parser.add_argument("--search-candidates", type=positive_int, help="Candidates fetched per engine before RRF fusion")
    config_parser.add_argument("--min-vector-score", type=score_value, help="Minimum cosine similarity for vector-only hits (no-answer threshold)")
    config_parser.add_argument("--parse-workers", type=non_negative_int, help="Parallel parse workers for sync (0=auto: min(3, cpu//2); ~2GB RAM per worker, so 3 max auto on 16GB machines)")
    config_parser.add_argument("--input-depth", type=input_depth_value, help="Subfolder depth under input/ to scan (0=top only, 1=one level [default], -1=unlimited)")

    # split cmd
    split_parser = subparsers.add_parser("split", help="Split PDF into smaller files")
    split_parser.add_argument("file", help="Path to PDF file")
    split_parser.add_argument("--pages", type=positive_int, help="Pages per split file (overrides config)")

    # ask cmd
    ask_parser = subparsers.add_parser("ask", help="Search and generate answer using LLM (RAG)")
    ask_parser.add_argument("query", help="Question string")
    ask_parser.add_argument("--dry-run", action="store_true", help="Print prompt without calling LLM")
    ask_parser.add_argument("--limit", type=positive_int, help="Number of hits to use as context (overrides config search_limit)")
    ask_parser.add_argument("--candidates", type=positive_int, help="Candidates fetched per engine before RRF fusion")
    ask_parser.add_argument("--bm25-only", action="store_true", help="Skip vector search for this call (does not change config)")
    ask_parser.add_argument("--min-score", type=score_value, help="Minimum cosine similarity for vector-only hits (no-answer threshold)")

    # eval cmd
    eval_parser = subparsers.add_parser("eval", help="Measure Recall@k / MRR / no-answer accuracy with a questions JSONL file")
    eval_parser.add_argument("--file", required=True, help="Path to questions JSONL (see examples/questions.jsonl)")
    eval_parser.add_argument("--k", type=positive_int, default=7, help="Cutoff rank for Recall@k (default: 7)")
    eval_parser.add_argument("--json", action="store_true", help="Print results as JSON to stdout")
    eval_parser.add_argument("--bm25-only", action="store_true", help="Skip vector search during evaluation")
    eval_parser.add_argument("--min-score", type=score_value, help="Minimum cosine similarity for vector-only hits (no-answer threshold)")
    eval_parser.add_argument("--candidates", type=positive_int, help="Candidates fetched per engine before RRF fusion (overrides config search_candidates)")

    # get cmd
    get_parser = subparsers.add_parser("get", help="Fetch chunk text by chunk_id")
    get_parser.add_argument("chunk_ids", nargs="+", help="Chunk ID(s) from search results")
    get_parser.add_argument("--json", action="store_true", help="Print structured results as JSON to stdout")

    args = parser.parse_args()

    if args.command == "search" and bool(args.query) == bool(args.batch):
        parser.error("search requires exactly one of QUERY or --batch FILE")

    commands = {
        "sync": sync_cmd,
        "parse": parse_cmd,
        "chunk": chunk_cmd,
        "embed": embed_cmd,
        "search": search_cmd,
        "config": config_cmd,
        "split": split_cmd,
        "ask": ask_cmd,
        "eval": eval_cmd,
        "get": get_cmd,
    }
    try:
        return commands[args.command](args) or 0
    except Exception as e:
        logger.error(f"Error during {args.command} command: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
