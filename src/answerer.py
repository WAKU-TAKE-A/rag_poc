import os
import json
import glob
from src.logger import logger
from src.config import load_config, project_path

# openai は任意依存 (requirements-openai.txt)。回答生成時にだけ遅延インポートする。
# テストから差し替えられるようモジュール変数として持つ。
OpenAI = None


def _get_openai_client():
    global OpenAI
    try:
        from dotenv import load_dotenv

        load_dotenv(project_path(".env"))
    except ImportError:
        pass
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEYが設定されていません"
            "（回答生成にはキーが必要です。検索のみなら --dry-run を使ってください）。"
        )
    if OpenAI is None:
        try:
            from openai import OpenAI as _OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai パッケージが未導入です。"
                "pip install -r requirements-openai.txt を実行してください。"
            ) from e
        OpenAI = _OpenAI
    return OpenAI()

def _load_context_chunks(hit_ids: list[str]) -> list[dict]:
    """hit_ids に対応するチャンク（出典メタデータ込み）を順序どおり返す。"""
    remaining_ids = set(hit_ids)
    chunk_map = {}

    for file_path in glob.glob(project_path("chunks/**/*.json"), recursive=True):
        if not remaining_ids:
            break

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
        except Exception as e:
            logger.error(f"Error loading chunk file {file_path}: {e}")
            continue
        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")
            if chunk_id in remaining_ids:
                chunk_map[chunk_id] = chunk
                remaining_ids.discard(chunk_id)

    context_chunks = []
    for hit_id in hit_ids:
        chunk = chunk_map.get(hit_id)
        if chunk is None:
            logger.warning(f"Chunk ID {hit_id} not found in loaded chunks.")
            continue
        context_chunks.append(chunk)

    return context_chunks


def _format_context_chunk(chunk: dict) -> str:
    """コンテキスト1件を出典行付きで整形する。ページ番号はメタデータに
    ないため含めない。"""
    source = chunk.get("source_file") or "(unknown source)"
    section_path = chunk.get("section_path") or []
    if section_path:
        header = f"[出典: {source} / {' > '.join(section_path)}]"
    else:
        header = f"[出典: {source}]"
    return f"{header}\n{chunk.get('text', '')}"


def format_prompt(template: str, context: str, query: str) -> str:
    """
    Safely format prompt template by replacing {context} and {query} placeholders.
    Performs a single-pass replacement to prevent placeholders inside inserted values
    from being accidentally replaced.
    Logs warning if placeholders are missing, but does not crash.
    """
    import re
    if not isinstance(template, str):
        logger.error("Prompt template must be a string.")
        return ""

    if "{context}" not in template:
        logger.warning("Prompt template is missing '{context}' placeholder.")
    if "{query}" not in template:
        logger.warning("Prompt template is missing '{query}' placeholder.")

    mapping = {
        "{context}": context,
        "{query}": query
    }
    pattern = re.compile(r"(\{context\}|\{query\})")
    return pattern.sub(lambda m: mapping[m.group(1)], template)

def build_prompt(query: str, hit_ids: list[str]) -> str:
    config = load_config()
    llm_user_prompt_template = "以下の【コンテキスト】を元に、ユーザーの【質問】に日本語で回答してください。コンテキストに直接的な答えがない場合でも、具体例や文脈から推測できる場合は、その旨を断った上で可能性のある回答を提示してください。\n\n【コンテキスト】\n{context}\n\n【質問】\n{query}\n\n【回答】"
    llm_user_prompt_template = config.get("llm_user_prompt_template", llm_user_prompt_template)

    context_chunks = _load_context_chunks(hit_ids)

    if not context_chunks:
        logger.warning("No context text found for the hits.")
        return ""

    context = "\n\n---\n\n".join(
        _format_context_chunk(chunk) for chunk in context_chunks
    )

    prompt = format_prompt(llm_user_prompt_template, context, query)
    return prompt

def generate_answer(query: str, hit_ids: list[str]) -> str:
    logger.info(f"Generating answer for query: '{query}' using {len(hit_ids)} hits.")

    config = load_config()
    llm_model = config.get("llm_model", "gpt-4o-mini")
    llm_temperature = config.get("llm_temperature", 0.3)
    llm_system_prompt = config.get("llm_system_prompt", "あなたは提供されたコンテキストに忠実に答える優秀なAIアシスタントです。")

    prompt = build_prompt(query, hit_ids)

    if not prompt:
        raise RuntimeError(
            "該当する情報が見つかりませんでした。回答を生成できませんでした。"
        )

    client = _get_openai_client()

    logger.info(f"Calling OpenAI chat completion ({llm_model}, temp={llm_temperature})...")
    response = client.chat.completions.create(
        model=llm_model,
        messages=[
            {"role": "system", "content": llm_system_prompt},
            {"role": "user", "content": prompt}
        ],
        temperature=llm_temperature
    )
    answer = response.choices[0].message.content
    logger.info("Successfully generated answer.")
    return answer
