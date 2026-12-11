import json
import os

from src.config import load_config, project_path
from src.embedding import get_embedder
from src.logger import logger


def embed_chunks(chunks_path: str, force: bool = False, embedder=None) -> bool:
    """チャンクJSONに埋め込みを付ける。

    スキップ条件は「embedding が存在し、かつ embedding_model が現行プロバイダと
    一致する」場合のみ。モデルを切り替えたら自動で再埋め込みされる。

    provider='none' の場合は埋め込みをせず True を返す。sync 側の状態は
    'embedded' 扱いになり、次回 sync で無限に再処理されることはない
    （埋め込みなしで検索可能、という意味の完了扱い）。
    """
    abs_chunks_path = (
        project_path(chunks_path) if not os.path.isabs(chunks_path) else chunks_path
    )
    logger.info(f"Embedding chunks in {abs_chunks_path} (force={force})...")

    if embedder is None:
        embedder = get_embedder(load_config())
    if embedder is None:
        logger.info(
            "embedding_provider='none': skipping embedding (BM25-only search)."
        )
        return True

    with open(abs_chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    targets = [
        i
        for i, chunk in enumerate(chunks)
        if force
        or "embedding" not in chunk
        or chunk.get("embedding_model") != embedder.model_id
    ]
    skipped = len(chunks) - len(targets)
    if skipped:
        logger.info(f"Skipping {skipped} chunks already embedded with {embedder.model_id}.")
    if not targets:
        logger.info("All chunks are already embedded. Nothing to do.")
        return True

    logger.info(f"Embedding {len(targets)}/{len(chunks)} chunks with {embedder.model_id}...")
    try:
        vectors = embedder.embed_documents([chunks[i]["text"] for i in targets])
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        return False

    if len(vectors) != len(targets):
        logger.error(
            f"Embedding count mismatch: expected {len(targets)}, got {len(vectors)}"
        )
        return False

    for i, vector in zip(targets, vectors):
        chunks[i]["embedding"] = vector
        chunks[i]["embedding_model"] = embedder.model_id

    with open(abs_chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    logger.info(f"Embedded {len(targets)} chunks in {abs_chunks_path}")
    return True
