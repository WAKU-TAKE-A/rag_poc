import glob
import hashlib
import json
import os
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from janome.tokenizer import Tokenizer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams
from whoosh.analysis import RegexTokenizer
from whoosh.fields import ID, TEXT, Schema
from whoosh.index import create_in, open_dir
from whoosh.qparser import QueryParser

from src.config import load_config, project_path
from src.embedding import get_embedder
from src.logger import logger

# 索引スキーマ版。Whoosh スキーマやマニフェスト形式を変えたら上げる。
# 不一致の既存索引は全再構築にフォールバックする。
INDEX_SCHEMA_VERSION = 2

# ベクトルのみでヒットしたチャンクを残すコサイン類似度の下限（既定）。
# 実測（ruri-v3-30m）:
#   examples/ サンプル: 関連正解 0.870〜0.932、無関係最上位 0.761〜0.790
#   実コーパス（2,276チャンク、関連25問/無関係10問）:
#     関連正解 0.827〜0.927（Top-35候補内は 0.850〜0.927）
#     無関係最上位 0.782〜0.816＋外れ値 0.838 / 0.866（後者は見出しのみ
#     チャンク起因で、チャンク化側の結合で抑制済み）
# 無関係でも 0.78 前後が出るため、既定は 0.84 とする。閾値はコーパス依存で
# 分布が変わるので、eval コマンドで再測定して調整すること。
DEFAULT_MIN_VECTOR_SCORE = 0.84


_tokenizer = None


def _get_tokenizer():
    """Janome Tokenizer は辞書ロードを伴うためプロセス内で再利用する。"""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = Tokenizer()
    return _tokenizer


def get_qdrant_client():
    return QdrantClient(path=project_path("qdrant_data"))


def _index_meta_path():
    return project_path("index_meta.json")


def _expected_meta(config, embedder):
    return {
        "schema_version": INDEX_SCHEMA_VERSION,
        "embedding_provider": str(config.get("embedding_provider", "local")).lower(),
        "embedding_model": embedder.model_id if embedder is not None else None,
        "dim": embedder.dim if embedder is not None else None,
    }


def _read_index_meta():
    try:
        with open(_index_meta_path(), "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _whoosh_schema():
    return Schema(
        chunk_id=ID(stored=True, unique=True),
        text=TEXT(stored=True, analyzer=RegexTokenizer(expression=r"\S+")),
    )


def _load_all_chunks():
    """chunks/**/*.json を読み、chunk_id -> チャンク の辞書を返す（後勝ち）。"""
    chunk_map = {}
    for file_path in sorted(glob.glob(project_path("chunks/**/*.json"), recursive=True)):
        with open(file_path, "r", encoding="utf-8") as f:
            chunks = json.load(f)
        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")
            if not chunk_id:
                continue
            if chunk_id in chunk_map:
                logger.warning(f"Duplicate chunk_id {chunk_id}; later file wins.")
            chunk_map[chunk_id] = chunk
    return chunk_map


def _chunk_manifest_entry(chunk, embedder):
    """索引マニフェスト1件分。テキストと埋め込みの変更検知に使う。"""
    has_vector = (
        embedder is not None
        and "embedding" in chunk
        and chunk.get("embedding_model") == embedder.model_id
        and len(chunk["embedding"]) == embedder.dim
    )
    embedding_hash = None
    if has_vector:
        raw = json.dumps(chunk["embedding"]).encode("utf-8")
        embedding_hash = hashlib.sha256(raw).hexdigest()
    return {
        "text_hash": hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest(),
        "embedding_model": chunk.get("embedding_model"),
        "has_vector": has_vector,
        "embedding_hash": embedding_hash,
    }


def _point_id(chunk_id):
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def _make_point(chunk):
    payload = {k: v for k, v in chunk.items() if k != "embedding"}
    return PointStruct(
        id=_point_id(chunk["chunk_id"]), vector=chunk["embedding"], payload=payload
    )


def _write_index_meta(config, embedder, manifest, vector_count):
    meta = _expected_meta(config, embedder)
    meta.update(
        {
            "indexed_at": datetime.now(timezone.utc).isoformat(),
            "chunk_count": len(manifest),
            "vector_count": vector_count,
            "chunks": manifest,
        }
    )
    with open(_index_meta_path(), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def _rebuild_index(config, embedder, chunk_map, manifest):
    """Whoosh と Qdrant を作り直す（従来動作）。"""
    t = _get_tokenizer()
    whoosh_dir = project_path("whoosh_index")
    if os.path.exists(whoosh_dir):
        shutil.rmtree(whoosh_dir)
    os.makedirs(whoosh_dir, exist_ok=True)
    ix = create_in(whoosh_dir, _whoosh_schema())
    writer = ix.writer()

    q_client = get_qdrant_client()
    try:
        try:
            q_client.delete_collection("chunks")
        except Exception:
            pass
        if embedder is not None:
            q_client.create_collection(
                collection_name="chunks",
                vectors_config=VectorParams(size=embedder.dim, distance=Distance.COSINE),
            )
        points = []
        for chunk_id, chunk in chunk_map.items():
            tokenized_text = " ".join(token.surface for token in t.tokenize(chunk["text"]))
            writer.add_document(chunk_id=chunk_id, text=tokenized_text)
            if manifest[chunk_id]["has_vector"]:
                points.append(_make_point(chunk))
        writer.commit()
        if embedder is not None and points:
            q_client.upsert(collection_name="chunks", points=points)
    finally:
        try:
            q_client.close()
        except Exception:
            pass
    return len(points)


def _incremental_index(embedder, chunk_map, manifest, old_manifest):
    """マニフェスト差分だけ Whoosh / Qdrant に反映する。

    戻り値: (追加, 変更, 削除, ベクトル件数)
    """
    added = [cid for cid in manifest if cid not in old_manifest]
    deleted = [cid for cid in old_manifest if cid not in manifest]
    changed = [
        cid for cid in manifest
        if cid in old_manifest and manifest[cid] != old_manifest[cid]
    ]

    # Whoosh: テキストが変わったものだけ update、削除は delete_by_term
    text_changed = [
        cid for cid in changed
        if manifest[cid]["text_hash"] != old_manifest[cid]["text_hash"]
    ]
    if added or text_changed or deleted:
        t = _get_tokenizer()
        ix = open_dir(project_path("whoosh_index"))
        writer = ix.writer()
        for cid in deleted:
            writer.delete_by_term("chunk_id", cid)
        for cid in added + text_changed:
            tokenized_text = " ".join(
                token.surface for token in t.tokenize(chunk_map[cid]["text"])
            )
            writer.update_document(chunk_id=cid, text=tokenized_text)
        writer.commit()

    # Qdrant: ベクトルが増えた/変わったものは upsert、消えたものは delete
    vector_count = sum(1 for e in manifest.values() if e["has_vector"])
    if embedder is not None:
        upsert_ids = [
            cid for cid in added + changed if manifest[cid]["has_vector"]
        ]
        delete_ids = [
            cid for cid in deleted if old_manifest[cid].get("has_vector")
        ] + [
            cid for cid in changed
            if old_manifest[cid].get("has_vector") and not manifest[cid]["has_vector"]
        ]
        if upsert_ids or delete_ids:
            q_client = get_qdrant_client()
            try:
                if delete_ids:
                    q_client.delete(
                        collection_name="chunks",
                        points_selector=PointIdsList(
                            points=[_point_id(cid) for cid in delete_ids]
                        ),
                    )
                if upsert_ids:
                    q_client.upsert(
                        collection_name="chunks",
                        points=[_make_point(chunk_map[cid]) for cid in upsert_ids],
                    )
            finally:
                try:
                    q_client.close()
                except Exception:
                    pass
    return len(added), len(changed), len(deleted), vector_count


def index_all_chunks(embedder=None, force_rebuild=False):
    """chunks/**/*.json の内容を Whoosh (BM25) と Qdrant (ベクトル) 索引に反映する。

    index_meta.json のマニフェスト（chunk_id -> テキストハッシュ＋埋め込み情報）と
    現在のチャンクを比較し、追加・変更・削除だけを差分反映する。変更がなければ
    何もしない。スキーマ版・プロバイダ・モデル・次元の不一致、索引の欠落、
    force_rebuild=True の場合は全再構築にフォールバックする。

    ベクトル索引には、現行プロバイダの embedding_model と一致するチャンクだけを
    入れる。不一致（旧モデル・モデル記録なし）の埋め込みは警告して除外する。
    provider='none' の場合はベクトル索引を作らない。

    戻り値: {"mode": "noop"|"incremental"|"rebuild", "added": n, "changed": n,
             "deleted": n, "chunk_count": n, "vector_count": n}
    """
    config = load_config()
    if embedder is None:
        embedder = get_embedder(config)

    chunk_map = _load_all_chunks()
    manifest = {
        cid: _chunk_manifest_entry(chunk, embedder)
        for cid, chunk in chunk_map.items()
    }
    skipped_vectors = sum(
        1 for cid, chunk in chunk_map.items()
        if embedder is not None
        and "embedding" in chunk
        and not manifest[cid]["has_vector"]
    )
    if skipped_vectors:
        logger.warning(
            f"Skipped {skipped_vectors} chunk embeddings whose embedding_model "
            f"does not match {embedder.model_id if embedder else None}. "
            "Run 'embed chunks/' or 'sync --rebuild' to re-embed them."
        )

    old_meta = _read_index_meta()
    expected = _expected_meta(config, embedder)
    whoosh_dir = project_path("whoosh_index")
    whoosh_ready = os.path.exists(whoosh_dir) and bool(os.listdir(whoosh_dir))
    meta_matches = old_meta is not None and all(
        old_meta.get(k) == v for k, v in expected.items()
    )
    old_manifest = old_meta.get("chunks") if meta_matches else None
    qdrant_ready = embedder is None or _qdrant_collection_exists("chunks")

    can_incremental = (
        not force_rebuild
        and meta_matches
        and isinstance(old_manifest, dict)
        and whoosh_ready
        and qdrant_ready
    )

    if can_incremental:
        if old_manifest == manifest:
            logger.info(
                f"Search index is up to date ({len(manifest)} chunks); "
                "no index update needed."
            )
            return {
                "mode": "noop", "added": 0, "changed": 0, "deleted": 0,
                "chunk_count": len(manifest),
                "vector_count": old_meta.get("vector_count", 0),
            }
        added, changed, deleted, vector_count = _incremental_index(
            embedder, chunk_map, manifest, old_manifest
        )
        _write_index_meta(config, embedder, manifest, vector_count)
        logger.info(
            f"Incrementally updated search index: +{added} ~{changed} -{deleted} "
            f"({len(manifest)} chunks, {vector_count} vectors)."
        )
        return {
            "mode": "incremental", "added": added, "changed": changed,
            "deleted": deleted, "chunk_count": len(manifest),
            "vector_count": vector_count,
        }

    logger.info("Rebuilding search index from chunks...")
    vector_count = _rebuild_index(config, embedder, chunk_map, manifest)
    _write_index_meta(config, embedder, manifest, vector_count)
    logger.info(
        f"Indexed {len(manifest)} chunks into Whoosh"
        + (f" and {vector_count} vectors into Qdrant." if embedder is not None
           else " (BM25 only, embedding_provider='none').")
    )
    return {
        "mode": "rebuild", "added": len(manifest), "changed": 0, "deleted": 0,
        "chunk_count": len(manifest), "vector_count": vector_count,
    }


def _qdrant_collection_exists(collection_name: str) -> bool:
    q_client = None
    try:
        q_client = get_qdrant_client()
        q_client.get_collection(collection_name)
        return True
    except Exception:
        return False
    finally:
        if q_client is not None:
            try:
                q_client.close()
            except Exception:
                pass


def ensure_indexes_ready(embedder=None):
    """索引を現在の chunks/ と一致させる（差分なしなら何もしない）。"""
    if embedder is None:
        embedder = get_embedder(load_config())
    return index_all_chunks(embedder=embedder)


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> tuple[list[str], dict]:
    """
    Reciprocal Rank Fusion (RRF) to merge multiple ranked lists of hit IDs.

    Tie-breaker logic:
    1. Primary key: fused score (descending)
    2. Secondary key: best rank achieved (ascending, lower is better)
    3. Tertiary key: hit ID (alphabetical ascending)
    """
    scores = {}
    details = {}
    best_ranks = {}

    for list_idx, rank_list in enumerate(rankings):
        for rank_0indexed, hit_id in enumerate(rank_list):
            rank_1indexed = rank_0indexed + 1
            score_contribution = 1.0 / (k + rank_1indexed)

            if hit_id not in scores:
                scores[hit_id] = 0.0
                details[hit_id] = {
                    "fused_score": 0.0,
                    "ranks": {}
                }
                best_ranks[hit_id] = rank_1indexed
            else:
                if rank_1indexed < best_ranks[hit_id]:
                    best_ranks[hit_id] = rank_1indexed

            scores[hit_id] += score_contribution
            details[hit_id]["fused_score"] = scores[hit_id]
            source_name = "bm25" if list_idx == 0 else "vector"
            details[hit_id]["ranks"][source_name] = rank_1indexed

    def sort_key(hit_id):
        return (-scores[hit_id], best_ranks[hit_id], hit_id)

    sorted_hits = sorted(scores.keys(), key=sort_key)
    sorted_details = {hit_id: details[hit_id] for hit_id in sorted_hits}

    return sorted_hits, sorted_details


def _resolve_limit_candidates(config, limit, candidates):
    """limit / candidates を引数 > config > 既定 の順で解決する。

    candidates の既定は max(30, limit*5)。candidates < limit の場合は
    limit まで引き上げる（候補が最終件数より少ないのは無意味なため）。
    """
    if limit is None:
        limit = int(config.get("search_limit", 7))
    if candidates is None:
        configured = config.get("search_candidates")
        candidates = int(configured) if configured else max(30, limit * 5)
    if limit <= 0 or candidates <= 0:
        raise ValueError("limit and candidates must be positive integers.")
    return limit, max(candidates, limit)


def _resolve_min_score(config, min_score):
    """該当なし判定の閾値を引数 > config > 既定 の順で解決する。"""
    if min_score is None:
        configured = config.get("min_vector_score")
        min_score = (
            float(configured) if configured is not None
            else DEFAULT_MIN_VECTOR_SCORE
        )
    min_score = float(min_score)
    if not -1.0 <= min_score <= 1.0:
        raise ValueError("min_score must be between -1.0 and 1.0.")
    return min_score


def _load_chunk_map(hit_ids):
    """chunks/**/*.json から hit_ids に対応するチャンクメタデータを引く。"""
    remaining = set(hit_ids)
    chunk_map = {}
    for file_path in glob.glob(project_path("chunks/**/*.json"), recursive=True):
        if not remaining:
            break
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                chunks = json.load(f)
        except Exception as e:
            logger.error(f"Error loading chunk file {file_path}: {e}")
            continue
        for chunk in chunks:
            chunk_id = chunk.get("chunk_id")
            if chunk_id in remaining:
                chunk_map[chunk_id] = chunk
                remaining.discard(chunk_id)
    for missing_id in remaining:
        logger.warning(f"Chunk ID {missing_id} not found in loaded chunks.")
    return chunk_map


def search_detailed(query_str: str, limit=None, candidates=None, bm25_only=False,
                    min_score=None, _ensure_index=True):
    """検索し、出典付きの構造化結果を返す（search --json の中身）。

    各エンジンから candidates 件ずつ取得して RRF 融合し、上位 limit 件を返す。
    bm25_only=True の場合はベクトル検索をスキップする（設定は書き換えない。
    索引の整合性確認は現行設定のまま行うので、ベクトル索引は壊れない）。
    BM25 側の失敗は例外として伝播する。ベクトル側の失敗は警告して
    BM25 のみにフォールバックする（従来動作）。

    該当なし判定: BM25 でヒットしたチャンクはキーワード一致を根拠に残し、
    ベクトルのみでヒットしてコサイン類似度が min_score 未満のチャンクを
    除外する。全件除外されれば hits は空（該当なし）になる。
    """
    logger.info(f"Searching for: '{query_str}'")

    config = load_config()
    limit, candidates = _resolve_limit_candidates(config, limit, candidates)
    min_score = _resolve_min_score(config, min_score)
    embedder = get_embedder(config)

    logger.info(
        f"Search limit={limit}, candidates per engine={candidates}, "
        f"bm25_only={bm25_only}, min_vector_score={min_score}"
    )

    if _ensure_index:
        ensure_indexes_ready(embedder=embedder)

    t = _get_tokenizer()
    tokenized_query = " ".join(token.surface for token in t.tokenize(query_str))
    logger.info(f"Tokenized query for BM25: '{tokenized_query}'")

    def run_bm25():
        logger.info("Starting BM25 search...")
        hits = []  # [(chunk_id, score)]
        ix = open_dir(project_path("whoosh_index"))
        with ix.searcher() as searcher:
            query = QueryParser("text", ix.schema).parse(tokenized_query)
            results = searcher.search(query, limit=candidates)
            for r in results:
                try:
                    score = float(r.score)
                except (AttributeError, TypeError, ValueError):
                    score = None
                hits.append((r["chunk_id"], score))
        logger.info(f"BM25 search completed. Hits: {len(hits)}")
        return hits

    def run_vector():
        logger.info("Starting Vector search...")
        hits = []  # [(chunk_id, cosine similarity)]
        if bm25_only:
            logger.info("--bm25-only: skipping vector search.")
            return hits
        if embedder is None:
            logger.info("embedding_provider='none': skipping vector search.")
            return hits
        q_client = None
        try:
            query_vector = embedder.embed_query(query_str)
            logger.info("Querying Qdrant...")
            q_client = get_qdrant_client()
            q_results = q_client.query_points(
                collection_name="chunks",
                query=query_vector,
                limit=candidates,
            ).points
            for r in q_results:
                try:
                    score = float(r.score)
                except (TypeError, ValueError):
                    score = None
                hits.append((r.payload["chunk_id"], score))
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")
            logger.warning("Falling back to keyword search only.")
        finally:
            if q_client is not None:
                try:
                    q_client.close()
                except Exception:
                    pass
        logger.info(f"Vector search completed. Hits: {len(hits)}")
        return hits

    with ThreadPoolExecutor(max_workers=2) as executor:
        future_bm25 = executor.submit(run_bm25)
        future_vector = executor.submit(run_vector)
        bm25_scored = future_bm25.result()
        embedding_scored = future_vector.result()

    bm25_hits = [cid for cid, _ in bm25_scored]
    embedding_hits = [cid for cid, _ in embedding_scored]
    bm25_scores = dict(bm25_scored)
    vector_scores = dict(embedding_scored)

    rrf_hits, rrf_details = reciprocal_rank_fusion([bm25_hits, embedding_hits], k=60)

    # 該当なし判定: ベクトルのみヒットで閾値未満を除外し、上位 limit 件まで採る
    merged_hits = []
    filtered_out = []
    for hit_id in rrf_hits:
        if len(merged_hits) >= limit:
            break
        ranks = rrf_details[hit_id]["ranks"]
        vscore = vector_scores.get(hit_id)
        if "bm25" not in ranks and vscore is not None and vscore < min_score:
            filtered_out.append(hit_id)
            continue
        merged_hits.append(hit_id)

    debug_info = {
        "query": query_str,
        "tokenized_query": tokenized_query,
        "limit": limit,
        "candidates": candidates,
        "bm25_only": bm25_only,
        "min_vector_score": min_score,
        "embedding_provider": str(config.get("embedding_provider", "local")).lower(),
        "embedding_model": embedder.model_id if embedder is not None else None,
        "bm25_hits": bm25_hits,
        "bm25_scores": bm25_scores,
        "embedding_hits": embedding_hits,
        "embedding_scores": vector_scores,
        "filtered_out_below_min_score": filtered_out,
        "merged_hits": merged_hits,
        "rrf_details": {hit_id: rrf_details[hit_id] for hit_id in merged_hits},
    }

    os.makedirs(project_path("retrieval_debug"), exist_ok=True)
    safe_query = "".join(c if c.isalnum() else "_" for c in query_str)[:100]
    debug_path = project_path(f"retrieval_debug/search_{safe_query}.json")
    with open(debug_path, "w", encoding="utf-8") as f:
        json.dump(debug_info, f, ensure_ascii=False, indent=2)

    logger.info(f"Saved retrieval debug to {debug_path}")
    logger.info(f"BM25 hits: {len(bm25_hits)}")
    logger.info(f"Embedding hits: {len(embedding_hits)}")
    logger.info(f"Filtered out below min_vector_score: {len(filtered_out)}")
    logger.info(f"Merged hits: {len(merged_hits)}")

    chunk_map = _load_chunk_map(merged_hits)
    hits = []
    for rank, hit_id in enumerate(merged_hits, start=1):
        chunk = chunk_map.get(hit_id, {})
        ranks = rrf_details[hit_id]["ranks"]
        hits.append(
            {
                "rank": rank,
                "chunk_id": hit_id,
                "source_file": chunk.get("source_file"),
                "heading": chunk.get("heading"),
                "section_path": chunk.get("section_path", []),
                "text": chunk.get("text", ""),
                "rrf_score": rrf_details[hit_id]["fused_score"],
                "bm25_rank": ranks.get("bm25"),
                "bm25_score": bm25_scores.get(hit_id),
                "vector_rank": ranks.get("vector"),
                "vector_score": vector_scores.get(hit_id),
            }
        )

    return {
        "query": query_str,
        "limit": limit,
        "candidates": candidates,
        "min_vector_score": min_score,
        "hits": hits,
    }


def search(query_str: str, limit=None, candidates=None, bm25_only=False,
           min_score=None):
    """検索して上位チャンクIDのリストを返す（従来互換）。"""
    result = search_detailed(
        query_str, limit=limit, candidates=candidates, bm25_only=bm25_only,
        min_score=min_score,
    )
    return [hit["chunk_id"] for hit in result["hits"]]


SNIPPET_CHARS = 120


def summarize_result(result, snippet_chars=SNIPPET_CHARS):
    """search_detailed の結果を軽量版にする（本文 text → snippet）。

    エージェントが候補を眺める段階では本文全文は不要で、出力量が
    トークン消費と切り詰め再読込の主因になるため。必要な本文は
    get_chunks(chunk_id) で取得する想定。
    """
    hits = []
    for hit in result["hits"]:
        text = hit.get("text", "") or ""
        snippet = " ".join(text.split())[:snippet_chars]
        summary = {k: v for k, v in hit.items() if k != "text"}
        summary["snippet"] = snippet
        summary["snippet_truncated"] = len(" ".join(text.split())) > snippet_chars
        hits.append(summary)
    summarized = {k: v for k, v in result.items() if k != "hits"}
    summarized["summary"] = True
    summarized["hits"] = hits
    return summarized


def get_chunks(chunk_ids):
    """chunk_id 指定でチャンク本文を取得する。

    戻り値: {"chunks": [...入力順...], "missing": [見つからないID...]}
    埋め込みベクトルは含めない。
    """
    chunk_map = _load_chunk_map(list(chunk_ids))
    chunks = []
    missing = []
    for chunk_id in chunk_ids:
        chunk = chunk_map.get(chunk_id)
        if chunk is None:
            missing.append(chunk_id)
            continue
        chunks.append(
            {
                "chunk_id": chunk.get("chunk_id"),
                "source_file": chunk.get("source_file"),
                "heading": chunk.get("heading"),
                "section_path": chunk.get("section_path", []),
                "text": chunk.get("text", ""),
            }
        )
    return {"chunks": chunks, "missing": missing}


def search_batch(queries, limit=None, candidates=None, bm25_only=False,
                 min_score=None, summary=False):
    """複数クエリを1プロセスで処理する（モデル・索引確認は1回だけ）。

    戻り値: search_detailed 結果のリスト（入力順）。summary=True なら軽量版。
    """
    results = []
    for i, query in enumerate(queries):
        result = search_detailed(
            query, limit=limit, candidates=candidates, bm25_only=bm25_only,
            min_score=min_score, _ensure_index=(i == 0),
        )
        results.append(summarize_result(result) if summary else result)
    return results
