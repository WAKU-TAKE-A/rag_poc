"""検索品質の測定（Recall@k / MRR / 該当なし判定の正誤）。

評価セットは JSONL で、各行は次の形式:

    {"query": "質問", "relevant": [{"source_file": "doc.md", "heading": "見出し"}]}
    {"query": "質問", "relevant": [{"chunk_id": "doc.md-chunk-3"}]}
    {"query": "無関係な質問", "relevant": []}

chunk_id はチャンク挿入でずれるため、source_file + heading 形式を推奨する。
relevant が空の行は「該当なしが正解」の質問として、ヒット0件かどうかで判定する。
"""
import json

from src.logger import logger
from src.searcher import search_detailed


def load_questions(path):
    """評価セットJSONLを読み、検証して質問リストを返す。不正なら ValueError。"""
    questions = []
    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()
    for lineno, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{lineno}: JSONとして読めません: {e}") from e
        if not isinstance(item, dict):
            raise ValueError(f"{path}:{lineno}: オブジェクト形式で書いてください")
        query = item.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"{path}:{lineno}: 'query'（文字列）が必要です")
        relevant = item.get("relevant")
        if not isinstance(relevant, list):
            raise ValueError(f"{path}:{lineno}: 'relevant'（リスト）が必要です")
        for entry in relevant:
            if not isinstance(entry, dict) or not (
                entry.get("chunk_id") or entry.get("source_file")
            ):
                raise ValueError(
                    f"{path}:{lineno}: relevant の各要素には chunk_id か "
                    "source_file（+ heading）が必要です"
                )
        questions.append({"query": query, "relevant": relevant})
    if not questions:
        raise ValueError(f"{path}: 質問が1件もありません")
    return questions


def _is_relevant(hit, entry):
    if entry.get("chunk_id"):
        return hit["chunk_id"] == entry["chunk_id"].replace("\\", "/")
    # source_file は相対パス（'/' 区切り）。Windows表記で書かれていても照合する
    hit_source = (hit.get("source_file") or "").replace("\\", "/")
    entry_source = (entry.get("source_file") or "").replace("\\", "/")
    if hit_source != entry_source:
        return False
    heading = entry.get("heading")
    return heading is None or hit.get("heading") == heading


def evaluate(questions, k=7, bm25_only=False, min_score=None, candidates=None, search_fn=None):
    """質問リストを検索して Recall@k / MRR / 該当なし判定を測る。

    search_fn はテスト用の差し替え口（既定は search_detailed）。
    """
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if search_fn is None:
        def search_fn(query):
            return search_detailed(
                query, limit=k, candidates=candidates,
                bm25_only=bm25_only, min_score=min_score
            )

    results = []
    recalls = []
    reciprocal_ranks = []
    no_answer_total = 0
    no_answer_correct = 0

    for item in questions:
        query = item["query"]
        relevant = item["relevant"]
        hits = search_fn(query)["hits"]

        if not relevant:
            no_answer_total += 1
            correct = len(hits) == 0
            if correct:
                no_answer_correct += 1
            results.append(
                {
                    "query": query,
                    "relevant_count": 0,
                    "found": 0,
                    "recall": None,
                    "first_relevant_rank": None,
                    "no_answer_correct": correct,
                    "hit_chunk_ids": [h["chunk_id"] for h in hits],
                }
            )
            continue

        found_entries = 0
        first_rank = None
        for entry in relevant:
            for hit in hits:
                if _is_relevant(hit, entry):
                    found_entries += 1
                    if first_rank is None or hit["rank"] < first_rank:
                        first_rank = hit["rank"]
                    break
        recall = found_entries / len(relevant)
        recalls.append(recall)
        reciprocal_ranks.append(1.0 / first_rank if first_rank else 0.0)
        results.append(
            {
                "query": query,
                "relevant_count": len(relevant),
                "found": found_entries,
                "recall": recall,
                "first_relevant_rank": first_rank,
                "no_answer_correct": None,
                "hit_chunk_ids": [h["chunk_id"] for h in hits],
            }
        )
        logger.info(
            f"eval: '{query}' recall@{k}={recall:.3f} first_rank={first_rank}"
        )

    return {
        "k": k,
        "candidates": candidates,
        "questions": len(questions),
        "relevant_questions": len(recalls),
        "recall_at_k": sum(recalls) / len(recalls) if recalls else None,
        "mrr": (
            sum(reciprocal_ranks) / len(reciprocal_ranks)
            if reciprocal_ranks else None
        ),
        "no_answer": {
            "total": no_answer_total,
            "correct": no_answer_correct,
            "accuracy": (
                no_answer_correct / no_answer_total if no_answer_total else None
            ),
        },
        "results": results,
    }
