"""eval（Recall@k/MRR/該当なし）、閾値フィルタ、差分索引のテスト。"""
import json
import math
import os
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import main
from src import evaluator, searcher


def _chunk(i, text, source="doc.md", heading=None, embedding=None, model=None):
    chunk = {
        "chunk_id": f"{source}-chunk-{i}",
        "source_file": source,
        "heading": heading or f"見出し{i}",
        "heading_level": 2,
        "section_path": ["章", heading or f"見出し{i}"],
        "text": text,
    }
    if embedding is not None:
        chunk["embedding"] = embedding
        chunk["embedding_model"] = model
    return chunk


class _TempProjectTestCase(unittest.TestCase):
    provider = "none"

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir.name)
        os.environ["RAG_POC_PROJECT_ROOT"] = self.temp_dir.name
        from src import config, state

        self._orig_root = config.PROJECT_ROOT
        config.PROJECT_ROOT = self.temp_dir.name
        config._config_cache = None
        state.STATE_FILE = config.project_path("sync_state.json")
        for directory in ["input", "chunks", "parsed", "retrieval_debug"]:
            Path(directory).mkdir(parents=True, exist_ok=True)
        Path("config.json").write_text(
            json.dumps(
                {
                    "chunk_level": 2,
                    "search_limit": 7,
                    "embedding_provider": self.provider,
                    "embedding_model": "ruri-v3-30m",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        from src import config

        config.PROJECT_ROOT = self._orig_root
        config._config_cache = None
        os.chdir(self.original_cwd)
        self.temp_dir.cleanup()
        os.environ.pop("RAG_POC_PROJECT_ROOT", None)

    def _write_chunks(self, chunks, filename="doc.json"):
        Path(f"chunks/{filename}").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )


class EvaluatorTests(_TempProjectTestCase):
    def test_recall_mrr_and_no_answer_calculation(self):
        def fake_search(query):
            hits_map = {
                "q1": [
                    {"rank": 1, "chunk_id": "x", "source_file": "a.md", "heading": "h1"},
                    {"rank": 2, "chunk_id": "y", "source_file": "b.md", "heading": "h2"},
                ],
                "q2": [
                    {"rank": 1, "chunk_id": "z", "source_file": "c.md", "heading": "h3"},
                ],
                "q3": [],
                "q4": [
                    {"rank": 1, "chunk_id": "w", "source_file": "d.md", "heading": "h4"},
                ],
            }
            return {"hits": hits_map[query]}

        questions = [
            {"query": "q1", "relevant": [{"source_file": "b.md", "heading": "h2"}]},
            {"query": "q2", "relevant": [{"chunk_id": "missing"}]},
            {"query": "q3", "relevant": []},
            {"query": "q4", "relevant": []},
        ]
        result = evaluator.evaluate(questions, k=7, search_fn=fake_search)
        self.assertAlmostEqual(result["recall_at_k"], 0.5)
        self.assertAlmostEqual(result["mrr"], 0.25)  # (1/2 + 0) / 2
        self.assertEqual(result["results"][0]["first_relevant_rank"], 2)
        self.assertIsNone(result["results"][1]["first_relevant_rank"])
        self.assertEqual(result["no_answer"]["total"], 2)
        self.assertEqual(result["no_answer"]["correct"], 1)
        self.assertAlmostEqual(result["no_answer"]["accuracy"], 0.5)

    def test_load_questions_validation(self):
        Path("bad.jsonl").write_text('{"query": "q"}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            evaluator.load_questions("bad.jsonl")

        Path("bad2.jsonl").write_text("not json\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            evaluator.load_questions("bad2.jsonl")

        Path("empty.jsonl").write_text("\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            evaluator.load_questions("empty.jsonl")

    def test_eval_cli_json_and_invalid_input_exit_code(self):
        self._write_chunks([_chunk(1, "apple banana", heading="果物")])
        searcher.index_all_chunks()
        Path("questions.jsonl").write_text(
            json.dumps(
                {"query": "apple",
                 "relevant": [{"source_file": "doc.md", "heading": "果物"}]},
                ensure_ascii=False,
            )
            + "\n"
            + json.dumps({"query": "zzzqqq", "relevant": []}, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        stdout_capture = StringIO()
        with patch("sys.stdout", new=stdout_capture):
            with patch("sys.argv",
                       ["main.py", "eval", "--file", "questions.jsonl", "--json"]):
                exit_code = main.main()
        self.assertEqual(exit_code, 0)
        result = json.loads(stdout_capture.getvalue())
        self.assertAlmostEqual(result["recall_at_k"], 1.0)
        self.assertAlmostEqual(result["mrr"], 1.0)
        self.assertEqual(result["no_answer"]["correct"], 1)

        # 入力不正・ファイルなしは非ゼロ終了
        with patch("sys.argv", ["main.py", "eval", "--file", "nope.jsonl"]):
            self.assertEqual(main.main(), 1)


class FakeEmbedder:
    model_id = "local:fake@1"
    dim = 4

    def embed_query(self, text):
        if "unrelated" in text:
            return [0.0, 0.0, 0.0, 1.0]
        return [1.0, 0.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]


class ThresholdFilterTests(_TempProjectTestCase):
    provider = "local"

    def _setup_index(self):
        fake = FakeEmbedder()
        chunks = [
            _chunk(1, "apple fruit", embedding=[1.0, 0.0, 0.0, 0.0],
                   model=fake.model_id),
            # クエリ [1,0,0,0] との類似度 0.9（閾値以上）
            _chunk(2, "banana yellow",
                   embedding=[0.9, math.sqrt(1 - 0.81), 0.0, 0.0],
                   model=fake.model_id),
            # 類似度 0.7（閾値未満、BM25でもヒットしない）
            _chunk(3, "cherry red",
                   embedding=[0.7, math.sqrt(1 - 0.49), 0.0, 0.0],
                   model=fake.model_id),
        ]
        self._write_chunks(chunks)
        searcher.index_all_chunks(embedder=fake)
        return fake

    def test_vector_only_below_threshold_is_filtered(self):
        fake = self._setup_index()
        with patch("src.searcher.get_embedder", return_value=fake):
            result = searcher.search_detailed("apple", min_score=0.82)
        ids = [h["chunk_id"] for h in result["hits"]]
        self.assertIn("doc.md-chunk-1", ids)       # BM25 + ベクトル
        self.assertIn("doc.md-chunk-2", ids)       # ベクトルのみ 0.9
        self.assertNotIn("doc.md-chunk-3", ids)    # ベクトルのみ 0.7 → 除外
        hit2 = next(h for h in result["hits"] if h["chunk_id"] == "doc.md-chunk-2")
        self.assertAlmostEqual(hit2["vector_score"], 0.9, places=5)
        self.assertIsNone(hit2["bm25_score"])
        hit1 = next(h for h in result["hits"] if h["chunk_id"] == "doc.md-chunk-1")
        self.assertIsNotNone(hit1["bm25_score"])

        # 閾値を下げれば chunk-3 も残る
        with patch("src.searcher.get_embedder", return_value=fake):
            result = searcher.search_detailed("apple", min_score=0.5)
        self.assertIn("doc.md-chunk-3", [h["chunk_id"] for h in result["hits"]])

    def test_bm25_hit_is_kept_even_below_threshold(self):
        fake = self._setup_index()
        # "cherry" は chunk-3 にBM25ヒット。クエリベクトルは [1,0,0,0] で
        # chunk-3 の類似度は 0.7 だが、BM25根拠があるので残る
        with patch("src.searcher.get_embedder", return_value=fake):
            result = searcher.search_detailed("cherry", min_score=0.82)
        self.assertIn("doc.md-chunk-3", [h["chunk_id"] for h in result["hits"]])

    def test_no_answer_when_all_below_threshold(self):
        fake = self._setup_index()
        with patch("src.searcher.get_embedder", return_value=fake):
            result = searcher.search_detailed("unrelated topic", min_score=0.82)
        self.assertEqual(result["hits"], [])


class IncrementalIndexTests(_TempProjectTestCase):
    def test_add_change_delete_and_noop(self):
        self._write_chunks([_chunk(1, "apple banana"), _chunk(2, "cherry date")])
        stats = searcher.index_all_chunks()
        self.assertEqual(stats["mode"], "rebuild")

        # 変更なし再実行は noop
        stats = searcher.index_all_chunks()
        self.assertEqual(stats["mode"], "noop")

        # 追加
        self._write_chunks(
            [_chunk(1, "apple banana"), _chunk(2, "cherry date"),
             _chunk(3, "elderberry fig")]
        )
        stats = searcher.index_all_chunks()
        self.assertEqual(stats["mode"], "incremental")
        self.assertEqual((stats["added"], stats["changed"], stats["deleted"]), (1, 0, 0))
        result = searcher.search_detailed("elderberry", bm25_only=True)
        self.assertEqual([h["chunk_id"] for h in result["hits"]], ["doc.md-chunk-3"])

        # 変更: 旧テキストではヒットせず、新テキストでヒットする
        self._write_chunks(
            [_chunk(1, "apple banana"), _chunk(2, "grape kiwi"),
             _chunk(3, "elderberry fig")]
        )
        stats = searcher.index_all_chunks()
        self.assertEqual((stats["added"], stats["changed"], stats["deleted"]), (0, 1, 0))
        self.assertEqual(
            searcher.search_detailed("cherry", bm25_only=True)["hits"], []
        )
        result = searcher.search_detailed("grape", bm25_only=True)
        self.assertEqual([h["chunk_id"] for h in result["hits"]], ["doc.md-chunk-2"])

        # 削除: ヒットしなくなる
        self._write_chunks([_chunk(1, "apple banana"), _chunk(2, "grape kiwi")])
        stats = searcher.index_all_chunks()
        self.assertEqual((stats["added"], stats["changed"], stats["deleted"]), (0, 0, 1))
        self.assertEqual(
            searcher.search_detailed("elderberry", bm25_only=True)["hits"], []
        )

        # 重複登録がない（Whoosh の文書数がチャンク数と一致）
        from whoosh.index import open_dir
        ix = open_dir("whoosh_index")
        with ix.searcher() as s:
            self.assertEqual(s.doc_count(), 2)

    def test_schema_mismatch_falls_back_to_rebuild(self):
        self._write_chunks([_chunk(1, "apple banana")])
        searcher.index_all_chunks()
        meta = json.loads(Path("index_meta.json").read_text(encoding="utf-8"))
        meta["schema_version"] = 1
        Path("index_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        stats = searcher.index_all_chunks()
        self.assertEqual(stats["mode"], "rebuild")

    def test_force_rebuild(self):
        self._write_chunks([_chunk(1, "apple banana")])
        searcher.index_all_chunks()
        stats = searcher.index_all_chunks(force_rebuild=True)
        self.assertEqual(stats["mode"], "rebuild")


class IncrementalVectorIndexTests(_TempProjectTestCase):
    provider = "local"

    def test_vector_add_change_delete(self):
        fake = FakeEmbedder()
        self._write_chunks([
            _chunk(1, "apple", embedding=[1.0, 0.0, 0.0, 0.0], model=fake.model_id),
        ])
        stats = searcher.index_all_chunks(embedder=fake)
        self.assertEqual(stats["vector_count"], 1)

        # 追加（ベクトル付き）
        self._write_chunks([
            _chunk(1, "apple", embedding=[1.0, 0.0, 0.0, 0.0], model=fake.model_id),
            _chunk(2, "banana", embedding=[0.95, math.sqrt(1 - 0.9025), 0.0, 0.0],
                   model=fake.model_id),
        ])
        stats = searcher.index_all_chunks(embedder=fake)
        self.assertEqual(stats["mode"], "incremental")
        self.assertEqual(stats["vector_count"], 2)
        with patch("src.searcher.get_embedder", return_value=fake):
            result = searcher.search_detailed("apple", min_score=0.82)
        self.assertIn("doc.md-chunk-2", [h["chunk_id"] for h in result["hits"]])

        # 削除後はベクトル検索でもヒットしない
        self._write_chunks([
            _chunk(1, "apple", embedding=[1.0, 0.0, 0.0, 0.0], model=fake.model_id),
        ])
        stats = searcher.index_all_chunks(embedder=fake)
        self.assertEqual(stats["deleted"], 1)
        self.assertEqual(stats["vector_count"], 1)
        with patch("src.searcher.get_embedder", return_value=fake):
            result = searcher.search_detailed("apple", min_score=0.82)
        self.assertNotIn("doc.md-chunk-2", [h["chunk_id"] for h in result["hits"]])


if __name__ == "__main__":
    unittest.main()
