"""検索契約のテスト: 候補プール、--limit/--bm25-only、search --json、終了コード。"""
import json
import os
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import main
from src import searcher


def _chunk(i, text, source="doc.md"):
    return {
        "chunk_id": f"{source}-chunk-{i}",
        "source_file": source,
        "heading": f"見出し{i}",
        "heading_level": 2,
        "section_path": ["章", f"見出し{i}"],
        "text": text,
    }


class SearchContractTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_cwd = os.getcwd()
        os.chdir(self.temp_dir.name)
        os.environ["RAG_POC_PROJECT_ROOT"] = self.temp_dir.name

        from src import config, state
        config.PROJECT_ROOT = self.temp_dir.name
        config._config_cache = None
        state.STATE_FILE = config.project_path("sync_state.json")

        for directory in ["input", "chunks", "parsed", "retrieval_debug"]:
            Path(directory).mkdir(parents=True, exist_ok=True)

        # BM25のみ構成にして実モデルなしで索引・検索を通す
        Path("config.json").write_text(
            json.dumps(
                {
                    "chunk_level": 2,
                    "search_limit": 3,
                    "embedding_provider": "none",
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        os.chdir(self.original_cwd)
        self.temp_dir.cleanup()
        if "RAG_POC_PROJECT_ROOT" in os.environ:
            del os.environ["RAG_POC_PROJECT_ROOT"]

    def _write_chunks_and_index(self, chunks):
        Path("chunks/doc.json").write_text(
            json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        searcher.index_all_chunks()

    def test_candidate_pool_exceeds_limit(self):
        # 共通語を含むチャンクを40件用意し、limit=3 でも候補は30件取得される
        chunks = [_chunk(i, f"共通の話題 その{i} apple banana") for i in range(1, 41)]
        self._write_chunks_and_index(chunks)

        result = searcher.search_detailed("apple")
        self.assertEqual(result["limit"], 3)
        self.assertEqual(result["candidates"], 30)  # max(30, 3*5)
        self.assertEqual(len(result["hits"]), 3)

        debug = json.loads(
            Path("retrieval_debug/search_apple.json").read_text(encoding="utf-8")
        )
        self.assertEqual(debug["candidates"], 30)
        self.assertEqual(len(debug["bm25_hits"]), 30)

    def test_limit_and_candidates_override(self):
        chunks = [_chunk(i, f"apple banana {i}") for i in range(1, 11)]
        self._write_chunks_and_index(chunks)

        result = searcher.search_detailed("apple", limit=2, candidates=5)
        self.assertEqual(result["limit"], 2)
        self.assertEqual(result["candidates"], 5)
        self.assertEqual(len(result["hits"]), 2)
        self.assertEqual([h["rank"] for h in result["hits"]], [1, 2])

        # candidates < limit は limit まで引き上げられる
        result = searcher.search_detailed("apple", limit=4, candidates=2)
        self.assertEqual(result["candidates"], 4)

    def test_bm25_only_skips_vector(self):
        chunks = [_chunk(1, "apple banana")]
        self._write_chunks_and_index(chunks)

        fake_embedder = MagicMock()
        fake_embedder.model_id = "local:fake"
        fake_embedder.dim = 256
        with patch("src.searcher.get_embedder", return_value=fake_embedder), \
             patch("src.searcher.ensure_indexes_ready"):
            result = searcher.search_detailed("apple", bm25_only=True)

        fake_embedder.embed_query.assert_not_called()
        self.assertEqual(len(result["hits"]), 1)
        self.assertIsNone(result["hits"][0]["vector_rank"])
        self.assertEqual(result["hits"][0]["bm25_rank"], 1)

    def test_search_json_output_is_pure_and_structured(self):
        chunks = [_chunk(1, "apple banana"), _chunk(2, "apple cherry")]
        self._write_chunks_and_index(chunks)

        stdout_capture = StringIO()
        with patch("sys.stdout", new=stdout_capture):
            with patch("sys.argv", ["main.py", "search", "apple", "--json"]):
                exit_code = main.main()

        self.assertEqual(exit_code, 0)
        # stdout 全体がJSONとしてパースできる（ログ混入なし）
        result = json.loads(stdout_capture.getvalue())
        self.assertEqual(result["query"], "apple")
        self.assertEqual(result["limit"], 3)
        self.assertGreaterEqual(len(result["hits"]), 1)
        hit = result["hits"][0]
        for key in ["rank", "chunk_id", "source_file", "heading",
                    "section_path", "text", "rrf_score",
                    "bm25_rank", "vector_rank"]:
            self.assertIn(key, hit)
        self.assertEqual(hit["source_file"], "doc.md")
        self.assertEqual(hit["section_path"][0], "章")
        self.assertIsNone(hit["vector_rank"])  # provider=none

    def test_search_human_output_lists_hits(self):
        chunks = [_chunk(1, "apple banana")]
        self._write_chunks_and_index(chunks)

        stdout_capture = StringIO()
        with patch("sys.stdout", new=stdout_capture):
            with patch("sys.argv", ["main.py", "search", "apple", "--limit", "1"]):
                exit_code = main.main()

        self.assertEqual(exit_code, 0)
        output = stdout_capture.getvalue()
        self.assertIn("1. [doc.md]", output)
        self.assertIn("見出し1", output)

    def test_zero_hits_is_success_with_empty_json(self):
        chunks = [_chunk(1, "apple banana")]
        self._write_chunks_and_index(chunks)

        stdout_capture = StringIO()
        with patch("sys.stdout", new=stdout_capture):
            with patch("sys.argv", ["main.py", "search", "zzzqqq", "--json"]):
                exit_code = main.main()

        self.assertEqual(exit_code, 0)
        result = json.loads(stdout_capture.getvalue())
        self.assertEqual(result["hits"], [])

    def test_error_exit_code_nonzero(self):
        # 存在しないファイルのパースは失敗として非ゼロ
        with patch("sys.argv", ["main.py", "parse", "input/nonexistent.pdf"]):
            self.assertEqual(main.main(), 1)

        # 存在しないPDFの分割も非ゼロ
        with patch("sys.argv", ["main.py", "split", "input/nonexistent.pdf"]):
            self.assertEqual(main.main(), 1)

        # 検索側の例外も非ゼロ（握りつぶさない）
        with patch("src.searcher.search_detailed",
                   side_effect=RuntimeError("boom")):
            with patch("sys.argv", ["main.py", "search", "apple", "--json"]):
                self.assertEqual(main.main(), 1)

    def test_batch_partial_failure_exit_code(self):
        # 一部成功・一部失敗のバッチは処理継続しつつ非ゼロ
        Path("parsed/a.md").write_text("# a\n本文\n", encoding="utf-8")
        Path("parsed/b.md").write_text("# b\n本文\n", encoding="utf-8")

        def flaky_chunk(path, **kwargs):
            if path.endswith("b.md"):
                raise RuntimeError("chunk failed")
            return "chunks/a.json"

        with patch("src.chunker.chunk_markdown", side_effect=flaky_chunk):
            with patch("sys.argv", ["main.py", "chunk", "parsed/"]):
                self.assertEqual(main.main(), 1)


if __name__ == "__main__":
    unittest.main()
