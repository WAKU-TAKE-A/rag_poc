"""v0.10.0 追加改善のテスト: 閾値・極短チャンク・Converter再利用・
軽量検索/batch/get・並列パース・分割無効化。"""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import main
from src import chunker, parser as parser_module, searcher


class TempProjectTestCase(unittest.TestCase):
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
        Path("config.json").write_text(
            json.dumps({"chunk_level": 2, "chunk_max_chars": 1000}),
            encoding="utf-8",
        )

    def tearDown(self):
        os.chdir(self.original_cwd)
        self.temp_dir.cleanup()
        os.environ.pop("RAG_POC_PROJECT_ROOT", None)


class HeadingOnlyChunkTests(TempProjectTestCase):
    def _chunk(self, markdown):
        Path("parsed/doc.md").write_text(markdown, encoding="utf-8")
        out = chunker.chunk_markdown("parsed/doc.md", chunk_level=2,
                                     chunk_max_chars=1000)
        return json.loads(Path(out).read_text(encoding="utf-8"))

    def test_heading_only_merged_into_next_chunk(self):
        chunks = self._chunk(
            "# Title\n\n## 第６章 入退場\n\n## 遅刻の扱い\n遅刻したら届け出る。\n"
        )
        self.assertEqual(len(chunks), 1)
        # 見出しテキストは情報として次チャンク冒頭に残る
        self.assertIn("第６章 入退場", chunks[0]["text"])
        self.assertIn("遅刻したら届け出る", chunks[0]["text"])
        self.assertEqual(chunks[0]["heading"], "遅刻の扱い")

    def test_heading_only_at_end_merged_into_previous(self):
        chunks = self._chunk(
            "## 本文あり\nこれは本文です。\n\n## 末尾の見出し\n"
        )
        self.assertEqual(len(chunks), 1)
        self.assertIn("末尾の見出し", chunks[0]["text"])
        self.assertIn("これは本文です", chunks[0]["text"])

    def test_short_chunk_with_body_is_never_dropped(self):
        chunks = self._chunk(
            "## 注意\n注意: 電源を切ること。\n\n## 次節\n本文です。\n"
        )
        self.assertEqual(len(chunks), 2)
        self.assertIn("注意: 電源を切ること", chunks[0]["text"])

    def test_document_of_headings_only_is_kept(self):
        chunks = self._chunk("## 見出し1\n\n## 見出し2\n")
        self.assertGreaterEqual(len(chunks), 1)
        joined = "\n".join(c["text"] for c in chunks)
        self.assertIn("見出し1", joined)
        self.assertIn("見出し2", joined)


class ThresholdTests(unittest.TestCase):
    def test_default_min_vector_score_is_084(self):
        self.assertEqual(searcher.DEFAULT_MIN_VECTOR_SCORE, 0.84)
        self.assertEqual(searcher._resolve_min_score({}, None), 0.84)


class ConverterReuseTests(TempProjectTestCase):
    def test_converter_created_once_per_do_ocr(self):
        created = []

        class FakeConverter:
            def __init__(self):
                created.append(self)
                self.format_to_options = {}

            def convert(self, path):
                doc = MagicMock()
                doc.export_to_markdown.return_value = "# converted\n"
                return MagicMock(document=doc)

        fake_docling = types.ModuleType("docling")
        fake_dc = types.ModuleType("docling.document_converter")
        fake_dc.DocumentConverter = FakeConverter
        fake_dm = types.ModuleType("docling.datamodel")
        fake_bm = types.ModuleType("docling.datamodel.base_models")
        fake_bm.InputFormat = types.SimpleNamespace(PDF="pdf")
        modules = {
            "docling": fake_docling,
            "docling.document_converter": fake_dc,
            "docling.datamodel": fake_dm,
            "docling.datamodel.base_models": fake_bm,
        }
        parser_module._converter_cache.clear()
        try:
            with patch.dict(sys.modules, modules):
                parser_module.convert_to_markdown("input/a.pdf")
                parser_module.convert_to_markdown("input/b.pdf")
            self.assertEqual(len(created), 1)
        finally:
            parser_module._converter_cache.clear()

    def test_resolve_parse_workers(self):
        self.assertEqual(parser_module.resolve_parse_workers(0, cpu_count=10), 3)
        self.assertEqual(parser_module.resolve_parse_workers(None, cpu_count=10), 3)
        self.assertEqual(parser_module.resolve_parse_workers(0, cpu_count=2), 1)
        self.assertEqual(parser_module.resolve_parse_workers(0, cpu_count=1), 1)
        self.assertEqual(parser_module.resolve_parse_workers(2, cpu_count=10), 2)
        self.assertEqual(parser_module.resolve_parse_workers(8, cpu_count=10), 8)


class SummaryBatchGetTests(TempProjectTestCase):
    def _write_chunks(self):
        payload = [
            {"chunk_id": "doc.md-chunk-1", "source_file": "doc.md",
             "heading": "h1", "heading_level": 1, "section_path": ["h1"],
             "text": "あ" * 300, "embedding": [0.1] * 4},
            {"chunk_id": "doc.md-chunk-2", "source_file": "doc.md",
             "heading": "h2", "heading_level": 1, "section_path": ["h2"],
             "text": "short body"},
        ]
        Path("chunks/doc.json").write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def test_summarize_replaces_text_with_snippet(self):
        result = {"query": "q", "limit": 7, "candidates": 35,
                  "min_vector_score": 0.84,
                  "hits": [{"rank": 1, "chunk_id": "c1", "text": "x" * 300}]}
        summarized = searcher.summarize_result(result)
        hit = summarized["hits"][0]
        self.assertNotIn("text", hit)
        self.assertEqual(len(hit["snippet"]), 120)
        self.assertTrue(hit["snippet_truncated"])
        self.assertTrue(summarized["summary"])
        # 元の結果は変更しない
        self.assertIn("text", result["hits"][0])

    def test_get_chunks_order_missing_and_no_embedding(self):
        self._write_chunks()
        result = searcher.get_chunks(["doc.md-chunk-2", "missing-id",
                                      "doc.md-chunk-1"])
        self.assertEqual([c["chunk_id"] for c in result["chunks"]],
                         ["doc.md-chunk-2", "doc.md-chunk-1"])
        self.assertEqual(result["missing"], ["missing-id"])
        self.assertNotIn("embedding", result["chunks"][1])

    def test_get_cmd_exit_code(self):
        self._write_chunks()
        args = types.SimpleNamespace(chunk_ids=["doc.md-chunk-1"], json=True)
        with patch("sys.stdout"):
            self.assertEqual(main.get_cmd(args), 0)
        args = types.SimpleNamespace(chunk_ids=["nope"], json=True)
        with patch("sys.stdout"):
            self.assertEqual(main.get_cmd(args), 1)

    def test_batch_queries_loader_text_and_jsonl(self):
        Path("queries.txt").write_text(
            'first query\n\n{"query": "second query"}\n', encoding="utf-8")
        self.assertEqual(main._load_batch_queries("queries.txt"),
                         ["first query", "second query"])
        Path("empty.txt").write_text("\n\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            main._load_batch_queries("empty.txt")

    def test_search_batch_ensures_index_once(self):
        calls = []

        def fake_detailed(query, **kwargs):
            calls.append((query, kwargs.get("_ensure_index")))
            return {"query": query, "hits": []}

        with patch.object(searcher, "search_detailed", side_effect=fake_detailed):
            results = searcher.search_batch(["a", "b", "c"], summary=True)
        self.assertEqual(calls, [("a", True), ("b", False), ("c", False)])
        self.assertTrue(all(r["summary"] for r in results))


class ParallelSyncTests(TempProjectTestCase):
    def test_sync_parallel_parse_partial_failure(self):
        Path("input/a.md").write_text("# a\n", encoding="utf-8")
        Path("input/b.md").write_text("# b\n", encoding="utf-8")
        Path("config.json").write_text(
            json.dumps({"chunk_level": 2, "parse_workers": 2}),
            encoding="utf-8")
        from src import config
        config._config_cache = None

        def fake_parallel(files, workers):
            self.assertEqual(workers, 2)
            self.assertEqual(len(files), 2)
            return [
                (files[0], "parsed/a.md", None),
                (files[1], None, "RuntimeError: boom"),
            ]

        args = types.SimpleNamespace(rebuild=False, parse_workers=None)
        with patch("src.parser.convert_files_parallel",
                   side_effect=fake_parallel), \
             patch("src.chunker.chunk_markdown", return_value="chunks/a.json"), \
             patch("src.embedder.embed_chunks", return_value=True), \
             patch("src.searcher.index_all_chunks"):
            code = main.sync_cmd(args)
        # 1ファイル失敗でも他方は完了し、終了コードは1
        self.assertEqual(code, 1)
        state = json.loads(Path("sync_state.json").read_text(encoding="utf-8"))
        statuses = {k: v["status"] for k, v in state["files"].items()}
        self.assertIn("embedded", statuses.values())
        self.assertEqual(len(statuses), 1)

    def test_split_pages_zero_disables_auto_split(self):
        # pdf_split_pages=0 でも config コマンドが受理し、sync が分割しない
        args = types.SimpleNamespace(
            max_size=None, backup_count=None, ocr=None, split_pages=0,
            chunk_level=None, llm_model=None, llm_temperature=None,
            llm_system_prompt=None, llm_user_prompt=None, search_limit=None,
            embed_workers=None, chunk_max_chars=None, embedding_provider=None,
            embedding_model=None, search_candidates=None,
            min_vector_score=None, parse_workers=None,
        )
        self.assertEqual(main.config_cmd(args), 0)
        config = json.loads(Path("config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["pdf_split_pages"], 0)


if __name__ == "__main__":
    unittest.main()
