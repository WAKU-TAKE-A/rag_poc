"""input/ サブフォルダ対応（input_depth）のテスト。"""
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import main
from src import chunker, parser as parser_module
from src.input_scan import collect_files, validate_input_depth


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
            json.dumps({"chunk_level": 2, "chunk_max_chars": 1000,
                        "input_depth": 1, "parse_workers": 1,
                        "pdf_split_pages": 0}),
            encoding="utf-8",
        )

    def tearDown(self):
        os.chdir(self.original_cwd)
        self.temp_dir.cleanup()
        os.environ.pop("RAG_POC_PROJECT_ROOT", None)

    def _write(self, rel, text="# Title\n\n## Section\nbody text here.\n"):
        path = Path(rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path


class CollectFilesTests(TempProjectTestCase):
    def setUp(self):
        super().setUp()
        self._write("input/top.md")
        self._write("input/sub/one.md")
        self._write("input/sub/deep/two.md")
        self._write("input/.hidden/secret.md")
        self._write("input/.hiddenfile.md")
        self._write("input/sub/note.txt")

    def _rel(self, files):
        return [os.path.relpath(f, "input").replace(os.sep, "/") for f in files]

    def test_depth_0_top_only(self):
        self.assertEqual(self._rel(collect_files("input", depth=0)), ["top.md"])

    def test_depth_1_one_level(self):
        self.assertEqual(self._rel(collect_files("input", depth=1)),
                         ["sub/one.md", "top.md"])

    def test_depth_2_and_unlimited(self):
        expected = ["sub/deep/two.md", "sub/one.md", "top.md"]
        self.assertEqual(self._rel(collect_files("input", depth=2)), expected)
        self.assertEqual(self._rel(collect_files("input", depth=-1)), expected)

    def test_hidden_and_unsupported_excluded(self):
        found = self._rel(collect_files("input", depth=-1))
        self.assertNotIn(".hidden/secret.md", found)
        self.assertNotIn(".hiddenfile.md", found)
        self.assertNotIn("sub/note.txt", found)

    def test_symlinks_not_followed(self):
        try:
            os.symlink(os.path.abspath("input/sub"), "input/linkdir")
            os.symlink(os.path.abspath("input/top.md"), "input/link.md")
        except (OSError, NotImplementedError):
            self.skipTest("symlink not available")
        found = self._rel(collect_files("input", depth=-1))
        self.assertNotIn("linkdir/one.md", found)
        self.assertNotIn("link.md", found)

    def test_invalid_depth(self):
        for bad in [-2, "x", None, 1.5]:
            with self.assertRaises(ValueError):
                validate_input_depth(bad)
        self.assertEqual(validate_input_depth(-1), -1)


class MirrorLayoutTests(TempProjectTestCase):
    def _fake_docling(self, created):
        class FakeConverter:
            def __init__(self):
                created.append(self)
                self.format_to_options = {}

            def convert(self, path):
                doc = MagicMock()
                doc.export_to_markdown.return_value = (
                    f"## Section\nbody of {path}.\n")
                return MagicMock(document=doc)

        fake_dc = types.ModuleType("docling.document_converter")
        fake_dc.DocumentConverter = FakeConverter
        fake_bm = types.ModuleType("docling.datamodel.base_models")
        fake_bm.InputFormat = types.SimpleNamespace(PDF="pdf")
        return {
            "docling": types.ModuleType("docling"),
            "docling.document_converter": fake_dc,
            "docling.datamodel": types.ModuleType("docling.datamodel"),
            "docling.datamodel.base_models": fake_bm,
        }

    def test_same_name_in_different_folders_does_not_collide(self):
        self._write("input/doc.pdf", "x")
        self._write("input/sub/doc.pdf", "x")
        self._write("input/other/doc.pdf", "x")
        parser_module._converter_cache.clear()
        try:
            with patch.dict(sys.modules, self._fake_docling([])):
                out_top = parser_module.convert_to_markdown("input/doc.pdf")
                out_sub = parser_module.convert_to_markdown("input/sub/doc.pdf")
                out_other = parser_module.convert_to_markdown("input/other/doc.pdf")
        finally:
            parser_module._converter_cache.clear()
        rel = lambda p: os.path.relpath(p).replace(os.sep, "/")
        self.assertEqual(rel(out_top), "parsed/doc.md")
        self.assertEqual(rel(out_sub), "parsed/sub/doc.md")
        self.assertEqual(rel(out_other), "parsed/other/doc.md")
        for p in [out_top, out_sub, out_other]:
            self.assertTrue(Path(p).exists())

        # チャンク化もミラー配置で、直下のIDは従来どおり
        chunk_top = chunker.chunk_markdown(out_top, chunk_level=2)
        chunk_sub = chunker.chunk_markdown(out_sub, chunk_level=2)
        self.assertEqual(rel(chunk_top), "chunks/doc.json")
        self.assertEqual(rel(chunk_sub), "chunks/sub/doc.json")
        top = json.loads(Path(chunk_top).read_text(encoding="utf-8"))
        sub = json.loads(Path(chunk_sub).read_text(encoding="utf-8"))
        self.assertEqual(top[0]["source_file"], "doc.md")
        self.assertEqual(top[0]["chunk_id"], "doc.md-chunk-1")
        self.assertEqual(sub[0]["source_file"], "sub/doc.md")
        self.assertEqual(sub[0]["chunk_id"], "sub/doc.md-chunk-1")

    def test_split_parts_stay_in_subfolder(self):
        from pypdf import PdfWriter
        writer = PdfWriter()
        for _ in range(5):
            writer.add_blank_page(width=200, height=200)
        Path("input/sub").mkdir(parents=True, exist_ok=True)
        Path("input/other").mkdir(parents=True, exist_ok=True)
        with open("input/sub/big.pdf", "wb") as f:
            writer.write(f)
        with open("input/other/big.pdf", "wb") as f:
            writer.write(f)

        parts = parser_module.split_pdf("input/sub/big.pdf", pages_per_file=2)
        rel = [os.path.relpath(p).replace(os.sep, "/") for p in parts]
        self.assertEqual(rel, ["input/sub/big_part1.pdf",
                               "input/sub/big_part2.pdf",
                               "input/sub/big_part3.pdf"])
        self.assertTrue(Path("input/sub/big.pdf.org").exists())
        self.assertFalse(Path("input/big_part1.pdf").exists())
        # 別フォルダの同名PDFは無傷で、パートも衝突しない
        parts2 = parser_module.split_pdf("input/other/big.pdf", pages_per_file=2)
        self.assertTrue(all("input/other/" in os.path.relpath(p).replace(os.sep, "/")
                            for p in parts2))


class SyncSubfolderTests(TempProjectTestCase):
    def _sync(self, input_depth=None):
        # Doclingなしで検証するため、convert はミラー配置を模してコピーする
        def fake_convert(input_path):
            rel = os.path.relpath(os.path.abspath(input_path),
                                  os.path.abspath("input"))
            out = Path("parsed") / Path(rel).with_suffix(".md")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(Path(input_path).read_text(encoding="utf-8"),
                           encoding="utf-8")
            return str(out)

        args = types.SimpleNamespace(rebuild=False, parse_workers=1,
                                     input_depth=input_depth)
        with patch("src.parser.convert_to_markdown", side_effect=fake_convert), \
             patch("src.searcher.index_all_chunks"):
            return main.sync_cmd(args)

    def _state(self):
        return json.loads(Path("sync_state.json").read_text(encoding="utf-8"))

    def test_sync_subfolder_diff_and_deletion(self):
        self._write("input/top.md")
        self._write("input/sub/doc.md")
        self._write("input/sub/deep/deep.md")
        with patch("src.embedder.embed_chunks", return_value=True):
            self.assertEqual(self._sync(), 0)
        files = self._state()["files"]
        # depth=1 既定: 1階層下まで。状態キーは '/' 区切り
        self.assertIn("input/top.md", files)
        self.assertIn("input/sub/doc.md", files)
        self.assertNotIn("input/sub/deep/deep.md", files)
        self.assertEqual(files["input/sub/doc.md"]["parsed_file"],
                         "parsed/sub/doc.md")
        self.assertEqual(files["input/sub/doc.md"]["chunk_file"],
                         "chunks/sub/doc.json")
        self.assertTrue(Path("chunks/sub/doc.json").exists())
        chunks = json.loads(Path("chunks/sub/doc.json").read_text(encoding="utf-8"))
        self.assertEqual(chunks[0]["source_file"], "sub/doc.md")

        # 変更検出: サブフォルダ内ファイルを変更すると再処理される
        self._write("input/sub/doc.md",
                    "# Title\n\n## Section\nchanged body text.\n")
        with patch("src.embedder.embed_chunks", return_value=True) as embed:
            self.assertEqual(self._sync(), 0)
        self.assertEqual(embed.call_count, 1)

        # 削除追随: 生成物も消える
        Path("input/sub/doc.md").unlink()
        with patch("src.embedder.embed_chunks", return_value=True):
            self.assertEqual(self._sync(), 0)
        self.assertNotIn("input/sub/doc.md", self._state()["files"])
        self.assertFalse(Path("parsed/sub/doc.md").exists())
        self.assertFalse(Path("chunks/sub/doc.json").exists())

    def test_depth_shallowing_keeps_tracked_file(self):
        self._write("input/sub/doc.md")
        with patch("src.embedder.embed_chunks", return_value=True):
            self.assertEqual(self._sync(), 0)
        # depth=0 に浅くしても、実在するファイルは削除扱いにしない
        with patch("src.embedder.embed_chunks", return_value=True):
            self.assertEqual(self._sync(input_depth=0), 0)
        self.assertIn("input/sub/doc.md", self._state()["files"])
        self.assertTrue(Path("chunks/sub/doc.json").exists())
        # depthを戻せば差分sync再開（未変更なので再埋め込みなし）
        with patch("src.embedder.embed_chunks", return_value=True) as embed:
            self.assertEqual(self._sync(input_depth=1), 0)
        self.assertEqual(embed.call_count, 0)

    def test_invalid_config_depth_returns_2(self):
        Path("config.json").write_text(
            json.dumps({"input_depth": -2}), encoding="utf-8")
        from src import config
        config._config_cache = None
        self.assertEqual(self._sync(), 2)


class CliDepthTests(TempProjectTestCase):
    def test_config_cmd_sets_input_depth(self):
        args = types.SimpleNamespace(
            max_size=None, backup_count=None, ocr=None, split_pages=None,
            chunk_level=None, llm_model=None, llm_temperature=None,
            llm_system_prompt=None, llm_user_prompt=None, search_limit=None,
            embed_workers=None, chunk_max_chars=None, embedding_provider=None,
            embedding_model=None, search_candidates=None,
            min_vector_score=None, parse_workers=None, input_depth=2,
        )
        self.assertEqual(main.config_cmd(args), 0)
        config = json.loads(Path("config.json").read_text(encoding="utf-8"))
        self.assertEqual(config["input_depth"], 2)

    def test_argparse_rejects_invalid_depth(self):
        with patch.object(sys, "argv",
                          ["main.py", "sync", "--input-depth", "-2"]):
            with self.assertRaises(SystemExit) as ctx:
                main.main()
        self.assertEqual(ctx.exception.code, 2)

    def test_evaluator_matches_relative_source_file(self):
        from src.evaluator import _is_relevant
        hit = {"chunk_id": "sub/doc.md-chunk-1", "source_file": "sub/doc.md",
               "heading": "Section"}
        self.assertTrue(_is_relevant(
            hit, {"source_file": "sub/doc.md", "heading": "Section"}))
        # Windows表記でも照合できる
        self.assertTrue(_is_relevant(
            hit, {"source_file": "sub\\doc.md", "heading": "Section"}))
        self.assertFalse(_is_relevant(
            hit, {"source_file": "other/doc.md", "heading": "Section"}))


if __name__ == "__main__":
    unittest.main()
