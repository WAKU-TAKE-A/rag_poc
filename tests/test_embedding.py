"""ローカル埋め込み既定化のテスト。

実モデルのダウンロードを伴うゴールデンテストは環境変数
RAG_POC_TEST_MODEL=1 のときだけ実行する。
"""
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import embedder as embedder_module
from src import searcher
from src.embedding import LocalEmbedder, OpenAIEmbedder, get_embedder


class FakeEncoding:
    def __init__(self, ids, attention_mask):
        self.ids = ids
        self.attention_mask = attention_mask


class FakeTokenizer:
    """文字コードをそのまま id にするフェイク。渡された文字列を記録する。"""

    def __init__(self):
        self.seen_texts = []

    def encode_batch(self, texts):
        self.seen_texts.extend(texts)
        seqs = [[ord(c) % 1000 + 10 for c in t] or [10] for t in texts]
        max_len = max(len(s) for s in seqs)
        encodings = []
        for seq in seqs:
            pad = max_len - len(seq)
            encodings.append(
                FakeEncoding(seq + [3] * pad, [1] * len(seq) + [0] * pad)
            )
        return encodings


class FakeSession:
    """hidden[b, t] = [input_ids[b, t], 1.0] を返すフェイクセッション。"""

    def run(self, _outputs, feeds):
        ids = feeds["input_ids"].astype(np.float32)
        ones = np.ones_like(ids)
        hidden = np.stack([ids, ones], axis=-1)
        return [hidden]


def make_local_embedder(batch_size=32):
    tokenizer = FakeTokenizer()
    embedder = LocalEmbedder(
        {"embedding_model": "ruri-v3-30m", "embedding_batch_size": batch_size},
        session=FakeSession(),
        tokenizer=tokenizer,
    )
    return embedder, tokenizer


class LocalEmbedderTests(unittest.TestCase):
    def test_prefixes_for_documents_and_query(self):
        embedder, tokenizer = make_local_embedder()
        embedder.embed_documents(["本文です"])
        embedder.embed_query("質問です")
        self.assertEqual(
            tokenizer.seen_texts, ["検索文書: 本文です", "検索クエリ: 質問です"]
        )

    def test_mean_pooling_and_l2_normalization(self):
        embedder, _ = make_local_embedder()
        # "検索文書: ab" の id 列から期待値を計算する
        text = "検索文書: ab"
        ids = [ord(c) % 1000 + 10 for c in text]
        expected = np.array([sum(ids) / len(ids), 1.0])
        expected = expected / np.linalg.norm(expected)
        (vec,) = embedder.embed_documents(["ab"])
        self.assertAlmostEqual(vec[0], float(expected[0]), places=6)
        self.assertAlmostEqual(vec[1], float(expected[1]), places=6)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in vec)), 1.0, places=6)

    def test_batch_order_is_restored(self):
        embedder, _ = make_local_embedder(batch_size=2)
        texts = ["a" * 50, "b", "c" * 10]
        vecs = embedder.embed_documents(texts)
        single = [embedder.embed_documents([t])[0] for t in texts]
        for got, want in zip(vecs, single):
            self.assertAlmostEqual(got[0], want[0], places=6)
            self.assertAlmostEqual(got[1], want[1], places=6)

    def test_model_id_and_dim(self):
        embedder, _ = make_local_embedder()
        self.assertTrue(embedder.model_id.startswith("local:ruri-v3-30m@"))
        self.assertEqual(embedder.dim, 256)

    def test_unknown_local_model_rejected(self):
        with self.assertRaises(ValueError):
            LocalEmbedder({"embedding_model": "no-such-model"})


class FactoryTests(unittest.TestCase):
    def test_none_returns_none(self):
        self.assertIsNone(get_embedder({"embedding_provider": "none"}))

    def test_default_is_local(self):
        embedder = get_embedder({})
        self.assertIsInstance(embedder, LocalEmbedder)

    def test_openai_defaults_to_text_embedding_3_small(self):
        embedder = get_embedder(
            {"embedding_provider": "openai", "embedding_model": "ruri-v3-30m"}
        )
        self.assertIsInstance(embedder, OpenAIEmbedder)
        self.assertEqual(embedder.model_id, "openai:text-embedding-3-small")
        self.assertEqual(embedder.dim, 1536)

    def test_same_config_reuses_instance(self):
        config = {"embedding_provider": "local", "embedding_model": "ruri-v3-30m"}
        self.assertIs(get_embedder(config), get_embedder(dict(config)))

    def test_unknown_provider_rejected(self):
        with self.assertRaises(ValueError):
            get_embedder({"embedding_provider": "azure"})


class FakeEmbedder:
    def __init__(self, model_id="local:fake@1", dim=4):
        self.model_id = model_id
        self.dim = dim
        self.calls = []

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[0.5] * self.dim for _ in texts]

    def embed_query(self, text):
        return [0.5] * self.dim


class EmbedChunksTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.chunk_path = Path(self.temp_dir.name) / "doc.json"

    def tearDown(self):
        self.temp_dir.cleanup()

    def _write_chunks(self, chunks):
        self.chunk_path.write_text(
            json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
        )

    def _read_chunks(self):
        return json.loads(self.chunk_path.read_text(encoding="utf-8"))

    def test_reembeds_when_model_mismatches(self):
        self._write_chunks(
            [
                {"chunk_id": "c1", "text": "old", "embedding": [9.9] * 4,
                 "embedding_model": "openai:text-embedding-3-small"},
                {"chunk_id": "c2", "text": "new", "embedding": [0.5] * 4,
                 "embedding_model": "local:fake@1"},
                {"chunk_id": "c3", "text": "none"},
            ]
        )
        fake = FakeEmbedder()
        self.assertTrue(
            embedder_module.embed_chunks(str(self.chunk_path), embedder=fake)
        )
        # 不一致の c1 と未埋め込みの c3 だけが再埋め込みされる
        self.assertEqual(fake.calls, [["old", "none"]])
        chunks = self._read_chunks()
        self.assertEqual(chunks[0]["embedding"], [0.5] * 4)
        self.assertEqual(chunks[0]["embedding_model"], "local:fake@1")
        self.assertEqual(chunks[2]["embedding_model"], "local:fake@1")

    def test_skips_when_model_matches(self):
        self._write_chunks(
            [{"chunk_id": "c1", "text": "x", "embedding": [0.5] * 4,
              "embedding_model": "local:fake@1"}]
        )
        fake = FakeEmbedder()
        self.assertTrue(
            embedder_module.embed_chunks(str(self.chunk_path), embedder=fake)
        )
        self.assertEqual(fake.calls, [])

    def test_provider_none_returns_true_without_embedding(self):
        self._write_chunks([{"chunk_id": "c1", "text": "x"}])
        with patch.object(embedder_module, "get_embedder", return_value=None):
            self.assertTrue(embedder_module.embed_chunks(str(self.chunk_path)))
        self.assertNotIn("embedding", self._read_chunks()[0])


class FakeQdrantClient:
    def __init__(self):
        self.collection_exists = False
        self.points = []
        self.vectors_config = None

    def delete_collection(self, collection_name):
        self.collection_exists = False
        self.points = []

    def create_collection(self, collection_name, vectors_config):
        self.collection_exists = True
        self.vectors_config = vectors_config

    def upsert(self, collection_name, points):
        self.points = list(points)

    def get_collection(self, collection_name):
        if not self.collection_exists:
            raise RuntimeError("missing collection")
        return {"name": collection_name}

    def close(self):
        pass


class IndexDimPropagationTests(unittest.TestCase):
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
            json.dumps({"embedding_provider": "local",
                        "embedding_model": "ruri-v3-30m"}),
            encoding="utf-8",
        )

    def tearDown(self):
        from src import config

        config.PROJECT_ROOT = self._orig_root
        config._config_cache = None
        os.chdir(self.original_cwd)
        self.temp_dir.cleanup()
        os.environ.pop("RAG_POC_PROJECT_ROOT", None)

    def test_dim_propagates_to_qdrant_and_meta(self):
        fake = FakeEmbedder(model_id="local:fake@1", dim=8)
        chunks = [
            {"chunk_id": "c1", "source_file": "a.md", "heading": "h",
             "heading_level": 1, "section_path": ["h"], "text": "alpha",
             "embedding": [0.1] * 8, "embedding_model": "local:fake@1"},
            {"chunk_id": "c2", "source_file": "a.md", "heading": "h",
             "heading_level": 1, "section_path": ["h"], "text": "beta",
             "embedding": [0.1] * 8, "embedding_model": "openai:old"},
        ]
        Path("chunks/a.json").write_text(
            json.dumps(chunks, ensure_ascii=False), encoding="utf-8"
        )
        fake_qdrant = FakeQdrantClient()
        with patch("src.searcher.get_qdrant_client", return_value=fake_qdrant):
            searcher.index_all_chunks(embedder=fake)
        self.assertEqual(fake_qdrant.vectors_config.size, 8)
        # モデル不一致の c2 はベクトル索引に入らない
        self.assertEqual(len(fake_qdrant.points), 1)
        meta = json.loads(Path("index_meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["dim"], 8)
        self.assertEqual(meta["embedding_model"], "local:fake@1")
        self.assertEqual(meta["vector_count"], 1)


@unittest.skipUnless(
    os.environ.get("RAG_POC_TEST_MODEL") == "1",
    "実モデルを使うゴールデンテストは RAG_POC_TEST_MODEL=1 で有効化",
)
class RealModelGoldenTests(unittest.TestCase):
    def test_semantic_similarity(self):
        embedder = get_embedder({"embedding_provider": "local"})
        query = embedder.embed_query("雨が降ったときに使う道具")
        docs = embedder.embed_documents(
            ["傘は雨天時に体が濡れるのを防ぐための道具である。",
             "冷蔵庫は食品を低温で保存する家電である。"]
        )
        sims = [sum(q * d for q, d in zip(query, doc)) for doc in docs]
        self.assertGreater(sims[0], sims[1])


if __name__ == "__main__":
    unittest.main()
