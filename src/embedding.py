"""埋め込みプロバイダの抽象化。

provider は config の ``embedding_provider`` で選ぶ:
- ``local`` (既定): ruri-v3-30m の ONNX 版を onnxruntime + tokenizers で実行。
  APIキー不要・文書を外部送信しない・オフライン可（初回のみモデル取得）。
- ``openai`` (任意): OpenAI Embeddings API。``requirements-openai.txt`` と
  ``OPENAI_API_KEY`` が必要。
- ``none``: 埋め込みなし。検索は BM25 のみになる。

文書とクエリでプレフィックスが異なるモデル (ruri) に対応するため、
インターフェースは ``embed_documents`` と ``embed_query`` を分ける。
プレフィックス付与はプロバイダ内部で行う。
"""
import hashlib
import os
import time
from typing import Optional, Protocol

from src.config import project_path
from src.logger import logger


class Embedder(Protocol):
    model_id: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


# ローカルモデルのレジストリ。取得元は第三者による ONNX 変換版のため、
# リビジョンを固定し、モデルファイルの SHA-256 (LFS oid) を検証してから使う。
LOCAL_MODELS = {
    "ruri-v3-30m": {
        "repo_id": "kens24481/ruri-v3-30m-onnx",
        "revision": "37cdd04ec40dc9e691b53011d4f53b5e17ecab99",
        "dim": 256,
        "model_file": "onnx/model.onnx",
        "model_sha256": "96150feeedd0bddeb6d23e601814288ff362a3b62e93d04caf17d0d0432481e5",
        "model_size": 147010759,
        "tokenizer_file": "tokenizer.json",
        "doc_prefix": "検索文書: ",
        "query_prefix": "検索クエリ: ",
        "pad_id": 3,
        "pad_token": "<pad>",
        "max_length": 8192,
    },
}

OPENAI_MODEL_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}
DEFAULT_OPENAI_MODEL = "text-embedding-3-small"


def _sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def model_dir_for(model_name: str) -> str:
    """モデルキャッシュ先。環境変数 RAG_POC_MODEL_DIR で上書き可。"""
    base = os.environ.get("RAG_POC_MODEL_DIR") or project_path("models")
    return os.path.join(base, model_name)


def ensure_model_files(model_name: str) -> tuple[str, str]:
    """モデルとトークナイザのパスを返す。未取得ならダウンロードして検証する。

    進捗は huggingface_hub が stderr に出す。stdout は機械可読出力専用に保つ。
    """
    spec = LOCAL_MODELS[model_name]
    dest_dir = model_dir_for(model_name)
    model_path = os.path.join(dest_dir, spec["model_file"])
    tokenizer_path = os.path.join(dest_dir, spec["tokenizer_file"])

    if os.path.exists(model_path) and os.path.exists(tokenizer_path):
        if _sha256_of(model_path) == spec["model_sha256"]:
            return model_path, tokenizer_path
        logger.warning(
            f"Cached model {model_path} failed SHA-256 verification. Re-downloading."
        )

    from huggingface_hub import hf_hub_download

    os.makedirs(dest_dir, exist_ok=True)
    logger.info(
        f"Downloading embedding model {spec['repo_id']}@{spec['revision'][:12]} "
        f"(about {spec['model_size'] / 1e6:.0f} MB) to {dest_dir} ..."
    )
    try:
        hf_hub_download(
            repo_id=spec["repo_id"],
            filename=spec["model_file"],
            revision=spec["revision"],
            local_dir=dest_dir,
        )
        hf_hub_download(
            repo_id=spec["repo_id"],
            filename=spec["tokenizer_file"],
            revision=spec["revision"],
            local_dir=dest_dir,
        )
    except Exception as e:
        raise RuntimeError(
            f"埋め込みモデル {model_name} の取得に失敗しました: {e}\n"
            "ネットワーク接続を確認するか、embedding_provider を 'none' にして "
            "BM25 のみで検索してください。"
        ) from e

    actual = _sha256_of(model_path)
    if actual != spec["model_sha256"]:
        raise RuntimeError(
            f"モデルファイルの SHA-256 が一致しません: {model_path}\n"
            f"expected={spec['model_sha256']}\nactual  ={actual}"
        )
    logger.info(f"Model downloaded and verified: {model_path}")
    return model_path, tokenizer_path


class LocalEmbedder:
    """ruri-v3-30m (ONNX) を onnxruntime + tokenizers で直接実行する。"""

    def __init__(self, config: dict, session=None, tokenizer=None):
        model_name = config.get("embedding_model", "ruri-v3-30m")
        if model_name not in LOCAL_MODELS:
            raise ValueError(
                f"Unknown local embedding model: {model_name!r}. "
                f"Supported: {sorted(LOCAL_MODELS)}"
            )
        self.model_name = model_name
        self.spec = LOCAL_MODELS[model_name]
        self.dim = self.spec["dim"]
        self.model_id = f"local:{model_name}@{self.spec['revision'][:12]}"
        self.batch_size = max(1, int(config.get("embedding_batch_size", 32)))
        self.threads = int(config.get("embedding_threads", 0))
        self._session = session
        self._tokenizer = tokenizer
        self.load_seconds: Optional[float] = None

    def _load(self):
        if self._session is not None and self._tokenizer is not None:
            return
        start = time.perf_counter()
        model_path, tokenizer_path = ensure_model_files(self.model_name)

        import onnxruntime as ort
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(tokenizer_path)
        tokenizer.enable_padding(
            pad_id=self.spec["pad_id"], pad_token=self.spec["pad_token"]
        )
        tokenizer.enable_truncation(max_length=self.spec["max_length"])

        sess_options = ort.SessionOptions()
        if self.threads > 0:
            sess_options.intra_op_num_threads = self.threads
        session = ort.InferenceSession(
            model_path, sess_options=sess_options, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = tokenizer
        self._session = session
        self.load_seconds = time.perf_counter() - start
        logger.info(
            f"Loaded local embedding model {self.model_id} "
            f"in {self.load_seconds:.2f}s"
        )

    def _embed_prefixed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._load()
        import numpy as np

        # 長さ順に並べてバッチ化し、パディングの無駄を減らす。結果は元の順に戻す。
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        results: list[Optional[list[float]]] = [None] * len(texts)

        for start in range(0, len(order), self.batch_size):
            batch_idx = order[start:start + self.batch_size]
            batch_texts = [texts[i] for i in batch_idx]
            encodings = self._tokenizer.encode_batch(batch_texts)
            input_ids = np.array([e.ids for e in encodings], dtype=np.int64)
            attention_mask = np.array(
                [e.attention_mask for e in encodings], dtype=np.int64
            )
            hidden = self._session.run(
                None, {"input_ids": input_ids, "attention_mask": attention_mask}
            )[0]
            mask = attention_mask[..., None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.maximum(norms, 1e-12)
            for idx, vec in zip(batch_idx, pooled):
                results[idx] = vec.astype(float).tolist()

        return results  # type: ignore[return-value]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        prefix = self.spec["doc_prefix"]
        return self._embed_prefixed([prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed_prefixed([self.spec["query_prefix"] + text])[0]


class OpenAIEmbedder:
    """OpenAI Embeddings API (任意依存)。バッチ送信する。"""

    def __init__(self, config: dict, client=None):
        model = config.get("embedding_model", DEFAULT_OPENAI_MODEL)
        # embedding_model の既定はローカルモデル名なので、OpenAI 用でなければ既定に戻す
        if model not in OPENAI_MODEL_DIMS:
            model = DEFAULT_OPENAI_MODEL
        self.model_name = model
        self.dim = OPENAI_MODEL_DIMS[model]
        self.model_id = f"openai:{model}"
        self.batch_size = max(1, int(config.get("embedding_batch_size", 32)))
        self._client = client

    def _get_client(self):
        if self._client is not None:
            return self._client
        try:
            from dotenv import load_dotenv

            load_dotenv(project_path(".env"))
        except ImportError:
            pass
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY が設定されていません。"
                "embedding_provider='openai' には API キーが必要です"
                "（既定の 'local' ならキー不要です）。"
            )
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai パッケージが未導入です。"
                "pip install -r requirements-openai.txt を実行してください。"
            ) from e
        self._client = OpenAI()
        return self._client

    def _embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        results: list[Optional[list[float]]] = [None] * len(texts)
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start:start + self.batch_size]
            response = client.embeddings.create(input=batch, model=self.model_name)
            for item in response.data:
                results[start + item.index] = list(item.embedding)
        return results  # type: ignore[return-value]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text])[0]


_embedder_cache: dict = {}


def get_embedder(config: dict) -> Optional[Embedder]:
    """config から Embedder を作る。provider='none' なら None。

    ローカルモデルは遅延ロードなので、この時点ではダウンロードもロードもしない。
    同じ設定ではインスタンスを再利用し、ファイルごとのモデル再ロードを避ける。
    """
    provider = str(config.get("embedding_provider", "local")).lower()
    if provider == "none":
        return None
    if provider not in ("local", "openai"):
        raise ValueError(
            f"Unknown embedding_provider: {provider!r}. Use 'local', 'openai' or 'none'."
        )
    cache_key = (
        provider,
        config.get("embedding_model"),
        config.get("embedding_batch_size"),
        config.get("embedding_threads"),
        os.environ.get("RAG_POC_MODEL_DIR"),
        project_path("models"),
    )
    if cache_key not in _embedder_cache:
        _embedder_cache[cache_key] = (
            LocalEmbedder(config) if provider == "local" else OpenAIEmbedder(config)
        )
    return _embedder_cache[cache_key]
