# RAG PoC CLI (v0.10.0 未リリース)

本プロジェクトは、RAG (Retrieval Augmented Generation) の内部処理を可視化・説明可能にすることを目的とした、CLI（コマンドライン）ベースのPoC（概念実証）環境です。

ブラックボックスになりがちなRAGの「パース」「チャンク化」「検索」「回答生成」の各工程を分離し、それぞれの中間成果物やデバッグ情報をファイルとして保存することで、処理の透明性を確保しています。

## 主な機能と特徴

- **差分更新 (`sync`)**: ファイルのハッシュ値を管理し、変更のあったファイルだけを自動でパース・チャンク化・埋め込み・インデックス更新します。
- **ハイブリッド検索**: キーワード検索（BM25）とベクトル検索を組み合わせ、RRF (Reciprocal Rank Fusion) スコアを用いて統合された順位付けを行います。
- **日本語対応**: キーワード検索エンジンに形態素解析器（Janome）を組み込んでおり、日本語の文章でも適切に検索できます。
- **柔軟な入力**: 各コマンドは、単一のファイルだけでなく、**フォルダを指定しての一括処理（バッチ処理）**にも対応しています。
- **可視化**: 検索結果のヒット理由や、各エンジンのスコア（またはヒット有無）をデバッグJSONとして出力します。
- **省メモリ設計**: デフォルトでは重いOCR処理をオフにしており、巨大なPDFは自動（または手動）で分割して処理することが可能です。
- **ローカル埋め込みが既定**: 日本語埋め込みモデル ruri-v3-30m（ONNX版）をローカル実行します。APIキー不要・課金なし・文書を外部送信しません。初回のみモデル（約147MB）をダウンロードします。
- **回答生成 (RAG、任意)**: 検索結果を元に、LLM（OpenAI）が回答を生成します。こちらはAPIキーが必要です。AIエージェントから使う場合は `--dry-run` でプロンプトだけを受け取り、回答生成はエージェント側に任せる使い方を想定しています。
- **パス・設定のポータビリティ (CWD非依存)**: 実行ディレクトリ（カレントディレクトリ）に関わらず、スクリプトの配置場所からプロジェクトルートを自動検出し、設定や同期状態を動的に解決します。同期状態ファイルのパス情報も相対パスで管理されるため、ディレクトリの移動時にも高い移植性を持ちます。
- **AIエージェント統合用ドライラン**: `ask` コマンドに `--dry-run` フラグを指定することで、外部のLLMやAIエージェント（`claude code` や `codex` など）にそのまま流し込める形式の「プロンプトのみ」を標準出力（stdout）に出力できます。
- **AIエージェント向け検索契約**: `search --json` で出典・順位・スコア付きの構造化JSONを stdout に出力します（ログは stderr）。終了コードは正常0・失敗1（ヒット0件は正常）。エージェント向けの詳細は [AGENTS.md](AGENTS.md) を参照してください。
- **「該当なし」判定**: BM25ヒットは残し、ベクトルのみでヒットしてコサイン類似度が `min_vector_score`（既定0.84、コーパス依存のため `eval` で再測定）未満のチャンクを除外します。無関係な質問ではヒット0件になります。
- **索引の差分更新**: 索引マニフェストと比較し、追加・変更・削除されたチャンクだけを Whoosh / Qdrant に反映します。変更がなければ索引更新は走りません。
- **検索品質の測定 (`eval`)**: 質問JSONLで Recall@k / MRR / 該当なし判定の正誤を測れます。サンプル一式は `examples/` にあります。
- **軽量検索・一括検索・本文取得**: `search --summary` は本文の代わりにスニペット（先頭120字）だけを返し、`search --batch FILE` は複数クエリをモデル1回ロードで処理してJSON配列を返します。必要な本文は `get <chunk_id>...` で取得します。エージェントはまず `--summary --batch` で候補を眺め、必要なチャンクだけ `get` するのが推奨手順です。
- **並列パース**: `sync` のパース段階はファイル単位で並列化されます（`parse_workers`、既定0=自動 `min(3, cpu//2)`。10コアなら3）。ワーカー1つで約2GBのメモリを使うため、16GB機では3並列までを自動既定とし、メモリが厳しい環境では `config --parse-workers 1` にしてください。Docling の Converter はプロセス内で再利用されます。
- **サブフォルダ対応 (`input_depth`)**: `input/` のサブフォルダも取り込めます。既定は1階層下まで（`input_depth=1`）で、`sync --input-depth N` / `config --input-depth N` で変更できます（0=直下のみ、2以上で深く、-1=無制限）。`parsed/`・`chunks/` には相対パスをミラー配置し、`source_file` / `chunk_id` にも相対パス（`sub/doc.md` / `sub/doc.md-chunk-1`）が入るため、別フォルダの同名ファイルが衝突しません。直下ファイルのIDは従来どおりです。隠しファイル・隠しフォルダとシンボリックリンクは対象外です。depthを浅くして範囲外になった既存ファイルは、削除扱いにせず生成物・索引を保持して警告します（depthを戻せば差分syncが再開します）。
- **見出しのみチャンクの抑制**: 本文がなく見出し行だけのチャンクは単独で残さず、見出しテキストを次チャンク冒頭（末尾なら前チャンク末尾）へ結合します。本文のある短いチャンクは落としません。

## システム構成

- **文書解析 (Parse)**: [Docling](https://github.com/DS4SD/docling) (PDF, PPTX などを Markdown に変換)
- **チャンク化 (Chunk)**: Markdown の見出し（Heading）ベースの独自ロジック
- **キーワード検索 (BM25)**: [whoosh3](https://pypi.org/project/whoosh3/)（Whoosh の保守継続フォーク、import名は `whoosh`）+ [Janome](https://mocobeta.github.io/janome/)。代替候補の検討メモは [docs/whoosh_alternatives.md](docs/whoosh_alternatives.md)
- **ベクトル検索 (Vector)**: [Qdrant](https://qdrant.tech/) (ローカルファイルモード) + ローカル埋め込み [ruri-v3-30m](https://huggingface.co/cl-nagoya/ruri-v3-30m)（256次元、ONNX版を onnxruntime で実行）
- **埋め込みプロバイダ**: `embedding_provider` で `local`（既定）/ `openai`（任意、要APIキー）/ `none`（BM25のみ）を切り替えられます
- **回答生成 (Generation、任意)**: OpenAI `gpt-4o-mini`

## ハイブリッド検索とRRF (Reciprocal Rank Fusion)

本システムは、検索精度を高めるため、キーワード検索（BM25）とベクトル検索（ローカル埋め込み + Qdrant）によるハイブリッド検索を採用しています。

両エンジンの検索結果をマージ・順位付けするために **RRF (Reciprocal Rank Fusion)** スコアを使用しています。RRFは、各エンジンにおける順位をもとに、以下の式で総合スコアを計算します。

$$\text{RRF Score} = \sum_{m \in M} \frac{1}{60 + r_m(d)}$$

ここで、$M$ はマッチした検索エンジン（WhooshおよびQdrant）の集合、$r_m(d)$ はエンジン $m$ におけるチャンク $d$ の順位（1から始まるインデックス）です。

### 同点（タイ）時の決定論的ルール
RRFスコアが同一のチャンクが発生した場合、検索結果の再現性を保証するために、以下の優先順位で並び替えます（タイブレーカー）：
1. RRFスコア（降順）
2. どちらか一方の検索エンジンで獲得した最も高い順位（昇順、つまり順位が良い方）
3. チャンクIDのアルファベット順（昇順）

### デバッグ情報の保存
検索が実行されると、詳細なスコアリング過程（各エンジンの順位、計算されたRRFスコア、タイブレーク処理の詳細）が `retrieval_debug/` ディレクトリにJSONファイルとして出力されます。これにより、なぜそのチャンクが上位に選ばれたのかを容易に追跡できます。

## 処理の流れ（フロー図）

```mermaid
graph TD
    subgraph sync_sub ["データ同期 (sync)"]
        A["input/ フォルダ"] -->|検知| B["パース: Docling"]
        B -->|Markdown| C["チャンク化: Heading基準"]
        C -->|JSON| D["埋め込み (ベクトル化): ruri-v3-30m (ローカル)"]
        D -->|ベクトル| E[(Qdrant)]
        C -->|テキスト| F[(Whoosh)]
    end

    subgraph ask_sub ["質問・回答生成 (ask)"]
        G["ユーザーの質問"] -->|クエリ| H["検索処理"]
        H -->|キーワード検索| F
        H -->|ベクトル化: ローカル| E
        F -->|ヒット| I["マージ・並び替え"]
        E -->|ヒット| I
        I -->|上位コンテキスト| J["回答生成: OpenAI (gpt-4o-mini)"]
        J --> K["回答"]
    end
```

## ディレクトリ構成

```text
project/
├ input/               # 元データ（PDF, PPTX, MD など）を配置
├ parsed/              # パースされ、Markdown化されたテキスト
├ chunks/              # チャンク化され、メタデータが付与されたJSON
├ retrieval_debug/     # 検索時のデバッグ情報（ヒットしたIDなど）
├ logs/                # 実行ログ（app.log）
├ src/                 # 各処理のソースコード
├ plan/                # 仕様書や計画書
├ qdrant_data/         # Qdrantのローカルデータベース
├ models/              # ローカル埋め込みモデルのキャッシュ（初回に自動取得）
├ index_meta.json      # 索引の埋め込みモデル・次元の記録
├ config.json          # システム設定ファイル
└ main.py              # CLIエントリポイント
```

## セットアップ手順

### 1. Python環境の準備
Python 3.10以降が必要です。

```bash
# 仮想環境の作成
python -m venv .venv

# 仮想環境の有効化（Windowsの場合）
.\.venv\Scripts\activate

# ライブラリのインストール
python -m pip install -r requirements.txt
```

### 2. 埋め込みモデルについて（既定はキー不要）
既定の `embedding_provider: "local"` では API キーは不要です。初回の埋め込み・検索時に、日本語埋め込みモデル ruri-v3-30m の ONNX 版（約147MB）を Hugging Face から `models/` にダウンロードし、SHA-256 を検証してから使います。以後はオフラインで動作します。キャッシュ先は環境変数 `RAG_POC_MODEL_DIR` で変更できます。

モデルは文書側に `検索文書: `、クエリ側に `検索クエリ: ` というプレフィックスを付けて埋め込む仕様です（プログラム内部で自動付与します）。

OpenAI の埋め込みや回答生成を使う場合のみ、任意依存を入れてキーを設定してください。

```bash
python -m pip install -r requirements-openai.txt
```

```text
# プロジェクトルートの .env
OPENAI_API_KEY=your_openai_api_key_here
```

---

## 使い方（基本ワークフロー）

### 🌟 推奨：一括同期コマンド (`sync`)
`input/` フォルダ（サブフォルダは既定で1階層下まで、`input_depth` で変更可）にドキュメントを配置し、以下のコマンドを実行するだけで、全自動で追加・変更されたファイルのみを処理し、検索可能な状態にします。
※巨大なPDFが含まれる場合、ページ数に応じて自動的に分割（`split`）処理が走ります（`pdf_split_pages=0` で無効化）。パースは `parse_workers`（既定0=自動、最大3）で並列化されます。

```bash
.\.venv\Scripts\python.exe main.py sync
```

強制的に全数再処理（インデックス再構築）したい場合は、`--rebuild` フラグを使用します。
```bash
.\.venv\Scripts\python.exe main.py sync --rebuild
```

> [!WARNING]
> チャンク最大文字数（`chunk_max_chars`）やチャンク見出しレベル（`chunk_level`）などの、チャンク化・パース処理に関わる重要な設定を変更した場合、`sync` コマンドの実行時に設定が変更された旨の警告メッセージが表示されます。この場合は、変更した設定値を既存のチャンクに反映させるため、必ず `--rebuild` フラグを指定して同期処理を再実行してください。

### 検索 (`search`)
検索結果を順位・出典付きで表示します。各エンジンからは候補数（`search_candidates`、既定35件）を取得してRRF融合し、上位 `search_limit` 件（既定7件）を返します。

```bash
.\.venv\Scripts\python.exe main.py search "Http通信の仕様"
.\.venv\Scripts\python.exe main.py search "Http通信の仕様" --json --limit 5
.\.venv\Scripts\python.exe main.py search "Http通信の仕様" --bm25-only
# 軽量版（スニペットのみ）→ 必要な本文だけ get
.\.venv\Scripts\python.exe main.py search "Http通信の仕様" --json --summary
.\.venv\Scripts\python.exe main.py get doc.md-chunk-3 --json
# 複数クエリ一括（1行1クエリのテキスト、または {"query": "..."} のJSONL）
.\.venv\Scripts\python.exe main.py search --batch queries.txt --summary
```

`--json` は出典（ファイル名・見出しパス）・各エンジン順位・RRFスコアを含むJSONを標準出力に出します。`--limit` / `--candidates` / `--bm25-only` は呼び出しごとの指定で、設定ファイルは書き換わりません。

### 質問と回答生成 (`ask`)
質問を入力すると、検索と回答生成を自動で行います。

```bash
.\.venv\Scripts\python.exe main.py ask "Http通信の仕様について教えて"
```

> [!TIP]
> **AIエージェント向けドライラン機能 (`--dry-run`)**
> `ask` コマンドに `--dry-run` フラグを付与して実行すると、OpenAI APIを通じた実際の回答生成を行わず、検索結果（コンテキスト）が差し込まれた**プロンプト文字列のみ**を標準出力（stdout）に出力します。これにより、外部のAIツール（`claude code` や `codex` など）の入力ソースとして直接利用することが可能になります。
> ```bash
> .\.venv\Scripts\python.exe main.py ask "Http通信の仕様について教えて" --dry-run
> ```


---

## 使い方（ステップ別マニュアル実行）
トラブルシューティングや、特定のステップだけをやり直したい場合は、以下のコマンドを個別に実行できます。

### Step 1: PDFの分割 (`split`)
巨大なPDFでメモリ不足になる場合、あらかじめ分割します（`sync` 実行時に自動で行われるようになりましたが、手動での実行も可能です）。
```bash
.\.venv\Scripts\python.exe main.py split input/sample.pdf --pages 20
```
* 分割が完了すると、元のファイルは自動的に `sample.pdf.org` にリネームされ、`sync` の対象から外れます。

### Step 2: パース (`parse`)
```bash
.\.venv\Scripts\python.exe main.py parse input/
```

### Step 3: チャンク化 (`chunk`)
```bash
.\.venv\Scripts\python.exe main.py chunk parsed/
```

### Step 4: 埋め込み (`embed`)
```bash
.\.venv\Scripts\python.exe main.py embed chunks/
```

## 検索品質の測定 (`eval`)

質問と正解チャンクの対応を JSONL で用意すると、検索品質を数値で測れます。
チャンク設定や閾値（`min_vector_score`）を変えたときの判断材料にしてください。

```bash
.\.venv\Scripts\python.exe main.py eval --file examples/questions.jsonl
.\.venv\Scripts\python.exe main.py eval --file examples/questions.jsonl --json
```

入力形式は1行1質問で、正解は `source_file` + `heading` 指定を推奨します
（`chunk_id` 指定も可能ですが、チャンク挿入でずれるため非推奨）。
`relevant` が空の行は「該当なしが正解」の質問として扱われます。

```json
{"query": "降水時に身を守る携帯品の選び方", "relevant": [{"source_file": "kurashi.md", "heading": "傘の選び方"}]}
{"query": "量子コンピュータの誤り訂正の仕組み", "relevant": []}
```

自分の文書で評価セットを作る場合は、代表的な見出しを10〜20件選び、本文の言葉を
そのまま使わない言い換え質問を書いて、文書にない話題の質問を数件混ぜてください。
`examples/` のサンプル文書で試す場合は、`examples/*.md` を `parsed/` にコピーして
`chunk parsed/` → `embed chunks/` の順に実行してから `eval` を回します。

### 「該当なし」判定の閾値について

ruri-v3-30m は無関係な質問でもコサイン類似度 0.76 前後が出ます。`examples/` の
文書群での実測では、関連クエリの正解チャンクが 0.870〜0.932、無関係クエリの
最上位チャンクが 0.761〜0.790 でした。その後の実コーパス（2,276チャンク、
関連25問・無関係10問）での再測定では、関連正解が 0.827〜0.927、無関係最上位が
0.782〜0.816（＋見出しのみチャンク起因の外れ値）だったため、既定値を 0.84 に
引き上げました。閾値はコーパス依存で分布が変わるため、`eval` で再測定して
`config --min-vector-score` や検索時の `--min-score` で調整してください。

## 設定の変更 (`config`)
プロンプトや温度、検索件数などを変更できます。

```bash
# 現在の設定を確認
.\.venv\Scripts\python.exe main.py config

# 検索取得件数を10件に変更
.\.venv\Scripts\python.exe main.py config --search-limit 10

# RRF融合前の候補取得件数を50件に変更
.\.venv\Scripts\python.exe main.py config --search-candidates 50

# 該当なし判定の閾値を変更（ベクトルのみヒットの類似度下限）
.\.venv\Scripts\python.exe main.py config --min-vector-score 0.84

# AIの温度（ランダム性）を0.7に上げる
.\.venv\Scripts\python.exe main.py config --llm-temperature 0.7

# 1チャンクの最大文字数を1500文字に設定（0で無効）
.\.venv\Scripts\python.exe main.py config --chunk-max-chars 1500

# 並列パースのワーカー数（0=自動 min(3, cpu//2)。ワーカーあたり約2GB、16GB機では3並列まで）
.\.venv\Scripts\python.exe main.py config --parse-workers 3

# PDF自動分割の無効化（分割なし一括パース。600ページ級はメモリ監視しながら試行）
.\.venv\Scripts\python.exe main.py config --split-pages 0

# 埋め込みプロバイダを切り替え（local=既定 / openai / none=BM25のみ）
.\.venv\Scripts\python.exe main.py config --embedding-provider none
```
埋め込みプロバイダやモデルを変更した場合は、次回 `sync` 時に警告が出ます。チャンクに記録された `embedding_model` と現行設定が一致しない埋め込みは自動で再埋め込みされ、ベクトル索引からも除外されるため、黙って混在することはありません。確実に揃えたい場合は `sync --rebuild` を実行してください。
## トラブルシューティング

### 検索時に `WARNING: Chunk ID ... not found in loaded chunks` が出る場合
この警告は、検索インデックス（WhooshやQdrant）には過去のデータ情報が残っているけれど、実際の `chunks/` フォルダにはそのファイルが存在しない場合に発生します（ファイルの削除や移動を行った際によく発生します）。

回答自体は他の正常なファイルから生成されるため問題ありませんが、警告を消してインデックスを完全にクリーンにしたい場合は、以下の手順を実行してください。

1. `whoosh_index/` フォルダを削除する。
2. `qdrant_data/` フォルダを削除する。
3. `chunks/` フォルダの中身を削除する。
4. 再度、以下のコマンドで一から同期をやり直す。
   ```bash
   .\.venv\Scripts\python.exe main.py sync
   ```

---

## セキュリティとデータの扱い

既定構成（ローカル埋め込み）では、文書本文・クエリとも外部へ送信されません。外部通信は初回のモデルダウンロード（Hugging Face）のみです。ダウンロードしたモデルファイルは、コードに固定したリビジョンと SHA-256 で検証してから使用します。なお ONNX 版モデルは第三者による変換版です。

`embedding_provider` を `openai` にした場合や、`ask` の回答生成を使った場合は、文書・クエリが OpenAI API へ送信されます。OpenAI API は送信データをモデルの学習に使用しないとされていますが、機密文書では既定のローカル構成、または `none`（BM25のみ）を使ってください。

Azure OpenAI 等の別エンドポイントへの移行は現時点では未対応です（対応にはプロバイダ実装の追加が必要です）。
