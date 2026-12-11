# AGENTS.md — AIエージェント向け利用ガイド

rag_poc は文書群への**検索バックエンド**です。回答生成は呼び出し側（あなた）の仕事で、
このツールは「出典付きチャンクを順位付きで返す」ところまでを担当します。

## セットアップ

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Windows
# .venv/bin/python -m pip install -r requirements.txt     # Linux/macOS
```

APIキーは不要です（埋め込みはローカルモデル ruri-v3-30m を実行）。
初回のみモデル約147MBを `models/` へダウンロードします（リビジョン固定・SHA-256検証付き。
キャッシュ先は環境変数 `RAG_POC_MODEL_DIR` で変更可）。

## 基本フロー

```bash
python main.py sync                          # input/ の文書を取り込み・索引化（差分更新）
python main.py search "質問" --json          # 出典付きチャンクをJSONで取得
python main.py ask "質問" --dry-run          # 出典付きコンテキスト入りプロンプトを取得
```

文書は `input/` に置きます（PDF / PPTX / MD / AsciiDoc）。中間成果物は
`parsed/`（Markdown）、`chunks/`（チャンクJSON）、`retrieval_debug/`（検索デバッグJSON）に残ります。

## search --json 契約

stdout には純粋なJSONのみが出ます（ログは stderr）。形式:

```json
{
  "query": "質問",
  "limit": 7,
  "candidates": 35,
  "hits": [
    {
      "rank": 1,
      "chunk_id": "doc.md-chunk-3",
      "source_file": "doc.md",
      "heading": "見出し",
      "section_path": ["章", "節"],
      "text": "チャンク本文",
      "rrf_score": 0.0325,
      "bm25_rank": 2,
      "bm25_score": 4.21,
      "vector_rank": 1,
      "vector_score": 0.882
    }
  ]
}
```

- `bm25_rank` / `vector_rank` と `bm25_score` / `vector_score` は、そのエンジンで
  ヒットしなければ `null`。`vector_score` はコサイン類似度です。
- ページ番号はメタデータにないため含まれません。出典は `source_file` と `section_path` で示してください。
- ヒット0件は正常終了で `"hits": []` です。「該当なし」判定として、BM25ヒットは
  キーワード一致を根拠に残し、ベクトルのみでヒットして類似度が `min_vector_score`
  （既定0.82）未満のチャンクは除外されます。無関係な質問では hits が空になるのが正常です。
  ただし閾値は文書群で分布が変わるため、境界付近のヒットは内容を吟味してください。

呼び出しごとのオプション（設定ファイルは書き換わりません）:

- `--limit N` 返す件数（既定: config の `search_limit`=7）
- `--candidates N` RRF融合前に各エンジンから取る候補数（既定: `search_candidates`=35、未設定なら max(30, limit×5)）
- `--bm25-only` ベクトル検索をスキップ（モデルロードなしで速い。言い換え検索は効かなくなります）
- `--min-score X` 該当なし判定の閾値をこの呼び出しだけ上書き（-1.0〜1.0）

`ask` にも同じ3オプションがあります。`ask --dry-run` のプロンプトには各コンテキストの先頭に
`[出典: ファイル名 / 章 > 節]` が付きます。`ask` の回答生成（`--dry-run` なし）は OpenAI API が必要で、
通常は使いません。

## 検索品質の測定 (eval)

質問と正解チャンクの対応を JSONL で用意すると、Recall@k / MRR / 該当なし判定の正誤を測れます。
チャンク設定や閾値を変えたら、感覚ではなくこの数値で判断してください。

```bash
python main.py eval --file examples/questions.jsonl          # 人間向け要約
python main.py eval --file examples/questions.jsonl --json   # 機械可読
```

入力形式（1行1質問）。正解は chunk_id より `source_file` + `heading` 指定を推奨します
（chunk_id はチャンク挿入でずれます）。`relevant` が空の行は「該当なしが正解」の質問です。

```json
{"query": "降水時に身を守る携帯品の選び方", "relevant": [{"source_file": "kurashi.md", "heading": "傘の選び方"}]}
{"query": "量子コンピュータの誤り訂正の仕組み", "relevant": []}
```

自分の文書で評価セットを作る手順: ①文書から代表的な見出しを10〜20件選ぶ
②本文の言葉をそのまま使わない言い換え質問を書く ③文書にない話題の質問を数件混ぜる
④ `eval` を実行し、順位が低い質問はデバッグJSONと `vector_score` を見て
チャンク設定・候補数・閾値のどれが原因か切り分ける。

## 終了コード

- `0`: 正常（検索ヒット0件を含む）
- `1`: 失敗。バッチ処理（parse/chunk/embed/sync）で一部ファイルが失敗した場合も `1` になります
  （成功したファイルの処理は完了しています）。詳細は stderr のログを見てください。
- `2`: 引数エラー（argparse）

## 設定と再構築

設定は `config.json`（`python main.py config --キー 値` でも変更可）。
次の設定を変えたら `python main.py sync --rebuild` が必要です（変えただけでは既存チャンクに反映されません）:
`chunk_level` / `chunk_max_chars` / `do_ocr` / `pdf_split_pages` / `embedding_provider` / `embedding_model`。
`search_limit` / `search_candidates` / `min_vector_score` は検索時のみ効くので再構築不要です。
索引自体は差分更新されます（追加・変更・削除されたチャンクだけ反映、変更なしなら更新なし）。
`sync --rebuild` は索引の全再構築も強制します。

## プライバシー

- 既定（`embedding_provider=local`）では文書・クエリは外部送信されません。完全オフラインで動きます
  （モデル取得時のみ通信）。
- `embedding_provider=openai` にした場合と `ask` の回答生成では、文書・クエリが OpenAI API へ送信されます。
  機密文書では使わないでください。`none` は BM25 のみ（埋め込みなし）です。

## トラブルシューティング

- `Chunk ID ... not found in loaded chunks` 警告: 索引と `chunks/` がずれている。
  `whoosh_index/`・`qdrant_data/`・`chunks/` の中身を消して `sync` し直す。
- 検索結果がおかしい: `retrieval_debug/search_*.json` で各エンジンの順位と RRF スコアを確認する。
  クエリの言い換え・分割を試すと改善することが多い。
- モデルダウンロードに失敗する: ネットワークを確認するか、`config --embedding-provider none` で
  BM25 のみで続行する。
- 巨大PDFでメモリ不足: `do_ocr=false`（既定）のまま、`pdf_split_pages` で自動分割される。
  手動分割は `python main.py split input/sample.pdf --pages 20`。
