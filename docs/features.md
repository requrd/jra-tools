# 学習の入力とモデルのフォルダの仕様
`jra_tools.machine_learning.features` が提供する仕組みの仕様。

## 概要
データ分析基盤の理想の「計算の定義は1か所にあり、学習・推論・分析は同じ定義を使う」「結果は、どのデータとどの定義から出たかが分かる」を、学習と推論の入力について満たすための仕組み。

| 仕組み | 内容 |
|---|---|
| 特徴量の仕様 | どのビューのどの列を、どう変換して入力にするかを1つの YAML に書く。学習・評価・推論の入力は、どれもこの仕様から同じ手順で作る |
| 仕様の固定 | 学習の前に、読むビューの定義のハッシュと、カテゴリの番号を仕様に書き込む。固定した仕様は、あとから DB が変わっても同じ入力を作るか、作れなければ止まる |
| 入力の読み込み | 固定した仕様に従ってビューを読み、テンソルにする |
| モデルのフォルダ | 学習したモデルと固定した仕様を1つのフォルダに保存する。推論する側は、このフォルダから同じ入力を作れる。どのビューの定義・どの学習期間で作ったかが、フォルダに残る |

jra-tools はモデルを作らず、DB に書かない。モデルの構造と学習の手順、推論の結果の記録は使う側が持つ。

## 特徴量の仕様
YAML のファイル。項目は、書く人ごとに3つに分かれる。

```yaml
name: sample                           # 仕様の名前
max_horses: 18                         # 1レースの馬番の位置の数
source: features.entries_v2            # 入力を読むビュー
groups:
  - name: scores
    transform: standardize_per_race
    features:
      - {name: idm_forecast}
  - name: categories
    transform: none
    features:
      - {name: wakuban, encode: category}
train_from: 2018-01-01                 # 学習期間(保存の前に書く)
train_to: 2024-12-31
# ここから下は、jra-toolsが書き込む
view_digest: 1c445b...                 # 固定で書き込む
output_names: [activation_4, activation_5, activation_6, activation_7, activation_8]  # 保存で書き込む
```

### 使う側が書く項目
| 項目 | 内容 |
|---|---|
| `name` | 仕様の名前。読み直しの節約のファイル名にも使う |
| `max_horses` | 1レースの馬番の位置の数(18) |
| `source` | 入力を読むビュー(`スキーマ.名前`) |
| `groups[].name` | グループの名前 |
| `groups[].transform` | `none`、または `standardize_per_race`(レースごとに標準化。存在しない馬番の0の行も含めた `max_horses` 行で計算) |
| `groups[].features[].name` | 特徴量の名前 |
| `groups[].features[].source` | ビューの列の名前(省略すると `name`) |
| `groups[].features[].encode` | `number`(既定)、または `category`(one-hot) |
| `train_from`・`train_to` | 学習期間(両端を含む)。推論する日が学習期間に入っていないかを、使う側が確かめるために残す |

### 固定で書き込まれる項目
| 項目 | 内容 |
|---|---|
| `view_digest` | `source` の定義のハッシュ([ビューのハッシュ](#ビューのハッシュ)) |
| `groups[].features[].categories` | `category` の列の、コード→番号の対応([カテゴリの番号](#カテゴリの番号)) |

### 保存で書き込まれる項目
| 項目 | 内容 |
|---|---|
| `output_names` | モデルの出力の名前(1着→5着の順。[モデルの仕様](#モデルの仕様)) |

## 仕様の固定
`pin_spec` が、仕様に `view_digest` とすべての `categories` を書き込む。固定は学習の前に1回行い、固定した仕様をモデルと一緒に保存する。推論は保存した仕様を使い、DB からカテゴリの番号を引き直さない。

入力を作るとき(読み込み・保存・推論)は、仕様が固定されている必要がある。固定されていなければ止まる。

### カテゴリの番号
- 番号の対応の正は、分析用の Postgres の `code_categories`(1コード1行 `item, code, category_no, label`)。番号は1から
- 特徴量の `source`(列の名前)を項目の名前(`item`)として引く。列の値はコード(文字列)
- 引く先は `model.code_categories`・`features.code_categories`・`sandbox.code_categories` のうち DB にあるもの。項目がどこにもないとき、2か所以上にあるときは止まる
- ビューの列の名前が項目の名前と違うときは、ビューで別名を付ける(例: `waku as wakuban`)
- one-hot は(番号の数 + 1)列。最後の列は例外の列で、対応にないコード(学習のあとに増えたものなど)と NULL が入る。例: 枠は 8 + 1 = 9次元

### ビューのハッシュ
- ハッシュは、`source` と、`source` が依存するビュー・関数の定義(Postgres が保存した形)から作る。依存していないビュー・関数を変えてもハッシュは変わらない。空白・コメントの違いでは変わらない。staging の表は名前を含め、データは含めない
- ビューの名前も含む。sandbox のビューで固定した仕様は、同じ定義を `features` へ移すと合わない
- 関数の中から呼ぶ関数をたどれるのは、`RETURN` で書いた SQL の関数。`AS $$...$$` の本体は Postgres が依存を記録しないので、たどれない
- Postgres のメジャーバージョンを上げると変わることがある
- 読み込みのたびに、今のハッシュと `view_digest` を比べ、違えば止まる。定義を変えたら(バグの修正でも)、仕様を固定し直すか、版を上げたビュー(`entries_v3` など)を足す

## 入力の読み込み
### 読むビューと列
| ビュー | 要る列 |
|---|---|
| 入力(仕様の `source`) | `racehorsekey`・`racekey`・`race_date`(date)・`umaban` と、仕様の特徴量の列 |
| ラベル(既定は `features.labels_v2`) | `racehorsekey`・`finish_order` |

- 仕様の列が `source` にないときは止まる
- 数値の列に NULL があれば止まる(NULL の扱いはビューで決める)。文字列は0にする
- 成績(ラベルのビューの行)のない出走があれば止まる
- 1回の読み込みは1トランザクションで、先に `source` を共有ロックする(読み終わるまで、ビューは作り直されない)
- staging は読まない

### 期間
- 期間は YYYYMMDD の整数で、両端を含む。1年ずつ読む
- 評価で読む期間は、締めた年(`model.races.year_complete` が真の年)に限る。締めていない年が入っていれば止まる

### 読み直しの節約(`cache_dir`)
- `cache_dir` を渡すと、ビューから読んだ表を `<仕様の名前>_<開始日>_<終了日>.parquet` に残し、次からはビューを読まずにそれを使う。テンソルは毎回、表から作る
- ファイルには、入力の作り方のハッシュ(`source`・`view_digest`・特徴量・カテゴリの対応)・期間・ラベルのビューを入れる。今の仕様と違えば止まる(ファイルを消すか、置き場所を替える)

## テンソル
| 名前 | 形 | 中身 |
|---|---|---|
| `x` | `(レース数, max_horses, 次元)` | 入力。馬番 − 1 の位置に各馬を置き、存在しない馬番は0 |
| `labels` | 5つの `(レース数, max_horses)` のリスト | 1着〜5着の正解の one-hot(1着→5着の順) |
| `racekeys` | `(レース数,)` | 各レースのキー |

- 次元 = 数値の列の数 + カテゴリの列ごとの(番号の数 + 1)の合計。仕様の `size` で取れる
- グループごとに、カテゴリの one-hot・レースごとの標準化をしてから、グループの順に並べる
- レースの並びは開催日・レースキーの順
- 推論の入力は `x` と `racekeys`(ラベルを読まない)

## モデルの仕様
jra-tools は、使う側が作ったモデルを、保存・評価・推論のときに受け取る。モデルは次の仕様を満たす。

| 項目 | 仕様 |
|---|---|
| 入力 | 1つ。形は `(None, max_horses, 次元)`(仕様の `max_horses`・`size` と同じ) |
| 出力 | 5つ。順に1着〜5着の確率で、それぞれ `(None, max_horses)`。各レースの馬番の位置で合計1(softmax) |
| 出力の名前 | 5つとも違う名前(Keras の `model.output_names`)。保存のときに仕様の `output_names` に書き込まれ、推論はこの名前で出力を引く |
| 評価に渡すとき | compile 済み(`evaluate`・`predict` を呼ぶ)。指標の名前は `<出力の名前>_<指標>` で、出力ごとに分ける |
| 推論に渡すとき | `predict(x)` が、出力の名前→値の辞書か、出力の順のリストを返す(Keras のモデル、`TFSMLayer` のどちらでもよい) |

## モデルのフォルダ
`save_model` が書き、`load_model_feature_spec` が仕様を読む。

```
<model_dir>/
  saved_model.pb       TensorFlowのSavedModel
  variables/           重み
  assets/
  fingerprint.pb
  feature_spec.yaml    固定した仕様(output_names・学習期間を含む)
```

- `serving_default` のシグネチャは、入力1つ(`(None, max_horses, 次元)`)を受け取り、出力の名前→確率(`(None, max_horses)`)の辞書を返す
- `feature_spec.yaml` の `output_names` は、その辞書のキーを1着→5着の順に並べたもの
- 書くとき・読むときに、仕様が固定されていること、仕様とモデルの入力の形、`output_names` とモデルの出力の名前を照合し、合わなければ止まる(書くときは何も書かない)
- Keras 3 の `model.export` で書いたフォルダは、出力の名前が `output_0`… になり、モデルの仕様に合わない
- jra-tools はモデル本体を読み込まない。推論に使うモデルは使う側が読む(`keras.layers.TFSMLayer(model_dir, call_endpoint="serving_default")`)。評価には、フォルダではなく compile した Keras のモデルを渡す
