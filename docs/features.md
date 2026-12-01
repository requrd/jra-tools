# 学習・推論の入力を作る関数
`jra_tools.machine_learning.features` の仕様。jra-tools を import する側が、何を用意し、どの関数をどう呼べば、何が得られるかを書く。関数ごとの引数の細かい説明は、docstring(README の「API リファレンス」)を参照。

## 概要
jra-tools は Python のライブラリで、使う側は自分の Python のコードから `features` モジュールの関数を呼ぶ。使う側が DB にビューを用意し、特徴量の仕様のファイルを書くと、jra-tools の関数がビューを読み、学習・評価・推論の入力を同じ手順で作る。学習した Keras のモデルは、jra-tools の関数が仕様と一緒にフォルダに保存し、推論する側はそのフォルダから同じ入力を作れる。

| 使う側が用意するもの | 使う側が呼ぶ関数 | 得られるもの |
|---|---|---|
| 入力のビュー・ラベルのビュー・カテゴリの対応表(DB)、特徴量の仕様のファイル | `load_feature_spec`・`pin_spec` | 固定した仕様(学習に使う仕様) |
| 固定した仕様 | `load_dataset` | 学習データ(`x`・`labels`) |
| 学習した Keras のモデル | `save_model` | モデルのフォルダ |
| モデルのフォルダ | `load_model_feature_spec`・`predict_finish_probabilities` | 出走馬ごとの確率 |
| compile した Keras のモデル | `evaluate` | 評価期間の確率と loss・指標 |

jra-tools は、モデルを作らず、DB に書かない。モデルの構造と学習、推論の結果・評価の記録を DB に書くことは、使う側が行う。

```python
from jra_tools.machine_learning import features

spec = features.pin_spec(features.load_feature_spec("spec.yaml"))
dataset = features.load_dataset(spec, 20180101, 20241231)
model.fit(dataset.x, dataset.labels)                  # 使う側のKerasのモデル
features.save_model(model, spec, "models/sample")
```

## 準備
開発を始める前に、次のものを用意する。jra-tools は DB にビュー・表を作らないので、DB は定義とデータがそろったものを使う。

| 用意するもの | 置く場所 | 具体的に |
|---|---|---|
| Python の環境 | 使う側の開発環境 | Python 3.13 以上に `pip install "jra-tools[postgres]"`(TensorFlow・pandas・Postgres のドライバも入る) |
| DB | 使う側から接続できる場所 | PostgreSQL(17 で確かめている)。空の DB では動かない。[DB に要るもの](#db-に要るもの)の表・ビューが定義され、データが入っている DB |
| DB のロール | DB | [DB に要るもの](#db-に要るもの)を読める(スキーマの使用権と SELECT がある)ロール。DB に書く権限は要らない。`pin_spec` は、`model`・`features`・`sandbox` のうち DB にあるスキーマすべての使用権が要る(引く先は引数 `category_sources` で絞れる) |
| 接続先 | 使う側のプロセスの環境変数 `DB` | SQLAlchemy の URL。例: `postgresql+psycopg://<ロール>:<パスワード>@<ホスト>:5432/<DB名>`。関数は呼ばれるたびにこの接続先を使う(使う側は engine を作らない) |
| 特徴量の仕様のファイル | 使う側のリポジトリ | YAML のファイル([特徴量の仕様のファイル](#特徴量の仕様のファイル)) |
| モデル | 使う側のコード | Keras のモデル([モデル](#モデル)) |

sazanami では、DB は分析用の Postgres(home lab)で、表・ビューの定義は sazanami-batch の `schemas/` にあり、データは毎日の取り込みで入っている。

## DB に要るもの
関数が読む表・ビュー。jra-tools はどれも作らないので、使う側が定義してデータを入れておく。ビューでも表でもよい。

| 表・ビュー | 読む関数 | 列 |
|---|---|---|
| 入力のビュー(名前は仕様の `source`。例: `features.entries_v2`) | すべての関数 | [入力のビュー](#入力のビュー) |
| ラベルのビュー(既定は `features.labels_v2`) | `load_dataset`・`evaluate` | [ラベルのビュー](#ラベルのビュー) |
| カテゴリの対応表(`model.code_categories`・`features.code_categories`・`sandbox.code_categories` のうち、あるもの) | `pin_spec`(仕様に `category` の列があるとき) | [カテゴリの対応表](#カテゴリの対応表) |
| `model.races` | `evaluate` | `race_date`(date)・`year_complete`(boolean。その年の成績がそろって締めたら真) |

### 入力のビュー
特徴量を1頭1行で返すビュー(表でもよい)。名前は特徴量の仕様の `source` に書く。

| 列 | 型 | 内容 |
|---|---|---|
| `racehorsekey` | 文字列 | 出走馬のキー |
| `racekey` | 文字列 | レースのキー |
| `race_date` | date | 開催日 |
| `umaban` | 整数 | 馬番(1〜`max_horses`) |
| 特徴量の列 | 数値、またはコード(文字列) | 特徴量の仕様に書いた列 |

- 数値の列に NULL があると、読み込みでエラーになる。NULL をどう埋めるかはビューで決める
- 列の名前は、特徴量の仕様の名前と同じにする(違うときは、仕様の `source` に列の名前を書く)
- ビューの定義を変えると、そのビューで固定した仕様は使えなくなる([pin_spec](#pin_spec))。特徴量を足すときは、版を上げた新しいビュー(`entries_v3` など)を作る

### ラベルのビュー
学習・評価の正解を1頭1行で返すビュー。既定は `features.labels_v2`。関数の引数 `labels` で替えられる。

| 列 | 型 | 内容 |
|---|---|---|
| `racehorsekey` | 文字列 | 出走馬のキー(入力のビューと同じ) |
| `finish_order` | 整数 | 着順 |

- 入力のビューの出走馬に、ラベルのビューの行がないと、学習・評価の読み込みでエラーになる

### カテゴリの対応表
コード(文字列)の列を one-hot にするときに、コード→番号を引く表。次のどれか(DB にあるもの)に置く。

| 置き場所 | 列 |
|---|---|
| `model.code_categories`・`features.code_categories`・`sandbox.code_categories` | `item`(項目の名前)・`code`(コード)・`category_no`(1からの番号)・`label`(名前) |

- 特徴量の列の名前(仕様の `source`)を `item` として引く。列の名前が項目の名前と違うときは、ビューで別名を付ける(例: `waku as wakuban`)
- 項目がどの表にもないとき、2つ以上の表にあるときは、`pin_spec` でエラーになる

## 特徴量の仕様のファイル
どのビューのどの列を、どう変換して入力にするかを書く YAML のファイル。使う側のリポジトリに置く。

```yaml
name: sample                     # 仕様の名前
max_horses: 18                   # 1レースの馬番の数
source: features.entries_v2      # 入力のビュー
train_from: 2018-01-01           # 学習期間(省略できる。書くときは両方)
train_to: 2024-12-31
groups:
  - name: scores
    transform: standardize_per_race
    features:
      - {name: idm_forecast}
  - name: categories
    transform: none
    features:
      - {name: wakuban, encode: category}
```

| 項目 | 内容 |
|---|---|
| `name` | 仕様の名前。読み込みの保存ファイルの名前にも使う |
| `max_horses` | 1レースの馬番の数(18) |
| `source` | 入力のビュー(`スキーマ.名前`) |
| `train_from`・`train_to` | 学習期間(両端を含む)。推論する日が学習期間に入っていないかを、使う側が確かめるために残す |
| `groups[].name` | 特徴量のグループの名前 |
| `groups[].transform` | `none`、または `standardize_per_race`(グループの列を、レースごとに標準化する。存在しない馬番の0の行も含めた `max_horses` 行で計算) |
| `groups[].features[].name` | 特徴量の名前 |
| `groups[].features[].source` | 入力のビューの列の名前(省略すると `name`) |
| `groups[].features[].encode` | `number`(既定。値をそのまま使う)、または `category`(カテゴリの対応表で番号にし、one-hot にする) |

次の項目は、使う側は書かない。jra-tools の関数が書き込む。

| 項目 | 書き込む関数 | 内容 |
|---|---|---|
| `view_digest` | `pin_spec` | 入力のビューの定義のハッシュ |
| `groups[].features[].categories` | `pin_spec` | `category` の列のコード→番号 |
| `output_names` | `save_model` | モデルの出力の名前(1着→5着の順) |

## モデル
使う側が Keras で作り、学習する。jra-tools の関数に渡すモデルは、次を満たす。

| 項目 | 仕様 |
|---|---|
| 入力 | 1つ。形は `(None, max_horses, 次元)`。次元は固定した仕様の `size` |
| 出力 | 5つ。順に1着〜5着の確率で、それぞれ `(None, max_horses)`。各レースの馬番の位置で合計1(softmax) |
| 出力の名前 | 5つとも違う名前(Keras の `model.output_names`)。`save_model` が仕様の `output_names` に書き込み、推論はこの名前で出力を引く |
| `evaluate` に渡すとき | compile 済み。指標の名前は `<出力の名前>_<指標>` で、出力ごとに分ける |
| `predict_finish_probabilities` に渡すとき | `predict(x)` が、出力の名前→値の辞書か、出力の順のリストを返す(Keras のモデル、`keras.layers.TFSMLayer` のどちらでもよい) |

## 関数
使う側は次の順に呼ぶ。期間・開催日は YYYYMMDD の整数で、期間は両端を含む。

| 場面 | 関数 | 戻り値 |
|---|---|---|
| 仕様を読む | `load_feature_spec(path)` | 仕様(`FeatureSpec`) |
| 学習の前 | `pin_spec(spec)` | 固定した仕様 |
| 学習 | `load_dataset(spec, start, end, labels=..., cache_dir=None)` | 学習データ(`TableDataset`) |
| 学習のあと | `save_model(model, spec, model_dir)` | モデルのフォルダのパス |
| 評価 | `evaluate(spec, start, end, model, labels=..., cache_dir=None)` | 確率の表と、loss・指標の表 |
| 推論 | `load_model_feature_spec(model_dir)` | フォルダに保存した仕様 |
| 推論 | `predict_finish_probabilities(spec, ymd, model)` | 出走馬ごとの1〜3着の確率 |

### pin_spec
仕様を固定する関数。入力のビューの今の定義のハッシュを `view_digest` に、カテゴリの対応表のコード→番号を `categories` に書き込んだ仕様を返す(ファイルには書かない)。

- 学習の前に1回呼び、返った仕様で学習・保存する。推論は保存した仕様を使い、DB から番号を引き直さない
- 固定していない仕様を `load_dataset`・`save_model`・`evaluate`・推論の関数に渡すとエラーになる
- ハッシュは、入力のビューと、それが依存するビュー・関数の定義から作る。依存していないビュー・関数の変更、空白・コメントの違いでは変わらない。ビューの名前も含むので、同じ定義を別のスキーマへ移すと変わる。Postgres のメジャーバージョンを上げると変わることがある
- 関数の中から呼ぶ関数の依存をたどれるのは、`RETURN` で書いた SQL の関数。`AS $$...$$` の本体の中は、Postgres が依存を記録しないのでハッシュに入らない

### load_dataset
入力のビューとラベルのビューを期間で読み、学習データを返す。

- 読む前に、仕様の列が入力のビューにあるか、今のハッシュが `view_digest` と同じかを確かめ、違えばエラーになる。ビューの定義を変えたら、`pin_spec` からやり直す
- 1年ずつ、1トランザクションで読む。読む前に入力のビューを共有ロックする(読み終わるまで、ビューは作り直されない)
- `cache_dir` を渡すと、読んだ表を保存し、次からはビューを読まずにそれを使う([読み込みの保存ファイル](#読み込みの保存ファイル))

### save_model
学習したモデルを、推論できる形でフォルダに保存する。仕様に `output_names` を書き込み、モデルと一緒に保存する([モデルのフォルダ](#モデルのフォルダ))。

- 仕様が固定されていない、モデルの入力の形が仕様と合わない、出力の名前が5つでないときは、何も書かずにエラーになる
- Keras 3 の `model.export` は出力の名前を `output_0`… にするので、保存には使わない

### evaluate
評価期間を読み、モデルの loss・指標と、出走馬ごとの1〜5着の確率を返す。DB には書かない。

- 評価期間は、締めた年(`model.races.year_complete` が真の年)に限る。締めていない年が入っていればエラーになる
- 仕様に `output_names` がなければエラーになる(`save_model` のあとの仕様、または `load_model_feature_spec` で読んだ仕様を渡す)
- 確率の表の列は `racehorsekey`・`first_prob`〜`fifth_prob`。loss・指標の表の列は `output`(出力の名前、合計は `total`)・`metric`・`value`

### load_model_feature_spec と predict_finish_probabilities
推論する側は、モデルのフォルダから仕様を読み、開催日の入力を作って確率を出す。jra-tools はモデル本体を読み込まないので、モデルは使う側が読む。

```python
spec = features.load_model_feature_spec(model_dir)
model = keras.layers.TFSMLayer(model_dir, call_endpoint="serving_default")
rows = features.predict_finish_probabilities(spec, 20261206, model)
# [(racehorsekey, 1着の確率, 2着の確率, 3着の確率), ...]。出走がなければ空
```

- `load_model_feature_spec` は、フォルダの仕様とモデルの入力の形・出力の名前を照合し、合わなければエラーになる
- 開催日の入力を読むときも、今のハッシュが仕様の `view_digest` と同じかを確かめる。入力のビューの定義が学習したときと違えば、エラーになる(推論は止まる)
- 入力を作るまでで止めるときは `load_input(spec, ymd)`(`x`・`racekeys` を返す)

## 関数が作るもの
### 学習データ
`load_dataset` が返す `TableDataset`。

| 属性 | 形 | 中身 |
|---|---|---|
| `x` | `(レース数, max_horses, 次元)` | 入力。馬番 − 1 の位置に各馬を置き、存在しない馬番は0 |
| `labels` | 5つの `(レース数, max_horses)` のリスト | 1着〜5着の正解の one-hot(1着→5着の順) |
| `racekeys` | `(レース数,)` | 各レースのキー |

- 次元は、数値の列の数と、カテゴリの列ごとの(番号の数 + 1)の合計。固定した仕様の `size` で取れる。カテゴリの最後の列には、対応表にないコード(学習のあとに増えたものなど)と NULL が入る。例: 枠は 8 + 1 = 9次元
- 列の並びは、グループの順、グループの中は特徴量の順
- レースの並びは開催日・レースキーの順

### モデルのフォルダ
`save_model` が書く。推論する側は、このフォルダから仕様を読み、同じ入力を作れる。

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

### 読み込みの保存ファイル
`cache_dir` を渡したときに、関数がビューから読んだ表を残すファイル。名前は `<仕様の名前>_<開始日>_<終了日>.parquet`。

- ファイルには、入力の作り方(`source`・`view_digest`・特徴量・カテゴリの対応)のハッシュ・期間・ラベルのビューを入れる。今の仕様と違えばエラーになる。仕様を変えたら、ファイルを消すか、`cache_dir` を替える
- 学習データは毎回この表から作る
