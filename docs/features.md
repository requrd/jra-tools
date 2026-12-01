# 学習・推論の入力を作る関数
`jra_tools.machine_learning.features` の仕様。jra-tools を import する側が、何を用意し、どの関数をどう呼べば、何が得られるかを書く。

## 概要
jra-tools は Python のライブラリで、使う側は自分の Python のコードから `jra_tools.machine_learning.features` の関数を呼ぶ。関数は PostgreSQL のビューを読み、学習・評価・推論の入力を同じ手順で作る。学習した Keras のモデルは、関数が特徴量の仕様と一緒にディレクトリに保存し、推論する側はそのディレクトリから同じ入力を作れる。

| 使う側が渡すもの | 関数 | 戻り値 |
|---|---|---|
| 特徴量の仕様の YAML ファイルのパス(`str`) | `load_feature_spec` | `FeatureSpec` |
| `FeatureSpec` | `pin_spec` | 固定した `FeatureSpec` |
| 固定した `FeatureSpec`、期間(`int`) | `load_dataset` | `TableDataset`(`numpy.ndarray` の学習データ) |
| `keras.Model`、固定した `FeatureSpec`、ディレクトリのパス | `save_model` | `pathlib.Path`(書いた `feature_spec.yaml`) |
| モデルのディレクトリのパス | `load_model_feature_spec` | `FeatureSpec` |
| `FeatureSpec`、開催日(`int`)、推論できるモデル | `predict_finish_probabilities` | `list[tuple[str, float, float, float]]` |
| `FeatureSpec`、期間(`int`)、compile した `keras.Model` | `evaluate` | `tuple[pandas.DataFrame, pandas.DataFrame]` |

jra-tools は、モデルを作らず、データベースに書かない。モデルの構造と学習、推論の結果・評価の記録をデータベースに書くことは、使う側が行う。

```python
from jra_tools.machine_learning import features

spec = features.pin_spec(features.load_feature_spec("spec.yaml"))
dataset = features.load_dataset(spec, 20180101, 20241231)
model.fit(dataset.x, dataset.labels)                  # 使う側のkeras.Model
features.save_model(model, spec, "models/sample")
```

## 準備
開発を始める前に、次のものを用意する。jra-tools はデータベースにビュー・テーブルを作らないので、データベースは定義とデータがそろったものを使う。

| 用意するもの | 置く場所 | 具体的に |
|---|---|---|
| Python の環境 | 使う側の開発環境 | Python 3.13 以上に `pip install "jra-tools[postgres]"`(TensorFlow・pandas・psycopg も入る) |
| データベース | 使う側から接続できる場所 | PostgreSQL(17 で確かめている)。空のデータベースでは動かない。[データベースに要るもの](#データベースに要るもの)のビュー・テーブルが定義され、データが入っているデータベース |
| データベースのロール | データベース | [データベースに要るもの](#データベースに要るもの)を読める(スキーマの USAGE とビュー・テーブルの SELECT がある)ロール。書く権限は要らない。`pin_spec` は、`model`・`features`・`sandbox` のうちデータベースにあるスキーマすべての USAGE が要る(引く先は引数 `category_sources` で絞れる) |
| 接続先 | 使う側のプロセスの環境変数 `DB` | SQLAlchemy の URL(`str`)。例: `postgresql+psycopg://<ロール>:<パスワード>@<ホスト>:5432/<データベース名>`。関数は呼ばれるたびにこの接続先を使う(使う側は engine を作らない) |
| 特徴量の仕様の YAML ファイル | 使う側のリポジトリ | [特徴量の仕様の YAML ファイル](#特徴量の仕様の-yaml-ファイル) |
| モデル | 使う側のコード | `keras.Model`([モデル](#モデル)) |

sazanami では、データベースは分析用の Postgres(home lab)で、ビュー・テーブルの定義は sazanami-batch の `schemas/` にあり、データは毎日の取り込みで入っている。

## データベースに要るもの
関数が読むビュー・テーブル。jra-tools はどれも作らないので、使う側が定義してデータを入れておく。どれもビューでもテーブルでもよい。名前は `スキーマ名.ビュー名` の形の文字列で指定し、大文字・小文字を含めてデータベースの名前と一致させる(関数は名前を引用符で囲んで使う)。

| ビュー・テーブル | 名前 | 読む関数 |
|---|---|---|
| 入力のビュー | 特徴量の仕様の `source` に書いた名前(例: `features.entries_v2`) | すべての関数 |
| ラベルのビュー | 引数 `labels`(既定は `features.labels_v2`) | `load_dataset`・`evaluate` |
| カテゴリの対応表 | `model.code_categories`・`features.code_categories`・`sandbox.code_categories`(あるもの) | `pin_spec` |
| レース | `model.races` | `evaluate` |

### 入力のビュー
1行が1頭の出走。

| 列名 | PostgreSQL の型 | 内容 |
|---|---|---|
| `racehorsekey` | `text` | 出走馬のキー |
| `racekey` | `text` | レースのキー |
| `race_date` | `date` | 開催日 |
| `umaban` | 整数(`integer` など) | 馬番(1〜`max_horses`) |
| 特徴量の列名 | 数値(`integer`・`double precision` など)、`encode: category` の列は `text` | 特徴量の仕様の `groups[].features[].source` に書いた列名 |

- 数値の特徴量の列に NULL があると、読み込みで `ValueError` になる。NULL をどう埋めるかはビューで決める
- `encode: category` の列の NULL と、カテゴリの対応表にないコードは、one-hot の最後の列(例外の列)になる
- ビューの定義を変えると、そのビューで固定した `FeatureSpec` は使えなくなる([pin_spec](#pin_spec))。特徴量を足すときは、版を上げた新しいビュー(`entries_v3` など)を作る

### ラベルのビュー
1行が1頭の確定した成績。

| 列名 | PostgreSQL の型 | 内容 |
|---|---|---|
| `racehorsekey` | `text` | 出走馬のキー(入力のビューと同じ値) |
| `finish_order` | 整数(`integer` など) | 着順 |

- 入力のビューの出走馬に、ラベルのビューの行がないと、読み込みで `ValueError` になる

### カテゴリの対応表
`encode: category` の列のコードを、one-hot の番号にする対応表。

| 列名 | PostgreSQL の型 | 内容 |
|---|---|---|
| `item` | `text` | 項目名。入力のビューの列名と同じ |
| `code` | `text` | コード |
| `category_no` | `integer` | 番号(1から) |

- 3つの名前のうち、データベースにあるものを探す。項目名がどれにもないとき、2つ以上にあるときは `pin_spec` で `ValueError` になる
- 入力のビューの列名が項目名と違うときは、ビューで別名を付ける(例: `waku as wakuban`)

### レース
| 列名 | PostgreSQL の型 | 内容 |
|---|---|---|
| `race_date` | `date` | 開催日 |
| `year_complete` | `boolean` | その年の成績がそろって締めたら真 |

## 特徴量の仕様の YAML ファイル
どのビューのどの列を、どう変換して入力にするかを書く YAML ファイル。`load_feature_spec(path)` で読むと `FeatureSpec` になる。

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

| キー | 型 | 必須 | 内容 |
|---|---|---|---|
| `name` | 文字列 | 必須 | 仕様の名前。キャッシュのファイル名にも使う |
| `max_horses` | 整数 | 必須 | 1レースの馬番の数(18) |
| `source` | 文字列 | 必須 | 入力のビューの名前(`スキーマ名.ビュー名`) |
| `train_from`・`train_to` | 日付(`YYYY-MM-DD`) | 任意(書くときは両方) | 学習期間(両端を含む)。推論する日が学習期間に入っていないかを、使う側が確かめるために残す |
| `groups` | リスト | 必須 | 特徴量のグループ。入力の次元はこの順に並ぶ |
| `groups[].name` | 文字列 | 必須 | グループの名前 |
| `groups[].transform` | `none` または `standardize_per_race` | 必須 | `standardize_per_race` は、グループの列をレースごとに標準化する(存在しない馬番の0の行も含めた `max_horses` 行で計算) |
| `groups[].features` | リスト | 必須 | 特徴量。グループの中の次元はこの順に並ぶ |
| `groups[].features[].name` | 文字列 | 必須 | 特徴量の名前 |
| `groups[].features[].source` | 文字列 | 任意(省略すると `name`) | 入力のビューの列名(`.` を含まない) |
| `groups[].features[].encode` | `number` または `category` | 任意(既定は `number`) | `number` は値をそのまま使う。`category` はカテゴリの対応表で番号にし、one-hot にする |

次のキーは、使う側は書かない。jra-tools の関数が書き込む。

| キー | 型 | 書き込む関数 | 内容 |
|---|---|---|---|
| `view_digest` | 文字列 | `pin_spec` | 入力のビューの定義のハッシュ |
| `groups[].features[].categories` | 文字列→整数の辞書 | `pin_spec` | `category` の列のコード→番号 |
| `output_names` | 文字列のリスト(5つ) | `save_model` | モデルの出力の名前(1着→5着の順) |

## モデル
使う側が Keras で作り、学習する。関数に渡すモデルは、次を満たす。

| 項目 | 仕様 |
|---|---|
| 入力 | 1つ。形は `(None, max_horses, 次元)`。次元は固定した `FeatureSpec` の `size`(`int`) |
| 出力 | 5つ。順に1着〜5着の確率で、それぞれ `(None, max_horses)`。各レースの馬番の位置で合計1(softmax) |
| 出力の名前 | 5つとも違う名前(`model.output_names`)。`save_model` が `output_names` に書き込み、推論はこの名前で出力を引く |
| `evaluate` に渡すとき | compile 済みの `keras.Model`。指標の名前は `<出力の名前>_<指標>` で、出力ごとに分ける |
| `predict_finish_probabilities` に渡すとき | `predict(x)` が、出力の名前→`numpy.ndarray` の辞書か、出力の順の `numpy.ndarray` のリストを返すもの(`keras.Model`、`keras.layers.TFSMLayer` のどちらでもよい) |

## 関数
期間・開催日は `YYYYMMDD` の `int`(例: `20241231`)で、期間は両端を含む。パスは `str` または `pathlib.Path`。このページに書いた条件を満たさないときのエラーは `ValueError`(ファイル・データベースの接続のエラーは、それぞれのライブラリの例外のまま出る)。

| 場面 | 関数 | 戻り値 |
|---|---|---|
| 仕様を読む | `load_feature_spec(path)` | `FeatureSpec` |
| 学習の前 | `pin_spec(spec, category_sources=(...))` | `FeatureSpec`(固定した仕様) |
| 学習 | `load_dataset(spec, start, end, labels="features.labels_v2", cache_dir=None)` | `TableDataset` |
| 学習のあと | `save_model(model, spec, model_dir)` | `pathlib.Path`(書いた `feature_spec.yaml`) |
| 評価 | `evaluate(spec, start, end, model, labels="features.labels_v2", cache_dir=None)` | `tuple[pandas.DataFrame, pandas.DataFrame]` |
| 推論 | `load_model_feature_spec(model_dir)` | `FeatureSpec` |
| 推論 | `predict_finish_probabilities(spec, ymd, model)` | `list[tuple[str, float, float, float]]` |
| 推論の入力を作る | `load_input(spec, ymd)` | `InputDataset` |

### pin_spec
`FeatureSpec` を固定する。入力のビューの今の定義のハッシュを `view_digest` に、カテゴリの対応表のコード→番号を `categories` に入れた新しい `FeatureSpec` を返す。ファイルには書かない。

- 学習の前に1回呼び、返った `FeatureSpec` で学習・保存する。推論は保存した仕様を使い、データベースから番号を引き直さない
- 固定していない `FeatureSpec` を、`load_dataset`・`save_model`・`evaluate`・`load_input`・`predict_finish_probabilities` に渡すと `ValueError` になる
- ハッシュは、入力のビューと、それが依存するビュー・関数の定義から作る。依存していないビュー・関数の変更、空白・コメントの違いでは変わらない。ビューの名前も含むので、同じ定義を別のスキーマへ移すと変わる。PostgreSQL のメジャーバージョンを上げると変わることがある
- SQL の関数の中から呼ぶ関数の依存をたどれるのは、`RETURN` で書いた関数。`AS $$...$$` の本体の中は、PostgreSQL が依存を記録しないのでハッシュに入らない

### load_dataset
入力のビューとラベルのビューを期間で読み、`TableDataset` を返す。

- 読む前に、`FeatureSpec` の列名が入力のビューにあるか、今のハッシュが `view_digest` と同じかを確かめ、違えば `ValueError` になる。ビューの定義を変えたら、`pin_spec` からやり直す
- 1年ずつ、1トランザクションで読む。読む前に入力のビューを `ACCESS SHARE` でロックする(読み終わるまで、ビューは作り直されない)
- `cache_dir` を渡すと、読んだ結果をファイルに保存し、次からはビューを読まずにそれを使う([キャッシュのファイル](#キャッシュのファイル))

### save_model
学習した `keras.Model` を、推論できる形でディレクトリに保存する。`FeatureSpec` に `output_names` を入れ、`feature_spec.yaml` として一緒に保存する([モデルのディレクトリ](#モデルのディレクトリ))。

- `FeatureSpec` が固定されていない、モデルの入力の形が `FeatureSpec` と合わない、出力が5つでないときは、何も書かずに `ValueError` になる
- Keras 3 の `model.export` は出力の名前を `output_0`… にするので、保存には使わない

### evaluate
評価期間を読み、出走馬ごとの1〜5着の確率と、モデルの loss・指標を返す。データベースには書かない。

- 評価期間は、締めた年(`model.races.year_complete` が真の年)に限る。締めていない年が入っていれば `ValueError` になる
- `FeatureSpec` に `output_names` がなければ `ValueError` になる(`save_model` のあとの仕様、または `load_model_feature_spec` で読んだ仕様を渡す)

戻り値の1つ目(確率)は、1行が1頭の `pandas.DataFrame`。

| 列名 | 型 | 内容 |
|---|---|---|
| `racehorsekey` | `str` | 出走馬のキー |
| `first_prob`〜`fifth_prob` | `float` | 1着〜5着の確率 |

戻り値の2つ目(loss・指標)は、1行が1つの値の `pandas.DataFrame`。

| 列名 | 型 | 内容 |
|---|---|---|
| `output` | `str` | 出力の名前。合計は `total` |
| `metric` | `str` | 指標の名前(`loss`・`accuracy` など) |
| `value` | `float` | 値 |

### load_model_feature_spec と predict_finish_probabilities
推論する側は、モデルのディレクトリから `FeatureSpec` を読み、開催日の入力を作って確率を出す。jra-tools はモデル本体を読み込まないので、モデルは使う側が読む。

```python
import keras
from jra_tools.machine_learning import features

spec = features.load_model_feature_spec(model_dir)
model = keras.layers.TFSMLayer(model_dir, call_endpoint="serving_default")
rows = features.predict_finish_probabilities(spec, 20261206, model)
```

- `predict_finish_probabilities` の戻り値は、開催日の出走馬ごとに1つのタプル `(racehorsekey: str, 1着の確率: float, 2着の確率: float, 3着の確率: float)` のリスト。出走がなければ空のリスト
- `load_model_feature_spec` は、`feature_spec.yaml` とモデルの入力の形・出力の名前を照合し、合わなければ `ValueError` になる
- 開催日の入力を読むときも、今のハッシュが `view_digest` と同じかを確かめる。入力のビューの定義が学習したときと違えば `ValueError` になる(推論は止まる)

## 関数が返すもの・書くもの
### TableDataset
`load_dataset` が返す dataclass。

| 属性 | 型 | 形 | 中身 |
|---|---|---|---|
| `x` | `numpy.ndarray`(`float64`) | `(レース数, max_horses, 次元)` | 入力。馬番 − 1 の位置に各馬を置き、存在しない馬番は0 |
| `labels` | `list[numpy.ndarray]`(`float64`。5つ) | 各 `(レース数, max_horses)` | 1着〜5着の正解の one-hot(1着→5着の順) |
| `racekeys` | `numpy.ndarray`(`object`。要素は `str`) | `(レース数,)` | 各レースのキー |

- 次元は、数値の列の数と、カテゴリの列ごとの(番号の数 + 1)の合計。固定した `FeatureSpec` の `size` で取れる。例: 枠は 8 + 1 = 9次元
- 次元の並びは、グループの順、グループの中は特徴量の順
- レースの並びは開催日・レースキーの順

`load_input` が返す `InputDataset` は、`labels` のない同じ形(`x`・`racekeys`)。

### モデルのディレクトリ
`save_model` が書く。推論する側は、このディレクトリから `FeatureSpec` を読み、同じ入力を作れる。

```
<model_dir>/
  saved_model.pb       TensorFlow の SavedModel
  variables/           重み
  assets/
  fingerprint.pb
  feature_spec.yaml    固定した特徴量の仕様(output_names・学習期間を含む)
```

- SavedModel の `serving_default` のシグネチャは、入力1つ(`(None, max_horses, 次元)`)を受け取り、出力の名前→確率(`(None, max_horses)`)の辞書を返す
- `feature_spec.yaml` の `output_names` は、その辞書のキーを1着→5着の順に並べたもの

### キャッシュのファイル
`cache_dir` を渡したときに、関数がビューから読んだ結果を保存する Parquet ファイル。名前は `<仕様の名前>_<開始日>_<終了日>.parquet`。

- ファイルには、入力の作り方(`source`・`view_digest`・特徴量・カテゴリの対応)のハッシュ・期間・ラベルのビューの名前を入れる。今の `FeatureSpec` と違えば `ValueError` になる。仕様を変えたら、ファイルを消すか、`cache_dir` を替える
- `TableDataset` は毎回このファイルから作る
