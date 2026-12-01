# 学習・推論の入力を作る関数
`jra_tools.machine_learning.features` の仕様。jra-tools を import する側が、何を用意し、どの関数をどう呼べば、何が得られるかを書く。

## 概要
jra-tools は、学習と推論のためのツール(Python のライブラリ)。使う側は jra-tools の関数を使って、データベースのビューから学習データを作り、学習したモデルを保存し、学習結果(どのビューの定義・どの学習期間で学習したか)をモデルと一緒に記録する。推論する側は、保存したモデルのディレクトリから、学習のときと同じ手順で入力を作り、確率を出す。

| 関数 | 引数 | 応答の型 | 内容 |
|---|---|---|---|
| `load_feature_spec` | `path: str \| Path` | `FeatureSpec` | 特徴量の仕様の YAML ファイルを読む |
| `pin_spec` | `spec: FeatureSpec` | `FeatureSpec` | 仕様を固定する(入力のビューの定義のハッシュと、カテゴリの番号を入れる) |
| `load_dataset` | `spec: FeatureSpec`、`start: int`、`end: int`、`labels: str`、`cache_dir: str \| Path \| None` | `TableDataset` | 期間の学習データ(`numpy.ndarray`)を作る |
| `save_model` | `model: keras.Model`、`spec: FeatureSpec`、`model_dir: str \| Path` | `pathlib.Path` | モデルと固定した仕様をディレクトリに保存する。書いた `feature_spec.yaml` のパスを返す |
| `evaluate` | `spec: FeatureSpec`、`start: int`、`end: int`、`model: keras.Model`、`labels: str`、`cache_dir: str \| Path \| None` | `tuple[pandas.DataFrame, pandas.DataFrame]` | 評価期間の出走馬ごとの1〜5着の確率と、loss・指標 |
| `load_model_feature_spec` | `model_dir: str \| Path` | `FeatureSpec` | 保存したモデルのディレクトリから仕様を読む |
| `load_input` | `spec: FeatureSpec`、`ymd: int` | `InputDataset` | 開催日の推論の入力を作る |
| `predict_finish_probabilities` | `spec: FeatureSpec`、`ymd: int`、`model` | `list[tuple[str, float, float, float]]` | 開催日の出走馬ごとの1〜3着の確率 |

```python
from jra_tools.machine_learning import features

spec = features.pin_spec(features.load_feature_spec("spec.yaml"))
dataset = features.load_dataset(spec, 20180101, 20241231)
model.fit(dataset.x, dataset.labels)                  # 使う側のkeras.Model
features.save_model(model, spec, "models/sample")
```

## 準備
この関数は、[ビューの反映](views.md)でデータベースに作ったビュー(model・features)を読む。使う側は先にビューの反映を済ませ、次のものを用意する。jra-tools のインストールは README の[インストール](../README.md#インストール)を参照。

| 用意するもの | 置く場所 | 具体的に |
|---|---|---|
| データベース | 使う側から接続できる場所 | ビューの反映で、[データベースに要るもの](#データベースに要るもの)のビューを作り、データが入っているデータベース |
| データベースのロール | データベース | [データベースに要るもの](#データベースに要るもの)を読める(スキーマの USAGE とビュー・テーブルの SELECT がある)ロール。書く権限は要らない。権限は、ビューの反映で `views.yaml` の [`readers`](views.md#読み取り権限) に書いて付ける。`pin_spec` は、`model`・`features`・`sandbox` のうちデータベースにあるスキーマすべての USAGE が要る(引く先は引数 `category_sources` で絞れる) |
| 接続先 | 使う側のプロセスの環境変数 `DB` | SQLAlchemy の URL(`str`)。例: `postgresql+psycopg://<ロール>:<パスワード>@<ホスト>:5432/<データベース名>`。関数は呼ばれるたびにこの接続先を使う(使う側は engine を作らない) |
| 特徴量の仕様の YAML ファイル | 使う側のリポジトリ | [特徴量の仕様の YAML ファイル](#特徴量の仕様の-yaml-ファイル) |
| モデル | 使う側のコード | `keras.Model`([モデル](#モデル)) |

## データベースに要るもの
関数が読む4つのビュー。使う側は、この節の列を満たすビューの定義を定義のディレクトリに書き、ビューの反映でデータベースに作る(テーブルでもよい)。ここに書いた列のほかに列があってもよい。

| ビュー・テーブル | 名前 | 1行の単位 | 読む関数 |
|---|---|---|---|
| [入力のビュー](#入力のビュー) | 任意。特徴量の仕様の `source` に書く(例: `features.entries_v2`) | 出走馬 | すべての関数 |
| [ラベルのビュー](#ラベルのビュー) | 任意。関数の引数 `labels` で渡す(省略すると `features.labels_v2`) | 出走馬 | `load_dataset`・`evaluate` |
| [カテゴリの対応表](#カテゴリの対応表) | 固定。`model.code_categories`・`features.code_categories`・`sandbox.code_categories` のうち1つ以上(`pin_spec` の引数 `category_sources` で替えられる) | 項目とコードの組 | `pin_spec` |
| [レース](#レース) | 固定。`model.races` | レース | `evaluate` |

- 名前は `スキーマ名.ビュー名` の文字列。関数は名前を引用符で囲んで使うので、大文字・小文字もデータベースの名前と一致させる
- sazanami では、4つとも sazanami-batch の `schemas/` に定義があり、毎日のジョブが反映している

### 入力のビュー
特徴量を出走馬ごとに1行で返す。`(racekey, umaban)` が一意。

| 列名 | 型(PostgreSQL の場合) | NULL | 内容 |
|---|---|---|---|
| `racehorsekey` | `text` | 不可 | 出走馬のキー。ラベルのビューと結ぶ |
| `racekey` | `text` | 不可 | レースのキー |
| `race_date` | `date` | 不可 | 開催日。期間・開催日の絞り込みに使う |
| `umaban` | `integer` | 不可 | 馬番。1〜`max_horses` |
| 特徴量の列(数値) | `integer`・`double precision` など | 不可 | 仕様の `encode: number` の列 |
| 特徴量の列(コード) | `text` | 可 | 仕様の `encode: category` の列。NULL と、カテゴリの対応表にないコードは one-hot の最後の列(例外の列)になる |

```sql
-- 例: 出走馬のテーブル(entries)から、数値1列と枠番(コード)を出す
create view features.entries_sample as
select e.racehorsekey, e.racekey, e.race_date, e.umaban,
       coalesce(e.idm, 0) as idm,          -- 数値の列はNULLを埋める
       e.waku::text as wakuban             -- コードの列はtext。列名はカテゴリの対応表のitem
from model.entries e;
```

- 馬番が範囲外、同じレースに同じ馬番がある、数値の列に NULL があるときは、読み込みで `ValueError` になる
- ビューの定義を変えると、そのビューで固定した `FeatureSpec` は使えなくなる([pin_spec](#pin_spec))。特徴量を足すときは、版を上げた新しいビュー(`entries_v3` など)を作る

### ラベルのビュー
確定した着順を出走馬ごとに1行で返す。`racehorsekey` が一意。

| 列名 | 型(PostgreSQL の場合) | NULL | 内容 |
|---|---|---|---|
| `racehorsekey` | `text` | 不可 | 出走馬のキー(入力のビューと同じ値) |
| `finish_order` | `integer` | 可 | 着順。1〜5 のとき正解になる。それ以外・NULL(取消・除外など)はどの着順の正解にもならない |

```sql
create view features.labels_sample as
select r.racehorsekey, r.finish_order
from model.results r;
```

- 入力のビューの出走馬に、ラベルのビューの行がないと、読み込みで `ValueError` になる(成績がそろっていない日を学習・評価の期間に入れない)

### カテゴリの対応表
`encode: category` の列のコードを、one-hot の番号にする。`(item, code)` が一意。

| 列名 | 型(PostgreSQL の場合) | NULL | 内容 |
|---|---|---|---|
| `item` | `text` | 不可 | 項目名。入力のビューのコードの列名と同じ |
| `code` | `text` | 不可 | コード(入力のビューの値) |
| `category_no` | `integer` | 不可 | 番号。1から |

```sql
create view model.code_categories as
select 'wakuban'::text as item, n::text as code, n as category_no
from generate_series(1, 8) n;
```

- 3つの名前のうち、データベースにあるものを探す。項目名がどれにもないとき、2つ以上にあるときは、`pin_spec` で `ValueError` になる

### レース
締めた年(成績がそろい、学習・評価に使ってよい年)を判定する。レースごとに1行。

| 列名 | 型(PostgreSQL の場合) | NULL | 内容 |
|---|---|---|---|
| `race_date` | `date` | 不可 | 開催日 |
| `year_complete` | `boolean` | 不可 | その年を締めていれば真 |

- `evaluate` は、評価期間のレースに `year_complete` が偽のものがあれば `ValueError` になる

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
使う側は Keras でモデルを実装し、`save_model`・`evaluate`・`predict_finish_probabilities` に渡す。中の層の構造は自由。関数がモデルに求めるのは、次の入力・出力と、属性・メソッド。`keras.Input` と `keras.Model` で入力・出力をこのとおりに作り、compile すれば、すべて満たす。

### 入力と出力
| | 型 | 形 | 内容 |
|---|---|---|---|
| 入力(1つ) | `float32` のテンソル | `(None, max_horses, size)` | `TableDataset.x`。`max_horses`・`size` は固定した `FeatureSpec` の属性 |
| 出力(5つのリスト) | `float32` のテンソル | 各 `(None, max_horses)` | 順に1着・2着・3着・4着・5着の確率。各レースの馬番の位置で合計1(softmax)。学習の正解は `TableDataset.labels`(同じ順の5つ) |

### 属性・メソッド
| 名前 | 型 | 使う関数 | 値 |
|---|---|---|---|
| `input_shape` | `tuple[None, int, int]` | `save_model` | `(None, max_horses, size)`。`FeatureSpec` と照合する |
| `output_names` | `Sequence[str]`(5つ) | `save_model` | 出力の名前。5つとも違う名前で、1着→5着の順。`feature_spec.yaml` の `output_names` に書き込まれ、推論はこの名前で出力を引く |
| `__call__(x, training=False)` | `list[テンソル]`(5つ) | `save_model` | SavedModel を書くときに呼ぶ |
| `predict(x: numpy.ndarray, verbose=0)` | `dict[str, numpy.ndarray]` または `list[numpy.ndarray]` | `evaluate`・`predict_finish_probabilities` | 出力の名前→確率の辞書か、出力の順のリスト。各 `(レース数, max_horses)` |
| `evaluate(x, y: list[numpy.ndarray], verbose=0, return_dict=True)` | `dict[str, float]` | `evaluate` | compile 済みであること。キーは `<出力の名前>_<指標>`(例: `finish_1_loss`・`finish_1_accuracy`)と、合計の `loss` |

- `keras.Model` は5つすべてを持つ。出力の名前は、出力の最後の層の `name`(付けなければ Keras が `activation_4` などを付ける)
- 保存したディレクトリから読んだモデルは、`keras.Sequential([keras.layers.TFSMLayer(model_dir, call_endpoint="serving_default")])` で包むと `predict`(辞書を返す)を持つ。`predict_finish_probabilities` に渡せる。`evaluate` には渡せない(compile していない)

### 実装例
```python
import keras

def build_model(max_horses: int, size: int) -> keras.Model:
    inputs = keras.Input(shape=(max_horses, size))
    h = keras.layers.Conv1D(64, 1, activation="relu")(inputs)   # 馬番の位置ごとに同じ重みをかける
    outputs = [
        keras.layers.Activation("softmax", name=f"finish_{order}")(
            keras.layers.Flatten()(keras.layers.Conv1D(1, 1)(h))
        )
        for order in range(1, 6)                                # 1着→5着
    ]
    model = keras.Model(inputs, outputs)
    model.compile(loss="categorical_crossentropy", optimizer="sgd", metrics=["accuracy"] * 5)
    return model

spec = features.pin_spec(features.load_feature_spec("spec.yaml"))
dataset = features.load_dataset(spec, 20180101, 20241231)
model = build_model(spec.max_horses, spec.size)
model.fit(dataset.x, dataset.labels, epochs=10)
features.save_model(model, spec, "models/sample")   # model.output_names は finish_1〜finish_5
```

## 関数
期間・開催日は `YYYYMMDD` の `int`(例: `20241231`)で、期間は両端を含む。パスは `str` または `pathlib.Path`。このページに書いた条件を満たさないときのエラーは `ValueError`(ファイル・データベースの接続のエラーは、それぞれのライブラリの例外のまま出る)。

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
推論する側は、モデルのディレクトリから `FeatureSpec` を読み、開催日の入力を作って確率を出す。`load_model_feature_spec` はモデル本体を読み込まないので、モデルは使う側が読む。

```python
import keras
from jra_tools.machine_learning import features

spec = features.load_model_feature_spec(model_dir)
model = keras.Sequential([keras.layers.TFSMLayer(model_dir, call_endpoint="serving_default")])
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
