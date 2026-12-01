# ビューの定義をデータベースに反映する関数
`jra_tools.views` の仕様。jra-tools を import する側が、何を用意し、どの関数をどう呼べば、データベースがどうなるかを書く。

## 概要
jra-tools は、ビューの定義をデータベースに反映するためのツール(Python のライブラリ)。使う側は、ビュー・関数の定義(SQL)と読めるロールを定義のディレクトリに書き、jra-tools の関数を使ってデータベースに反映する。`apply_views` は、定義が前回の反映から変わっていればビュー・関数を作り直し、スキーマごとに読めるロールに権限を付け、反映した定義のハッシュを `meta.view_version` テーブルに記録する。

| 関数 | 引数 | 応答の型 | 内容 |
|---|---|---|---|
| `load_view_set` | `directory: str \| Path` | `ViewSet` | 定義のディレクトリを読む。データベースには接続しない |
| `apply_views` | `engine: sqlalchemy.Engine`、`view_set: ViewSet`、`options: ApplyOptions` | `bool` | 定義が変わっていれば反映し、`True` を返す。ビュー・関数が定義のとおりになり、読み取り権限が付き、`meta.view_version` に1行足される |
| `replace_views` | `engine: sqlalchemy.Engine`、`view_set: ViewSet`、`options: ApplyOptions` | `None` | 毎回反映する。記録しない、権限を付けない(試作のビュー向け) |
| `run_view_tests` | `engine: sqlalchemy.Engine`、`view_set: ViewSet` | `list[TestFailure]` | 定義のディレクトリのテストを実行し、失敗したテストを返す。データベースは変わらない |
| `grant_readers` | `conn: sqlalchemy.Connection`、`schema: str`、`readers: Sequence[str]` | `None` | 指定したスキーマに、`readers` と同じ形で読み取り権限を付ける |

```python
from sqlalchemy import create_engine
from jra_tools.views import ApplyOptions, apply_views, load_view_set, run_view_tests

engine = create_engine("postgresql+psycopg://<ロール>:<パスワード>@<ホスト>:5432/<データベース名>")
view_set = load_view_set("schemas")
applied = apply_views(engine, view_set, ApplyOptions(label="sha-1a2b3c4"))
failures = run_view_tests(engine, view_set)   # 空のリストならすべて通った
```

## 準備
開発を始める前に、次のものを用意する。データベースは、ビューが読むテーブルとデータが入っていれば、管理するスキーマ・ビューが空でもよい(ビュー・関数・管理するスキーマは `apply_views` が作る)。

| 用意するもの | 置く場所 | 具体的に |
|---|---|---|
| Python の環境 | 使う側の開発環境 | Python 3.13 以上に `pip install "jra-tools[postgres]"`(SQLAlchemy・psycopg も入る) |
| データベース | 使う側から接続できる場所 | RDB(今は PostgreSQL 17 で動かしている)。ビューが読むテーブルとデータがあり、[データベースに要るもの](#データベースに要るもの)を作ったデータベース。ビュー・関数は空でよい |
| データベースのロール | データベース | 管理するスキーマの持ち主(ビュー・関数を作り直し、権限を付け外すため)。スキーマがまだなければ、データベースの `CREATE` 権限。`meta.view_version` の SELECT・INSERT 権限 |
| 接続 | 使う側のコード | `sqlalchemy.Engine`。使う側が `sqlalchemy.create_engine` で作り、関数に渡す(環境変数は読まない) |
| 定義のディレクトリ | 使う側のリポジトリ | `views.yaml` と SQL ファイル([定義のディレクトリ](#定義のディレクトリ)) |

sazanami では、データベースは分析用の Postgres(home lab)で、定義のディレクトリは sazanami-batch の `schemas/`、試作の定義のディレクトリは jupyter の `schemas/`。

## データベースに要るもの
使う側は、関数を呼ぶ前に、次のテーブル・スキーマ・ロールをデータベースに作っておく。関数はどれも作らない(管理するスキーマは、`apply_views` がなければ作る)。

| 種類 | 名前 | 要る関数 | 作り方 |
|---|---|---|---|
| テーブル | 固定。`meta.view_version` | `apply_views` | [反映の記録のテーブル](#反映の記録のテーブル)の SQL で作る |
| テーブル | 任意。ビューの SQL が読むテーブル(sazanami では `staging` のテーブル) | `apply_views`・`replace_views` | 使う側が作り、データを入れる。列がビューの SQL と合わないと、反映は `DBAPIError` になる |
| スキーマ | 任意。`views.yaml` の `schemas` に書いた名前 | `replace_views` | `create schema <スキーマ名>`。`apply_views` はなければ作るので不要 |
| ロール | 任意。`views.yaml` の `readers` に書いた名前 | `apply_views`・`grant_readers` | `create role <ロール名>`。データベースにないと、反映は `ValueError` になる |

sazanami では、4つとも sazanami-batch(`meta.view_version`・`staging` のテーブル)と home-k3s-observability(ロール)が作っている。

### 反映の記録のテーブル
`apply_views` が反映のたびに1行を足すテーブル。名前は `meta.view_version` で固定。1行が1回の反映。

| 列名 | 型(PostgreSQL の場合) | NULL | 既定値 | 内容 |
|---|---|---|---|---|
| `digest` | `text` | 不可 | なし | 反映した定義のハッシュ(`ViewSet.digest`) |
| `applied_at` | `timestamptz` | 不可 | `now()` | 反映した時刻 |
| `label` | `text` | 不可 | `''` | `ApplyOptions.label` に渡した文字列 |

```sql
create schema meta;
create table meta.view_version (
    digest text not null,
    applied_at timestamptz not null default now(),
    label text not null default ''
);
```

- `apply_views` は、`applied_at` が最も新しい行の `digest` と今の定義のハッシュを比べ、同じなら何もしない
- テーブルがないと、`apply_views` は `ViewVersionTableMissing`(`RuntimeError` のサブクラス)になる。`replace_views` はこのテーブルを使わない

## 定義のディレクトリ
```
schemas/
  views.yaml                 管理するスキーマ・関数の SQL ファイル・作る順のビューの一覧・読めるロール
  functions.sql              関数の定義(ファイル名は views.yaml に書く)
  <スキーマ名>/<ビュー名>.sql  ビュー1つにつき1ファイル。SELECT 文を1つ書く
  tests/<テスト名>.sql       テスト。行を返したら失敗(省略できる)
```

```yaml
schemas: [model, features]
functions: [functions.sql]
views:
  - model.races
  - model.entries
readers:
  model: [role_a]
  seeds: [role_a, role_b]
```

| キー | 型 | 必須 | 内容 |
|---|---|---|---|
| `schemas` | 文字列のリスト | 必須 | 管理するスキーマ名。反映すると、ここに書いたスキーマのビュー・関数が定義のとおりになる。定義にないビュー・関数は消える |
| `functions` | 文字列のリスト | 任意 | ビューより先に実行する関数の SQL ファイルのパス(定義のディレクトリからの相対パス)。関数は `create or replace function` で書く |
| `views` | 文字列のリスト | 必須 | 作るビューの名前(`スキーマ名.ビュー名`)を、作る順に並べる。依存されるビューを先に書く。SQL ファイルは `<スキーマ名>/<ビュー名>.sql` |
| `readers` | スキーマ名→ロール名のリストの辞書 | 任意 | スキーマごとに読めるロール([読み取り権限](#読み取り権限)) |

- ビューの SQL ファイルには SELECT 文を1つ書く。`create view` は関数が付ける
- 管理するスキーマに、使う側のテーブル(推論の結果など)を置いてもよい。関数は、テーブル・マテリアライズドビュー・拡張機能のものに触らない

## 関数
エラーは、このページに書いた条件を満たさないときは `ValueError`(`meta.view_version` がないときは `ViewVersionTableMissing`)。データベースが返すエラー(SQL の誤り、権限がないなど)は `sqlalchemy.exc.DBAPIError` のまま出る。

### load_view_set
`load_view_set(directory: str | pathlib.Path) -> ViewSet`。定義のディレクトリを読み、`ViewSet`(定義一式。`schemas`・`views`・`tests`・`digest`(定義のハッシュ `str`)・`readers` を持つ dataclass)を返す。データベースには接続しない。

### apply_views
`apply_views(engine: sqlalchemy.Engine, view_set: ViewSet, options: ApplyOptions = ApplyOptions()) -> bool`。定義が前回の反映から変わっていれば反映し、`True` を返す。変わっていなければ何もせず、`False` を返す。

- `view_set.digest` と、`meta.view_version` の最後の行の `digest` を比べる。テストの SQL はハッシュに含めない
- 反映は1トランザクションで行う。途中でエラーになれば全体が戻り、データベースは反映の前のまま残る
- 同時に呼んでも、advisory lock で1つずつ動く
- 読んでいる最中のクエリがあると、ビューを消すロックを待つ。待つ上限を過ぎたら、間を置いてやり直す

`ApplyOptions` は次の属性を持つ dataclass。

| 属性 | 型 | 既定 | 内容 |
|---|---|---|---|
| `readers` | `tuple[str, ...]` | `()` | `views.yaml` に `readers` がないとき、すべての管理するスキーマに付けるロール。両方あれば `ValueError` |
| `label` | `str` | `""` | `meta.view_version.label` に入れる文字列(反映したイメージのタグなど) |
| `lock_timeout` | `str` | `"10s"` | ロックを待つ上限(PostgreSQL の `lock_timeout` の書式) |
| `retries` | `int` | `5` | 上限を過ぎたときにやり直す回数 |
| `retry_wait` | `float` | `5.0` | やり直すまでの秒数 |

### replace_views
`replace_views(engine: sqlalchemy.Engine, view_set: ViewSet, options: ApplyOptions = ApplyOptions()) -> None`。`apply_views` と同じように反映するが、ハッシュを比べず毎回反映し、記録しない。試作のビュー(sandbox など)に使う。

- `meta.view_version` を読めないロールでも呼べる
- スキーマを作らない(管理するスキーマがデータベースにないとエラーになる)。読み取り権限を付けない。`options` は `lock_timeout`・`retries`・`retry_wait` を使う
- 一覧にないビュー(手で作ったものも)は消える。テーブルは残る

### run_view_tests
`run_view_tests(engine: sqlalchemy.Engine, view_set: ViewSet) -> list[TestFailure]`。定義のディレクトリの `tests/` の SQL を実行し、行を返したテストを返す。すべて通れば空のリスト。ビューは反映してから呼ぶ。`TestFailure` は `name: str`(テストのファイル名から `.sql` を除いたもの)・`rows: int`(返した行数)を持つ dataclass。

### grant_readers
`grant_readers(conn: sqlalchemy.Connection, schema: str, readers: Sequence[str]) -> None`。指定したスキーマに、`readers` と同じ形で読み取り権限を付ける。管理するスキーマの外のスキーマ(`apply_views` が扱わない参照データのスキーマなど)に使う。トランザクションは使う側が持つ。

## 定義を変えたときの結果
`apply_views` を呼んだとき、定義の変え方ごとにデータベースは次のようになる。

| 定義の変え方 | 管理するスキーマのビュー・関数 | ほかのスキーマの、依存するビュー |
|---|---|---|
| ビューを足す、ビューの列を末尾に足す、ビューの中身を変える(列は同じ)、関数の中身を変える | その場で置き換わる | 残る |
| ビュー・関数を一覧から外す | 外したものが消える | 外したビューに依存するものは消え、名前が警告のログに出る |
| ビューの列を消す・改名する・型を変える、関数の戻り値の型を変える | すべて消して作り直す | 下の表 |
| `readers` を変える | 変わらない | 変わらない(権限を付け直す) |

作り直しのとき、ほかのスキーマの依存するビューは、反映するロールの権限で扱いが分かれる。

| 反映するロール | 結果 |
|---|---|
| そのスキーマの USAGE があり、依存するビューの持ち主 | 依存するビューも消え、名前が警告のログに出る |
| そのスキーマの USAGE がない | `permission denied for schema <スキーマ名>` の `DBAPIError` になり、全体が戻る。依存するビューの持ち主が、先にそのビューを消しておく |

次のときも、エラーになり全体が戻る。

- ビューの SQL と、それが読むテーブルの列が合わない(`DBAPIError`)
- 関数を消すときに、テーブルの列の既定値などがその関数を使っている(関数は CASCADE で消さない。`DBAPIError`)
- `readers` にデータベースにないロールがある(`ValueError`)
- `readers` と `ApplyOptions.readers` の両方がある(`ValueError`)

スキーマは消さない。管理するスキーマにあるテーブル・マテリアライズドビュー・拡張機能のものは変わらない。

## 読み取り権限
`views.yaml` の `readers` に、スキーマごとに読めるロールを書く。

- `apply_views` は管理するスキーマごとに、書いたロールへ、スキーマの USAGE とすべてのテーブル・ビューの SELECT を付ける。書いていないロール(PUBLIC を含む。持ち主は除く)からは、スキーマの USAGE とテーブル・ビューの権限を外す
- `readers` に書いていない管理するスキーマは、持ち主のほかは読めない
- `readers` はハッシュに入る。書き換えれば、次の `apply_views` で付け直す
- 管理するスキーマの外のスキーマも `readers` に書ける。そのスキーマには `apply_views` は付けないので、使う側が `grant_readers` で付ける
- `readers` を書かないときは、`ApplyOptions.readers` のロールをすべての管理するスキーマに付ける(外すことはしない)
- ビューは持ち主の権限で中のテーブルを読む。あるスキーマを読めるロールは、そのスキーマのビューが読むほかのスキーマの行も、ビューを通して読める
