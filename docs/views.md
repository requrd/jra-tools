# ビューの定義を DB に反映する関数
`jra_tools.views` の仕様。jra-tools を import する側が、何を用意し、どの関数をどう呼べば、DB がどうなるかを書く。関数ごとの引数の細かい説明は、docstring(README の「API リファレンス」)を参照。

## 概要
jra-tools は、ビュー・関数の定義(SQL)を持たない。使う側が定義のフォルダ(`views.yaml` と SQL のファイル)を自分のリポジトリに置き、自分の Python のコードから `apply_views` を呼ぶ。jra-tools の関数は、定義が前回の反映から変わっていれば、ビュー・関数を DB に作り直し、スキーマごとに読めるロールを付け、反映した定義のハッシュを DB に記録する。

| 使う側が用意するもの | 使う側が呼ぶ関数 | DB がどうなるか |
|---|---|---|
| 定義のフォルダ、`meta.view_version` | `load_view_set`・`apply_views` | ビュー・関数が定義のとおりになり、読み取り権限が付き、反映が記録される |
| 定義のフォルダ(試作用) | `load_view_set`・`replace_views` | ビュー・関数が定義のとおりになる。記録しない、権限を付けない |
| 定義のフォルダのテスト | `run_view_tests` | 何も変えない。失敗したテストを返す |
| 管理するスキーマの外のスキーマとロール | `grant_readers` | そのスキーマに、反映と同じ形で読み取り権限が付く |

```python
from sqlalchemy import create_engine
from jra_tools.views import ApplyOptions, apply_views, load_view_set, run_view_tests

engine = create_engine(url)
view_set = load_view_set("schemas")
apply_views(engine, view_set, ApplyOptions(label="sha-1a2b3c4"))   # 変わっていればTrue
failures = run_view_tests(engine, view_set)                        # 空ならすべて通った
```

## 準備
開発を始める前に、次のものを用意する。DB は、ビューが読む表とデータが入っていれば、スキーマ・ビューが空でもよい(ビュー・関数・管理するスキーマは jra-tools の関数が作る)。

| 用意するもの | 置く場所 | 具体的に |
|---|---|---|
| Python の環境 | 使う側の開発環境 | Python 3.13 以上に `pip install "jra-tools[postgres]"`(Postgres のドライバも入る) |
| DB | 使う側から接続できる場所 | PostgreSQL(17 で確かめている)。[DB に要るもの](#db-に要るもの)がある DB |
| DB のロール | DB | 管理するスキーマの持ち主(ビュー・関数を作り直し、権限を付け外すため)。スキーマがまだなければ、DB にスキーマを作る権限(`CREATE`)。`meta.view_version` を読み書きする権限 |
| 接続 | 使う側のコード | 使う側が SQLAlchemy の engine を作り、関数に渡す(`create_engine("postgresql+psycopg://<ロール>:<パスワード>@<ホスト>:5432/<DB名>")`) |
| 定義のフォルダ | 使う側のリポジトリ | `views.yaml` と SQL のファイル([定義のフォルダ](#定義のフォルダ)) |

sazanami では、DB は分析用の Postgres(home lab)で、定義のフォルダは sazanami-batch の `schemas/`、試作の定義のフォルダは jupyter の `schemas/`。

## DB に要るもの
| もの | 要る関数 | 具体的に |
|---|---|---|
| ビューが読む表 | すべての関数 | ビューの SQL が読む表(sazanami では `staging` の表)。jra-tools は作らない。表の列とビューの SQL が合わないと、反映はエラーになる |
| `meta.view_version` | `apply_views` | 反映した定義のハッシュを記録する表。jra-tools は作らないので、使う側が下の SQL で先に作る(`meta` スキーマも) |
| `readers` に書いたロール | `apply_views`・`grant_readers` | DB にないロールを書くと、反映はエラーになる |

```sql
create schema meta;
create table meta.view_version (
    digest text not null,
    applied_at timestamptz not null default now(),
    label text not null default ''
);
```

- `meta.view_version` がないと、`apply_views` は `ViewVersionTableMissing` のエラーになる
- `label` には、`ApplyOptions.label` に渡した文字列(反映したイメージのタグなど)が入る
- `replace_views` は `meta.view_version` を使わない。かわりに、管理するスキーマが DB にあることが要る(作らない)

## 定義のフォルダ
```
schemas/
  views.yaml               管理するスキーマ・関数のファイル・作る順のビューの一覧・読めるロール
  functions.sql            関数の定義(ファイルの名前は views.yaml に書く)
  <スキーマ>/<ビュー名>.sql  ビュー1つにつき1ファイル。SELECT文を1つ書く
  tests/<テスト名>.sql     テスト。行を返したら失敗(省略できる)
```

`views.yaml` に書く項目は次のとおり。

```yaml
schemas: [model, features]
functions: [functions.sql]   # 省略できる
views:                       # 作る順
  - model.races
  - model.entries
readers:                     # 省略できる
  model: [role_a]
  seeds: [role_a, role_b]
```

| 項目 | 内容 |
|---|---|
| `schemas` | 管理するスキーマ。反映すると、ここに書いたスキーマのビュー・関数が定義のとおりになる。定義にないビュー・関数は消える |
| `functions` | ビューより先に実行する関数の SQL のファイル。関数は `create or replace function` で書く |
| `views` | 作るビュー(`スキーマ.名前`)を、作る順に並べる。依存されるビューを先に書く |
| `readers` | スキーマごとに読めるロール([読み取り権限](#読み取り権限)) |

- ビューの SQL は SELECT 文を1つ書く。`create view` は jra-tools が付ける
- 管理するスキーマに、使う側の表(推論の結果など)を置いてもよい。jra-tools の関数は、表・マテリアライズドビュー・拡張機能のものに触らない

## 関数
### apply_views
`apply_views(engine, view_set, options=ApplyOptions())`。定義が前回の反映から変わっていれば反映し、`True` を返す。変わっていなければ何もせず、`False` を返す。

- 定義(`views.yaml`・関数・ビューの SQL)からハッシュを作り、`meta.view_version` の最後の記録と比べる。テストのファイルはハッシュに含めない
- 反映は1トランザクションで行う。途中でエラーになれば全体が戻り、DB は反映の前のまま残る
- 同時に呼んでも、1つずつ動く
- 読んでいる最中のクエリがあると、ビューを消すロックを待つ。待つ上限(既定10秒)を過ぎたら、間を置いてやり直す(既定5回)。`ApplyOptions` の `lock_timeout`・`retries`・`retry_wait` で替えられる

### replace_views
`replace_views(engine, view_set, options=ApplyOptions())`。`apply_views` と同じように反映するが、ハッシュを比べず毎回反映し、記録しない。試作のビュー(sandbox など)に使う。

- `meta` を読めないロールでも呼べる
- スキーマを作らない(管理するスキーマが DB にないとエラーになる)。読み取り権限を付けない
- 一覧にないビュー(手で作ったものも)は消える。表は残る

### run_view_tests
`run_view_tests(engine, view_set)`。定義のフォルダの `tests/` の SQL を実行し、行を返したテストを `TestFailure`(名前と行数)のリストで返す。すべて通れば空。ビューは反映してから呼ぶ。

### grant_readers
`grant_readers(conn, schema, readers)`。管理するスキーマの外のスキーマ(`apply_views` が管理しない参照データのスキーマなど)に、`readers` と同じ形で読み取り権限を付ける。

## 定義を変えたときの結果
`apply_views` を呼んだとき、定義の変え方ごとに DB は次のようになる。

| 定義の変え方 | 管理するスキーマのビュー・関数 | ほかのスキーマの、依存するビュー |
|---|---|---|
| ビューを足す、ビューの列を末尾に足す、ビューの中身を変える(列は同じ)、関数の中身を変える | その場で置き換わる | 残る |
| ビュー・関数を一覧から外す | 外したものが消える | 外したビューに依存するものは消え、名前が警告のログに出る |
| ビューの列を消す・改名する・型を変える、関数の戻り値の型を変える | すべて消して作り直す | 下の「作り直しのとき」 |
| `readers` を変える | 変わらない | 変わらない(権限を付け直す) |

作り直しのとき、ほかのスキーマの依存するビューは、反映するロールの権限で扱いが分かれる。

| 反映するロール | 結果 |
|---|---|
| そのスキーマの使用権があり、依存するビューの持ち主 | 依存するビューも消え、名前が警告のログに出る |
| そのスキーマの使用権がない | `permission denied for schema <スキーマ>` のエラーになり、全体が戻る。依存するビューの持ち主が、先にそのビューを消しておく |

次のときも、エラーになり全体が戻る。

- ビューの SQL と、それが読む表の列が合わない
- 関数を消すときに、表の列の既定値などがその関数を使っている(関数は CASCADE で消さない)
- `readers` に DB にないロールがある
- `readers` と `ApplyOptions.readers` の両方がある

スキーマは消さない。管理するスキーマにある表・マテリアライズドビュー・拡張機能のものは変わらない。

## 読み取り権限
`views.yaml` の `readers` に、スキーマごとに読めるロールを書く。

- `apply_views` は管理するスキーマごとに、書いたロールへ、スキーマの使用権とすべての表・ビューの SELECT を付ける。書いていないロール(PUBLIC を含む。持ち主は除く)からは、スキーマの使用権と表・ビューの権限を外す
- `readers` に書いていない管理するスキーマは、持ち主のほかは読めない
- `readers` はハッシュに入る。書き換えれば、次の `apply_views` で付け直す
- 管理するスキーマの外のスキーマも `readers` に書ける。そのスキーマには `apply_views` は付けないので、使う側が `grant_readers` で付ける
- `readers` を書かないときは、`ApplyOptions.readers` のロールをすべての管理するスキーマに付ける(外すことはしない)
- ビューは持ち主の権限で中の表を読む。あるスキーマを読めるロールは、そのスキーマのビューが読むほかのスキーマの行も、ビューを通して読める
