# jra-tools

## 概要
sazanami-ai のデータ分析基盤で、学習・推論とビューの反映に使うライブラリ。次の3つの機能を持つ。

| 機能 | 内容 | 使うところ | ドキュメント |
|---|---|---|---|
| ビューの反映 | ビューの定義のディレクトリを読み、データベースに反映する | sazanami-batch・Jupyter | [docs/views.md](https://github.com/requrd/jra-tools/blob/master/docs/views.md) |
| 学習の入力とモデルの保存 | 反映した features のビューから学習・評価・推論の入力を作り、学習したモデルを、学習結果(ビューの定義・学習期間)と一緒にディレクトリに保存する | Jupyter・sazanami-batch | [docs/features.md](https://github.com/requrd/jra-tools/blob/master/docs/features.md) |
| JRDB の取り込みの補助 | 開催日程(Yahoo競馬)の照合、データベースに足りない開催日、開催データの読み込み | sazanami-batch | API リファレンス |

学習の入力を作る関数は、ビューの反映で作ったビュー(model・features)を読む。使う順は、ビューの反映 → 学習の入力とモデルの保存。

データ分析基盤の全体の構成(どのリポジトリが何を担うか、データがどう流れるか)は、home-k3s-observability の [`workloads/sazanami-db/README.md`](https://github.com/requrd/home-k3s-observability/blob/main/workloads/sazanami-db/README.md) を参照。使う側の手順は、学習・評価・本採用が jupyter の [`docs/training.md`](https://github.com/One-Stone/jupyter/blob/master/docs/training.md)、推論とビューの反映のコマンドが sazanami-batch の [`docs/commands.md`](https://github.com/One-Stone/sazanami-batch/blob/master/docs/commands.md) にある。

jra-tools が持たないものと、それを持つ場所は次のとおり。

| 持たないもの | 持つ場所 |
|---|---|
| ビューの定義(SQL) | sazanami-batch の `schemas/`(model・features など)、jupyter の `schemas/`(sandbox) |
| JRDB のコードの値と意味 | 分析用の Postgres の seeds と `code_categories`(定義は sazanami-batch) |
| モデルの構造と学習の手順 | jupyter の `model_creator.py` とノートブック。jra-tools は[モデルの仕様](https://github.com/requrd/jra-tools/blob/master/docs/features.md#モデル)(入力の形・出力の数と順・出力の名前)を求める |
| モデルを推論に読み込むこと | sazanami-batch(`TFSMLayer`) |
| データベースに書くこと | 推論の結果は sazanami-batch、試作の記録は jupyter の `lab.py` |
| 買い方・回収率の集計 | 使う側のビュー |

## ディレクトリ構成
| パス | 内容 |
|---|---|
| `src/jra_tools/machine_learning/` | 学習の入力とモデルのフォルダ([実装の構成](#実装の構成)) |
| `src/jra_tools/views/` | ビューの反映 |
| `src/jra_tools/database/` | JRDB の取り込みの補助(`jra_tools` 直下から import する) |
| `docs/` | 仕組みの仕様(`features.md`・`views.md`) |
| `tests/` | テスト。Postgres を使う結合テストを含む([テストの実行](#テストの実行)) |
| `.devcontainer/` | 開発環境 |
| `.github/workflows/ci.yml` | CI のテスト |
| `.github/workflows/publish.yml` | 公開。master への push で、`pyproject.toml` の版のタグがまだなければ PyPI に公開し、タグと GitHub Release を作る |

## 実装の構成
### machine_learning
クリーンアーキテクチャで分ける。依存は外から内へ(入口 → infrastructure・interface_adapter → usecase → entity)。

| 置き場所 | 役割 | 中身 |
|---|---|---|
| `features.py`(層の外) | 入口。使う側はここを使う | 接続・ファイル(infrastructure)を作り、読み手・置き場(interface_adapter)に渡し、手続き(usecase)を呼ぶ。組み立てに徹する |
| `entity/` | 決まり | 仕様(`feature_spec.py`)、カテゴリの決まり(`category.py`)、データセットの形(`dataset.py`)、入力・ラベルの列の定義(`input_view.py`)、期間(`period.py`)、馬券の組み合わせの番号 `Labelref`(`labelutil.py`) |
| `usecase/` | 手続きと、外とのつなぎ目 | 仕様の固定・読む・推論・評価(`view_dataset.py`)、テンソルへの組み立て(`frame_dataset.py`)、モデルのフォルダの読み書き(`model_spec.py`) |
| `interface_adapter/` | 外の形との変換 | Postgres の SQL(`view_gateway.py`)、pandas.DataFrame ⇔ Parquet(`frame_format.py`・`frame_store.py`)、仕様⇔YAML の辞書(`spec_format.py`) |
| `infrastructure/` | 外そのもの | 接続・トランザクション(`sql_session.py`)、ファイル(`files.py`)、SavedModel のフォルダ(`saved_model.py`) |

usecase は外のものを次の Protocol として扱う。テストではこれを偽物に替える。

| Protocol | 何を表すか | 実装 |
|---|---|---|
| `IViewReader`(`iview_reader.py`) | ビュー・`code_categories`・締めた年を読むもの | `PostgresViewReader` |
| `IFrameStore`(`iframe_store.py`) | ビューから読んだ pandas.DataFrame のキャッシュ(`cache_dir`) | `ParquetFrameStore` |
| `IModelFolder`(`imodel_folder.py`) | モデルのフォルダ | `SavedModelFolder` |
| `IFinishModel`・`IEvaluableModel`・`ITrainedModel`(`ifinish_model.py`) | 推論・評価・保存に渡すモデル | 使う側の Keras のモデル、`TFSMLayer` |

- 入力は、学習・評価・推論のどれも同じ仕様から同じ手順で作る(学習と推論で入力の作り方がずれない)。読むのは、仕様の `source` のビュー、ラベルのビュー、`code_categories`、締めた年。staging は読まない
- 0.6.0 まであった ORM のオブジェクトから作る経路(`InputCreator`・`LabelCreator`・`PayoutCreator`・`PredictFactory` など)、jrdb-model のテーブルから読む経路、onehot(`size`・`base`)、`.dump` の書き出しは削除した。2019年の1年分で、ORM の経路は 17.0秒・1,865MB、SQL の経路は 4.0秒・263MB(2026-10-27、分析用の MySQL)。JRDB のコードの値と解釈(`CategoryGetter`)は 0.7.2 で削除し、分析用の Postgres の seeds と `code_categories` へ移した

### views
定義を読む `view_set.py` と、反映する `apply.py` の2つのモジュールで、層に分けていない。sazanami-batch は `apply_views` を、jupyter は `features.apply_sandbox_views`(中で `replace_views`)を使う。

### database
機械学習と関係なく、sazanami-batch の取り込みが使う。`from jra_tools import ...` で使う。

| 名前 | 中身 |
|---|---|
| `annual_schedule`・`open_days`・`annual_kaisais`・`open_kaisais`(async) | Yahoo競馬の開催日・開催の一覧 |
| `missing_days`・`db_days` | データベースに登録済みの開催日と、足りない日 |
| `get_kaisais(start, end)` | jrdb-model の開催データを、紐づくテーブルごと読む |

## 開発環境
### インストール
Python 3.13 以上に入れる。

```
pip install "jra-tools[postgres]"   # 分析用のPostgresから読むとき(ドライバのpsycopgも入る)
pip install jra-tools               # JRDBの取り込みの補助を使うとき
```

開発では、VS Code の Dev Containers で開く(`.devcontainer/`。開いたときに `uv sync` で依存を入れる)。

### テストの実行
```
uv run pytest
```

- Postgres を使う結合テスト(`tests/views`・`tests/machine_learning/test_integration_features.py`・`tests/machine_learning/interface_adapter/test_integration_view_gateway.py`)は、環境変数 `TEST_POSTGRES`(例: `postgresql+psycopg://test_user:test_password@127.0.0.1:5432/test_database`)がなければ飛ばす
- 結合テストはスキーマ(model・features・meta・staging・sandbox)を消して作り直すので、使い捨ての Postgres を指す

### API リファレンス
関数ごとの引数・戻り値は、docstring から生成する(公開していない。手元で見る)。

```
uv run pdoc jra_tools.machine_learning.features jra_tools.views          # ブラウザで開く
uv run pdoc jra_tools.machine_learning.features jra_tools.views -o site  # HTMLに書き出す
```
