# num-cpp

学習用のヘッダーオンリーC++数値計算ライブラリです。

C++と数値計算の基礎を学ぶために作っています。実際の開発ではEigenなどの既存ライブラリを使う前提で、内部の仕組みを理解することを目的としています。外部ライブラリに頼らず、数式との対応を意識して実装しています。

## 主な機能

### 基本データ構造

#### ベクトル（`num/core/vector.hpp`）

- ベクトル、ゼロベクトルの生成
- 基本演算（加減算、符号反転、スカラー乗除算）
- ベクトル演算（内積）
- L1ノルム、L2ノルム、無限大ノルム

#### 行列（`num/core/matrix.hpp`）

- 行列、ゼロ行列、単位行列、対角行列の生成（row-major）
- 基本演算（加減算、符号反転、スカラー乗除算）
- 行列演算（積、転置）
- 対称性の判定
- 誘導L1ノルム、誘導無限大ノルム、フロベニウスノルム

### 線形代数

#### LU分解（`num/linalg/lu.hpp`）

- Doolittle法による部分ピボット選択付きLU分解（`PA = LU`）
- LU分解を用いた連立一次方程式の求解、行列式、逆行列の計算

#### コレスキー分解（`num/linalg/cholesky.hpp`）

- コレスキー分解（`A = LLᵀ`）
- コレスキー分解を用いた連立一次方程式の求解、行列式、逆行列の計算

#### QR分解（`num/linalg/qr.hpp`）

- ハウスホルダー変換によるQR分解（`A = QR`）
- QR分解を用いた最小二乗解の計算

#### 固有値分解（`num/linalg/eigen.hpp`）

- 巡回ヤコビ法による固有値分解（`A = VΛVᵀ`）

#### 特異値分解（`num/linalg/svd.hpp`）

- 片側ヤコビ法による特異値分解（`A = UΣVᵀ`）
- 特異値分解を用いた最小二乗解、擬似逆行列、ランク、条件数の計算

### 統計

#### 記述統計（`num/stats/descriptive.hpp`）

- 算術平均
- 分散（分母は `n - 1`）、標準偏差
- 分位点（R の type 7）、中央値
- 共分散（分母は `n - 1`）、Pearsonの相関係数

#### 正規分布（`num/stats/normal.hpp`）

- 確率密度関数
- 累積分布関数（`std::erfc`）
- 分位点（二分法）

#### 二項分布（`num/stats/binomial.hpp`）

- 確率質量関数（対数で計算）
- 累積分布関数（確率質量の和）

#### ポアソン分布（`num/stats/poisson.hpp`）

- 確率質量関数（対数で計算）
- 累積分布関数（確率質量の和）

#### カイ二乗分布（`num/stats/chi_squared.hpp`）

- 確率密度関数（対数で計算）
- 累積分布関数（級数と修正Lentz法による連分数）
- 分位点（二分法）

#### t分布（`num/stats/student_t.hpp`）

- 確率密度関数（対数で計算）
- 累積分布関数（修正Lentz法による連分数）

## 制約事項

### ベクトル、行列

- 動的サイズの密ベクトル、密行列のみ
- 要素型は浮動小数点型のみ

### LU分解

- 正方行列のみ対応
- ピボットの絶対値が厳密に `0` の場合のみ特異と判定

### コレスキー分解

- 対称正定値行列のみ対応
- 対角要素の計算値が厳密に `0` 以下の場合のみ非正定値と判定

### QR分解

- `m >= n` の行列のみ対応
- `R` の対角要素が厳密に `0` の場合のみランク落ちと判定

### 固有値分解

- 対称行列のみ対応
- 対称性は許容誤差を設けずに厳密に判定

### 特異値分解

- ランク落ちはエラーにせず、`max(m, n)·ε·σ₁` 以下の特異値は `0` として扱う

## エラー処理

- 次元不一致など、APIの使用方法が誤っている場合は例外を投げる
- 入力データの性質や数値計算に起因する失敗が起きた場合は `std::expected<..., num::Error>` を返す
- `num::Error` のエラーメッセージは `num::error_message` で取得する

| `num::Error`            | 原因                              |
| ----------------------- | --------------------------------- |
| `non_finite_input`      | 入力の行列にNaNまたはInfを含む    |
| `singular_matrix`       | 特異行列                          |
| `non_positive_definite` | 非正定値行列                      |
| `rank_deficient`        | ランク落ち                        |
| `non_symmetric`         | 非対称行列                        |
| `no_convergence`        | 行列分解の反復計算が収束しない    |
| `zero_variance`         | 相関係数の計算で標本分散が0になる |

確率分布の計算で反復が収束しない場合は `NaN` を返す

## 動作環境

- C++23対応コンパイラ
- CMake 3.25以降

## 使い方

必要なモジュールを `target_link_libraries` でリンクします。

| ターゲット    | 機能                                                            | 依存        |
| :------------ | :-------------------------------------------------------------- | :---------- |
| `num::core`   | ベクトル、行列、エラー処理                                      | なし        |
| `num::linalg` | LU分解、コレスキー分解、QR分解、固有値分解、特異値分解          | `num::core` |
| `num::stats`  | 記述統計、正規分布、二項分布、ポアソン分布、カイ二乗分布、t分布 | `num::core` |

以下はLU分解による連立一次方程式の求解例です。

```cmake
include(FetchContent)
FetchContent_Declare(
        num-cpp
        GIT_REPOSITORY https://github.com/askerino/num-cpp.git
        GIT_TAG main
)
FetchContent_MakeAvailable(num-cpp)

target_link_libraries(app PRIVATE num::linalg)
```

```cpp
#include "num/linalg/lu.hpp"

#include <cstdio>
#include <print>

int main() {
    const num::Matrix<double> a{
        {2.0, 1.0, -1.0},
        {1.0, 3.0, 2.0},
        {3.0, -1.0, 1.0},
    };
    const num::Vector<double> b{8.0, 6.0, 5.0};

    const auto decomposition = num::linalg::lu_decompose(a);
    if (!decomposition) {
        std::println(stderr, "error: {}", num::error_message(decomposition.error()));
        return 1;
    }

    const auto x = num::linalg::lu_solve(*decomposition, b);

    std::println("x = {::.3f}", x);
}
```

実行すると以下の結果が得られます。

```text
x = [2.600, 1.800, -1.000]
```

詳しいサンプルコードは [`examples/solve_linear_system.cpp`][example] を参照してください。

最小二乗の例は [`examples/least_squares.cpp`][least-squares-example]、主成分分析の例は [`examples/pca.cpp`][pca-example] を参照してください。

[example]: https://github.com/askerino/num-cpp/blob/main/examples/solve_linear_system.cpp
[least-squares-example]: https://github.com/askerino/num-cpp/blob/main/examples/least_squares.cpp
[pca-example]: https://github.com/askerino/num-cpp/blob/main/examples/pca.cpp

## APIドキュメント

公開APIのドキュメントは、ヘッダーファイル内のDoxygenコメントとして記述しています。

オンライン版は<https://askerino.github.io/num-cpp/>で閲覧できます。

## 開発

### ディレクトリ構成

```text
.
├── .github/workflows/
├── cmake/
├── docs/
├── examples/
│   ├── CMakeLists.txt
│   ├── least_squares.cpp
│   ├── pca.cpp
│   └── solve_linear_system.cpp
├── libs/
│   ├── core/
│   │   ├── include/num/core/
│   │   └── CMakeLists.txt
│   ├── linalg/
│   │   ├── include/num/linalg/
│   │   └── CMakeLists.txt
│   └── stats/
│       ├── include/num/stats/
│       └── CMakeLists.txt
├── tests/
│   ├── core/
│   ├── linalg/
│   ├── stats/
│   ├── support/
│   └── CMakeLists.txt
└── CMakeLists.txt
```

### 必要なツール

- Git
- Ninja（任意、ビルド例で使用）
- カバレッジは使用するClangと同じバージョンの `llvm-profdata` と `llvm-cov` が必要
- フォーマットは `clang-format` 21、静的解析は `clang-tidy` 21が必要
- APIドキュメントの生成はDoxygen 1.9.5以降とGraphvizが必要

### ビルド

```bash
cmake -S . -B build/clang-debug -G Ninja \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Debug
cmake --build build/clang-debug
```

サンプルプログラムは `build/clang-debug/examples/` 以下に生成されます。

#### ビルドオプション

| オプション名            | 説明                                               | 初期値 |
| ----------------------- | -------------------------------------------------- | :----: |
| `NUM_BUILD_TESTS`       | テストをビルドする                                 | `ON`※  |
| `NUM_BUILD_EXAMPLES`    | サンプルをビルドする                               | `ON`※  |
| `NUM_ENABLE_SANITIZERS` | ASan + UBSanを有効にする（GCC、Clang、AppleClang） | `OFF`  |
| `NUM_ENABLE_COVERAGE`   | コードカバレッジ計測を有効にする（Clangのみ）      | `OFF`  |
| `NUM_BUILD_DOCS`        | APIドキュメントを生成する（Doxygen）               | `OFF`  |

※他のプロジェクトから `FetchContent` などで取り込んだ場合、初期値は `OFF` になります。

### テスト

ビルド完了後、次のコマンドで全テストを実行します。

```bash
ctest --test-dir build/clang-debug --output-on-failure
```

#### サニタイザー付きテスト

```bash
cmake -S . -B build/clang-sanitizers -G Ninja \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Debug \
    -DNUM_ENABLE_SANITIZERS=ON
cmake --build build/clang-sanitizers
ctest --test-dir build/clang-sanitizers --output-on-failure
```

#### カバレッジ

```bash
cmake -S . -B build/clang-coverage -G Ninja \
    -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Debug \
    -DNUM_ENABLE_COVERAGE=ON \
    -DNUM_BUILD_EXAMPLES=OFF
cmake --build build/clang-coverage --target coverage
```

サニタイザーとカバレッジは同時に有効にできません。

### フォーマット

`clang-format` 21を使用します。設定は [`.clang-format`][clang-format-config] を参照してください。

[clang-format-config]: https://github.com/askerino/num-cpp/blob/main/.clang-format

### 静的解析

`clang-tidy` 21を使用します。設定は [`.clang-tidy`][clang-tidy-config] と [`tests/.clang-tidy`][clang-tidy-tests-config] を参照してください。

[clang-tidy-config]: https://github.com/askerino/num-cpp/blob/main/.clang-tidy
[clang-tidy-tests-config]: https://github.com/askerino/num-cpp/blob/main/tests/.clang-tidy

### APIドキュメントの生成

```bash
cmake -S . -B build/docs \
    -DNUM_BUILD_TESTS=OFF \
    -DNUM_BUILD_EXAMPLES=OFF \
    -DNUM_BUILD_DOCS=ON
cmake --build build/docs --target docs
```

`build/docs/docs/html/index.html` をブラウザで開くと閲覧できます。
