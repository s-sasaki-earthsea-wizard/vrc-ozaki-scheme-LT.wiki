# GROOPS の衛星重力場決定 (最初に試す応用)

[[応用例の候補]] に挙げた候補のうち、最初に実際の計算で試すものとして、GROOPS の衛星重力場決定を選んだ。
このページは計画である。
問題の中身、GROOPS のどこで BLAS が呼ばれるか、何が期待できて何が期待できないか、試す順番を書く。

**このページは 2026-11-30 時点の計画で、その時点では GROOPS をビルドしておらず、このページのための測定も 1 つも実行していない。**
[試す順番](#試す順番) だけは、2026-12-10 に改めた。
時間や倍率の見積もりは、GROOPS の手順書の設定と、このリポジトリの既存の測定から計算した値である。
GROOPS のコードと文書は commit [`9323549`][groops-tree] (2026-11-22、`main` の先頭) を読んだ。

## 要点

| | |
|---|---|
| 試すもの | GROOPS の GRACE の手順書の例 (月ごとの重力場、次数 60〜120)。正規方程式の組み立てを cuBLAS の FP64 エミュレーションで動かす |
| 選んだ理由 | FP64 が観測の精度から要る。重いのが分解ではなく行列積。Fortran の BLAS を直接呼ぶ。公開のシナリオがある。行列が 16 GB に収まる |
| 重い所 | アークごとの `N += AᵀA`。次数 120 で、最後の Cholesky の約 160 倍の演算量 (見積もり) |
| 見積もり (次数 120) | NVBLAS で差し替えるだけなら CPU の約 2 倍。行列を GPU に置いたままにすれば約 12 倍。どちらも未測定 |
| 弱い点 | 転送が支配的になりうる。対角ブロックの `dsyrk` は伸びが小さい (手元で 2.86 倍)。月次解の規模では、CPU でも蓄積の積は 8 分ほどで終わる (見積もり) |
| 最初の一歩 | GROOPS が実際に計算する行列で、積を測る ([試す順番](#試す順番)) |

## なぜ GROOPS から始めるか

[[応用例の候補]] の 3 つの基準 (FP64 が要る、大きな密行列の積や分解が支配的、構造を使うもっと良い解法がない) に照らした理由は、次の 6 つである。

1. **FP64 が、慣習ではなく観測の精度から要る。**
   観測の精度は衛星の速さに対して 11 桁あり、float32 では観測そのものを表せない ([FP64 が要る理由](#fp64-が要る理由))。
2. **重いのが分解ではなく行列積である。**
   手元でいちばん伸びたのは GEMM で、Cholesky はほとんど伸びなかった ([[cuSOLVER]])。
   GROOPS の時間の大半は、正規方程式に `AᵀA` を足す段にある ([行列の大きさ](#行列の大きさ))。
3. **Fortran の BLAS を直接呼ぶ。**
   `dgemm`、`dsyrk`、`dtrsm` を呼ぶのは [matrix.cpp][matrix-gemm] の 3 つの関数だけで、Fortran のシンボルをそのまま呼ぶ (コード検索で確かめた)。
   NVBLAS を `LD_PRELOAD` すれば、再ビルドなしで差し替えを試せる。
4. **公開のシナリオがある。**
   GRACE の重力場決定の設定とデータ一式が配布されている ([データとクレジット](#データとクレジット))。
5. **行列が 16 GB に収まる。**
   次数 120 の正規行列は 1.71 GB である。
6. **GPU の経路がまだない。**
   引用したコミットの 1,891 ファイルの名前に、cuda、gpu、opencl を含むものはない。
   issue を GPU、CUDA、NVBLAS で検索した結果は 0 件だった (2026-11-30、Discussions は検索していない)。

弱い点は [見込み](#見込み) にまとめた。

## 何を解いているか

GRACE と GRACE-FO は、同じ軌道を前後に並んで飛ぶ 2 機の衛星である。
観測は 2 種類ある。
1 つは 2 機の間の距離の変化率 (K-band の range rate)、もう 1 つは GPS から求めた各衛星の位置 (キネマティック軌道) である。

未知数は、地球の重力ポテンシャルを球面調和関数で展開したときの係数である。
次数 2 から L までを推定すると、未知数は (L+1)² − 4 個になる。
どの係数も軌道上のすべての観測に影響するので、観測を未知数で微分した行列 (計画行列 `A`) は密になる。

解き方は最小二乗法で、正規方程式を使う。
観測を 3 時間ごとの区間 (アーク) に分け、アークごとの計画行列 `Aᵢ` と観測 `lᵢ` から `N = Σ AᵢᵀAᵢ` と `n = Σ Aᵢᵀlᵢ` を足していき、最後に `N x = n` を解く。
次数 120 で 1 か月分の計画行列をすべて持つと 91 GB になるが、足していけば持つのは `N` の 1.71 GB で済む。

## GROOPS の処理の流れ

```mermaid
flowchart TD
    OBS["観測<br>range rate: 5 秒間隔<br>軌道: 60 秒間隔"]
    VAR["変分方程式<br>24 時間の力学軌道<br>状態遷移行列"]
    subgraph ARC["3 時間のアークごと (1 か月で約 240 回)"]
        DES["計画行列 A を作る<br>約 3,240 行 × n 列"]
        DEC["観測の相関を外す<br>共分散の Cholesky<br>dtrsm"]
        ACC["正規方程式に足す<br>N += AᵀA<br>対角ブロック: dsyrk<br>非対角ブロック: dgemm"]
        DES --> DEC --> ACC
    end
    ELI["日ごとのパラメータと<br>衛星の状態を消去<br>ブロック Cholesky"]
    SOL["解く<br>ブロック Cholesky"]
    OUT["球面調和係数<br>次数 2 〜 L"]
    OBS --> ARC
    VAR --> ARC
    ARC --> ELI --> SOL --> OUT
```

GRACE の手順書の例は、次の順に進む。

1. **観測の準備。**
   range rate を 5 秒間隔、キネマティック軌道を 60 秒間隔にそろえ、3 時間のアークに切る ([手順書 L80-L90][cookbook-arcs])。
2. **変分方程式。**
   24 時間のアークで力学軌道を積分し、状態遷移行列を作る ([手順書 L96-L104][cookbook-variational])。
3. **前処理 (`PreprocessingSst`)。**
   観測方程式を立てて最小二乗を解き、分散成分推定で観測の共分散関数とアークごとの重みを反復して決める ([手順書 L215-L221][cookbook-preprocessing])。
4. **正規方程式の組み立て (`NormalsBuildShortTimeStaticLongTime`)。**
   アークごとに `N += AᵀA` を足し、日ごとの重力場と衛星の状態を消去する ([手順書 L291-L307][cookbook-normals])。
5. **求解 (`NormalsSolverVCE`)。**
   正規方程式を足し合わせ、Cholesky 分解で解く ([手順書 L309-L320][cookbook-solve])。

手順書は、この例が運用の処理より少し簡略だと断っている ("a slightly simplified example as compared to the operational one"、[手順書 L7][cookbook-simplified])。
運用の ITSG-Grace2018 は、range rate が 5 秒間隔、キネマティック軌道が 5 分間隔で、日ごとの重力場の変動を次数 40 まで同時に推定している ([README][itsg-readme]、2026-11-30 に取得)。

## 行列の大きさ

手順書の設定から数えた 1 アークの大きさは、次のとおりである。
欠測がない場合の値で、実データで数えたものではない。

| 量 | 値 | 数え方 |
|---|---:|---|
| range rate の行 | 2,160 | 3 時間 ÷ 5 秒 |
| 軌道の行 | 1,080 | 2 機 × 3 成分 × (3 時間 ÷ 60 秒) |
| 1 アークの行 | 3,240 | 上の 2 つの和 ([コード][obs-rows] も同じ数え方をしている) |
| 1 か月のアーク | 240 | 1 日 8 アーク × 30 日 |
| 1 か月の行 | 777,600 | 3,240 × 240 |

次数ごとの大きさと演算量は、次のとおりである。

| 次数 L | 未知数 n | `N` (FP64) | 1 アークの `A` | 蓄積の演算量 (1 か月) | 最後の Cholesky の演算量 | 比 |
|---:|---:|---:|---:|---:|---:|---:|
| 60 | 3,717 | 0.11 GB | 0.10 GB | 1.1 × 10¹³ | 1.7 × 10¹⁰ | 約 630 倍 |
| 96 | 9,405 | 0.71 GB | 0.24 GB | 6.9 × 10¹³ | 2.8 × 10¹¹ | 約 250 倍 |
| 120 | 14,637 | 1.71 GB | 0.38 GB | 1.7 × 10¹⁴ | 1.0 × 10¹² | 約 160 倍 |
| 200 (参考) | 40,397 | 13.1 GB | 1.05 GB | 1.3 × 10¹⁵ | 2.2 × 10¹³ | 約 58 倍 |

- 蓄積の演算量は (行の数) × n²、Cholesky は n³ / 3 で数えた。
- 数えたのは重力場の係数だけで、日ごとのパラメータ、衛星の状態、前処理の反復は入れていない。
- 次数 60、96、120 は ITSG-Grace2018 の月次解の次数である ([README][itsg-readme])。
- 次数 200 は、GROOPS の文書が静的な重力場の例に挙げている次数である ([NormalsBuildShortTimeStaticLongTime の文書][doc-normalsbuild])。

重いのは分解ではなく組み立てである、という点は、GOCE 型の計算での報告と同じ向きである。
Lu et al. (2023) は、次数 240 (正規行列は 58,077 次) の試験で、組み立てが 108 コアで 27〜88 時間、ScaLAPACK の Cholesky が 100 コアで 0.16 時間だったと報告している。
これは GROOPS ではなく、著者らのプログラムでの値である。

## BLAS が呼ばれる場所

GROOPS の密行列の演算は、[matrix.cpp][matrix-gemm] の薄い関数から Fortran の BLAS と LAPACK を呼ぶ。

| GROOPS の関数 | 呼ぶルーチン | 場所 |
|---|---|---|
| `matMult` | `dgemm` (`C += c A B`) | [L852-L911][matrix-gemm] |
| `rankKUpdate` | `dsyrk` (`N += c AᵀA`) | [L921-L934][matrix-syrk] |
| `triangularSolve` | `dtrsm` | [L1495-L1510][matrix-trsm] |
| `cholesky` | `dpotrf` | [L1356-L1366][matrix-potrf] |

処理の段ごとに見ると、次のようになる。

| 段 | コード | 呼ぶルーチン | 手順書の設定での形 | 手元でいちばん近い測定 |
|---|---|---|---|---|
| 観測の相関を外す | [covarianceSst.cpp L143-L148][cov-decorrelate] | `dpotrf`、`dtrsm` | 三角行列は 2,160 次、右辺は 2,160 行 × n 列 | `TRSM` 4.6〜5.0 倍 (正方、N = 8192) |
| 蓄積、対角ブロック | [normalsShortTimeStaticLongTime.cpp L350-L354][acc-diag] | `dsyrk` | 出力 2048 × 2048、内側 約 3,240 | `SYRK` 2.86 倍 (N = 8192) |
| 蓄積、非対角ブロック | [同 L356-L366][acc-offdiag] | `dgemm` | 出力 2048 × 2048、内側 約 3,240 | `GEMM` 6.9 倍 (N = 2000)、11.4 倍 (N = 4000) |
| 日ごとのパラメータの消去 | [normalsBuildShortTimeStaticLongTime.cpp L178-L196][eliminate]、[matrixDistributed.cpp L451-L530][block-cholesky] | `dsyrk`、`dgemm`、`dtrsm`、ブロックごとの `dpotrf` | ブロック 2048 | 同上 |
| 求解 | [normalEquation.cpp L224-L249][solve]、[matrixDistributed.cpp L451-L530][block-cholesky] | 同上 | n 次 | 同上 |

読むときの注意が 4 つある。

- **1 回の積は小さい。**
  ブロックの既定値は 2048 である ([normalsBuildShortTimeStaticLongTime.cpp L124][block-default])。
  既定のブロックでは、蓄積の `dgemm` 1 回は、演算量で正方の N ≈ 2,400 の積に相当する。
  手元の倍率は N = 16000 で 19.1 倍だが、この大きさでは 7〜11 倍の側にある。
- **ブロックを大きくすると、`dsyrk` の割合が増える。**
  演算量に占める対角ブロックの割合は、ブロックの数のほぼ逆数になる。
  次数 120 では、既定のブロックで約 14%、1 ブロック (設定値 `0`) では 100% になる (重力場の係数が 2,048 ごとに分かれると置いた場合)。
  ブロックは、既定値の 1.5 倍を超える所だけが分割される ([normalsShortTimeStaticLongTime.cpp L200-L205][block-divide])。
- **GROOPS の Cholesky は、cuSOLVER の `potrf` とは別物である。**
  GROOPS は自前のブロック Cholesky を持ち、更新を `dsyrk` と `dgemm` で、ブロックごとの分解だけを `dpotrf` で行う。
  [[cuSOLVER]] の Cholesky の測定 (1.0〜1.1 倍) は、そのままは当てはまらない。
  ただし演算量は蓄積の 160 分の 1 (次数 120) なので、ここが速くなっても全体はほとんど変わらない。
- **蓄積の前に `dtrsm` がある。**
  共分散関数を与えると、アークごとの共分散行列を Cholesky 分解し、その三角行列で計画行列を解く。
  range rate の分だけを数えると、演算量は蓄積に対して次数 60 で約 4 割、次数 120 で約 1 割になる (2,160² × n と 3,240 × n² の比)。

## FP64 が要る理由

- **観測の精度。**
  手順書は、range rate の標準偏差を `1e-7` と置いている ([手順書 L254-L258][cookbook-sigma])。
  単位は書かれていないが、range rate なので m/s と読んだ。
  衛星の速さは、高度 490 km の円軌道と置くと約 7.6 km/s である。
  これは GM = 3.986 × 10¹⁴ m³/s² と地球の半径 6,378 km から計算した値で、高度は仮定である。
  比は約 1.3 × 10⁻¹¹ で、観測は衛星の速さに対して 11 桁の精度を持つ。
  float32 の約 7 桁では足りない。
- **高い次数の信号は、高度で小さくなる。**
  次数 l の信号は、高度で (R/r)^(l+1) 倍になる。
  同じ高度の仮定では、次数 120 で約 1.3 × 10⁻⁴ である。
  高い次数の係数ほど、計画行列の列が小さくなる。
- **正則化なしで解いている。**
  ITSG-Grace2018 の月次解は "without applying any regularization" で推定されている ([README][itsg-readme])。
  同じ README は、軌道の配置によっては高い次数が解けない月がある、とも書く ("in some rare months the orbit configuration doesn't allow to solve for high degrees (e.g. 2004-09)")。

正規行列の条件数は確かめていない。

### 正規方程式による条件数の二乗と、INT8 で買い戻す構図

古典的な数値線形代数では、最小二乗法で正規方程式 `AᵀA x = Aᵀl` を作るのは条件数が二乗（`κ(AᵀA) = κ(A)²`）になるため悪手とされ、Householder QR や SVD が勧められる。
しかし GPU の演算器から見ると、QR や SVD は列ごとの正規化・分岐・同期が多くて並列性を出しにくく、この問題では 1 か月分の計画行列（次数 120 で 91 GB）を一度に保持することも難しい。
アークごとに `N += AᵢᵀAᵢ` を足し込み、ピボット選択のいらない Cholesky 分解で解く正規方程式は、計算の大半を分岐のない行列積に集約できるため GPU と相性が良い。

同じ「正規方程式 + Cholesky」を GPU に載せる問題でも、InSAR の時系列逆解析（[MintPy PR #1490][mintpy-pr]、[TASTI 2026 ポスター][tasti-poster]、[先行 LT][insar-lt]）では計画行列が観測網の接続行列で素性が良く、条件数を二乗しても単精度（FP32、約 7 桁）の天井に届かないため、単精度のバッチ Cholesky でそのまま高速化できた。
一方、衛星重力場決定では観測の桁数や `(R/r)^(l+1)` の減衰に加えて条件数の二乗が重なるため FP32 では破綻するが、そこを「32 bit よりさらに狭い INT8 Tensor Core 上の厳密な剰余演算（[[中国剰余定理]]）で FP64 の桁数を買い戻す」という逆転の構図になっている。
GPU 向きの定式化を選んだことで失う有効桁数を、GPU の低精度演算器自身のエミュレーションで補う、という意味では一貫した路線にある。

## 見込み

### 入力にした手元の測定

どれも RTX 5080、CUDA 13.4.2 での値である。

| 量 | 値 | 出どころ |
|---|---|---|
| CPU の DGEMM (C++/Eigen、14 スレッド) | 0.32〜0.36 TFLOPS | [results/report.md][res-main] |
| GPU のネイティブ FP64 の DGEMM | 0.79〜0.82 TFLOPS | 同上 |
| エミュレーションの DGEMM | 5.5 TFLOPS (N = 2000)、9.0 (N = 4000)、13.4 (N = 8000)、15.6 (N = 16000) | 同上 |
| エミュレーションの SYRK (N = 8192) | 0.242 s (2.86 倍)。2.3 TFLOPS に相当 | [results-cusolver/report.md][res-cusolver] |
| エミュレーションの TRSM (N = 8192) | 0.162 s (4.55 倍) | 同上 |
| 出力 8192 × 8192、内側 k の GEMM | k ≤ 256 は 1.00 倍 (performant)、k = 512 は 7.56 倍、k = 2048 は 13.7 倍 | 同上 |
| PCIe の実効の帯域 | 5〜6 GB/s (x4 接続)。NVBLAS では N = 8000 で時間の約 7 割が転送 | [README][res-readme] |

### 転送を入れた見積もり

次数 120 で、1 アークを正規方程式に足す時間を見積もった。
**測定ではない。**

| 経路 | 1 アーク | 1 か月 (240 アーク) | CPU 比 |
|---|---:|---:|---:|
| CPU | 約 2.1 s | 約 8 分 | 1 |
| NVBLAS で差し替える (既定のブロック) | 約 1.0 s | 約 4 分 | 約 2 倍 |
| 行列を GPU に置いたままにする (GROOPS にはない経路) | 約 0.17 s | 約 40 秒 | 約 12 倍 |

置いた仮定は、次のとおりである。

- CPU は 0.33 TFLOPS で、対称性を使う (1 アークで 6.9 × 10¹¹ 演算)。
- NVBLAS は、呼び出しのたびに 2 つのオペランドと `C` を送り、`C` を戻す。
  GROOPS は `C` に足し込む形 (β = 1) で呼ぶので、`C` も送ると置いた。
  非対角ブロック 1 回で運ぶのは 173 MB で、5.5 GB/s なら 32 ms かかる。
  積そのものは約 6 TFLOPS と置くと 5 ms で、時間の約 9 割が転送になる。
  対角ブロックの `dsyrk` は 2.3 TFLOPS と置いた。
- GPU に置いたままにする経路は、`A` (0.38 GB) を 1 回送り、`N` を GPU に置き、全体を 1 回の `dgemm` で足す (1.4 × 10¹² 演算、13.4 TFLOPS)。

この見積もりが言っているのは、倍率を決めるのは積の速さではなく転送だ、ということである。
NVBLAS は「動くか」を確かめる手段で、効果を出すには行列を GPU に置いたままにする経路が要る。

### 弱い点

- **月次解の規模では、節約できる時間が小さい。**
  上の見積もりでは、CPU でも 1 か月分の蓄積の積は 8 分ほどである。
  効くのは次数が高い場合で、次数 200 では同じ数え方で 1 か月が約 64 分になる。
  そこでは `N` が 13.1 GB になり、16 GB の VRAM に載せにくい。
- **対角ブロックの `dsyrk` は伸びが小さい。**
  手元では 2.86 倍だった。
  `dgemm` に置き換える手と、CUDA 13.5 で変わる可能性は、[[応用例の候補]] に書いた。
- **内側次元が小さいと、エミュレーションはネイティブに戻る。**
  手元では、内側次元 256 以下で 1.00 倍だった (performant)。
  蓄積の形 (内側 約 3,240) はそれより大きいが、この形そのものは測っていない。
- **要素のスケール差でも、黙ってネイティブ FP64 に戻るおそれがある。**
  cuBLAS の固定小数点エミュレーションは、左の行列の行ごと・右の行列の列ごとにスケール因子を共有し、必要な仮数ビット数が上限を超えるとエラーを出さずにネイティブ FP64（`d884gemm`）へ切り替える ([cuBLAS 13.4.2 の文書][cublas-emu]、[[入力の指数レンジ依存性]])。
  アークごとの蓄積 `N += AᵀA` 単体では、左の `Aᵀ` の行も右の `A` の列も未知数に対応するため、次数による `(R/r)^(l+1)` の大きさの違い自体は行・列ごとのスケール因子に吸収され、同じ列のなかでの観測重みのばらつきや極域ギャップ・アーク固有パラメータのゼロ塊がスライス数やフォールバックに効く。
  一方、複数の次数が同じ 2,048 ブロックに入る後段の消去・求解（ブロック Cholesky の `dtrsm` や非対角更新の `dgemm`）では、内側次元に異なる次数の行が並ぶため、次数間の桁の違いがそのまま現れる（手元でも三重対角行列の密 `getrf` では約 8 割が `d884gemm` に戻った、[[ADIのソルバ比較]]）。
  NVBLAS を挟む段階 2 では、「NVBLAS が失敗して黙って CPU の `dgemm_` に戻る経路」と「GPU に届いたあと cuBLAS が黙ってネイティブ FP64 に戻る経路」の二段構えになるため、壁時計の時間と NVBLAS のログだけでなく、Nsight Systems で INT8 Tensor Core（`biu_mma`）と `d884gemm` の時間比率を確かめる必要がある ([[カーネル解析]])。
  実測でスライス数の増加やフォールバックが起きた場合は、積を取る前に `A` の各列を列ノルムに近い 2 のべき乗（`ldexp`）で割ってから正規方程式を組み、解いたあとに解と共分散へ戻す対角スケーリングが対策になる。
  2 のべき乗なら仮数部を 1 ビットも汚さずに指数部のばらつきだけを縮められる。
- **GROOPS は MPI で並列化されている。**
  アークのループは MPI のプロセスに配られる ([normalsBuildShortTimeStaticLongTime.cpp L147-L162][acc-loop])。
  1 枚の GPU を複数のプロセスで分け合う形になり、その扱いは検討していない。
- **前処理は反復する。**
  `PreprocessingSst` は、反復のたびに蓄積をやり直す ([preprocessingSst.cpp L373-L386][pre-loop])。
  反復の回数の既定値は最大 3 回である ([同 L222][pre-iter])。
  手順書の例での設定は確かめていない。

## 試す順番

2026-12-10 に、段階 0、1、4 のやり方と順番を改めた。
段階 0 と 1 の後は、**段階 4 を先に行い**、段階 2 と 3 はその後に回す。
番号は、ほかの文書から参照しているので変えていない。

| 段階 | やること | 分かること | GROOPS |
|---:|---|---|---|
| 0 | GROOPS が実際に計算する行列で、蓄積の積を測る | 実データでエミュレーションになるか。倍率。誤差 | 行列の書き出しに使う |
| 1 | GROOPS を CPU でビルドし、シナリオを次数 120 で流す | 段ごとの時間の内訳。基準になる解 | ビルドする |
| 2 (段階 4 の後) | 同じバイナリに NVBLAS を `LD_PRELOAD` する | 再ビルドなしで何倍になるか。転送の割合 | 同じバイナリ |
| 3 (段階 4 の後) | 蓄積だけを取り出し、行列を GPU に置いたまま測る | 転送を除いた上限 | 不要 |
| 4 (段階 1 の次) | 蓄積の積を自作の中継ライブラリで cuBLAS に回し、解を比べる | 係数の差が、形式誤差に対してどの大きさか | 段階 1 と同じバイナリ |

- **段階 0。**
  GROOPS が `dgemm_` と `dsyrk_` に渡す行列を、`LD_PRELOAD` の中継ライブラリで書き出し、それを使って測る。
  値の幅はエミュレーションのビット数に効き、合成した行列では、実データでどうなるかが分からないためである ([[入力の指数レンジ依存性]])。
- **段階 1。**
  必須の依存は Expat と LAPACK の実装で、Ubuntu では `g++ gfortran cmake libexpat1-dev libopenblas-dev` を入れて CMake でビルドする ([INSTALL.md L185-L211][install-ubuntu])。
  このリポジトリの `fortran` サービス (CUDA 13 + gfortran + OpenBLAS) に近い構成である。
  まず MPI なしの 1 プロセスで流す。
  次数は、公式の解が同梱されている中でいちばん高い 120 にする。
- **段階 2。**
  NVBLAS の設定は、Fortran の drop-in ([README][res-readme]) と同じである。
  NVBLAS は失敗しても `dgemm_` が黙って戻るので、実行のたびにログを確かめる。
  エミュレーションは `CUBLAS_EMULATE_DOUBLE_PRECISION` で切り替える。
- **段階 3。**
  アークの行列 `A` を合成するか、GROOPS から書き出して、CuPy で `N += AᵀA` を足す。
  `dsyrk` と `dgemm` の両方を測る。
- **段階 4。**
  NVBLAS は使わず、蓄積の `dgemm_` と `dsyrk_` だけを、自作の中継ライブラリから cuBLAS に回す。
  NVBLAS では、作業領域の大きさも、エミュレーションに使ったビット数も、設定や取得ができないためである。
  GROOPS は変えない。
  GROOPS は、解 (`outputfileSolution`) と標準偏差 (`outputfileSigmax`) を書き出す ([NormalsSolverVCE の文書][doc-solver])。
  CPU の解とエミュレーションの解の差を次数ごとにまとめ、標準偏差と比べる。

## 上流との関わり方

上流には何も投稿していない。

- GROOPS は GPLv3 である ([README L82-L85][groops-readme-license])。
- README は、機能を実装する前に Discussions で連絡するよう求めている。
  "If you want to provide a bug fix or implement a new features, please get in contact with us in the Discussions before you start coding." ([README L78-L80][groops-readme-contrib])
- GPLv3 のコードから cuBLAS を呼ぶ経路を上流が受け入れるかは、確かめていない。

順番としては、段階 0 から 3 の測定を先に出し、関心があるかを Discussions で尋ねるのがよいと考えている。

## データとクレジット

- **GROOPS。**
  README は、GROOPS で計算したデータを論文に使うか公開するときに、参照論文を引用するよう求めている ("If you use data sets computed with GROOPS in a publication or publish the data itself, please cite our reference paper"、[README L26-L31][groops-readme-cite])。
  参照論文は Mayer-Gürr et al. (2021) である。
- **シナリオ。**
  [scenarioGraceGravityfieldRecovery.zip][scenario] は 1.15 GB で、最終更新は 2026-02-11 である (2026-11-30 に HTTP ヘッダで確認、ダウンロードはしていない)。
  背景モデルは別に配布されている ([data][groops-data]、大きさは確かめていない)。
  **シナリオと背景モデルのライセンスと、求められている出典表記は確かめていない。**
  結果を公開する前に確かめる。
- **観測データ。**
  手順書は、GRACE L1B (JPL 2018、[doi:10.5067/GRJPL-L1B03](https://doi.org/10.5067/GRJPL-L1B03)) と GRACE-FO L1B (JPL 2019、[doi:10.5067/GFL1B-ASJ04](https://doi.org/10.5067/GFL1B-ASJ04)) を使うと書いている ([手順書 L31-L35][cookbook-data])。

## 確かめたことと、確かめていないこと

確かめたこと (2026-11-30)。

- GROOPS のコードと文書の引用は、commit `9323549` の該当行を読んだ。
- ITSG-Grace2018 の README、シナリオの URL と大きさは、その日に取得した。
- 手元の測定値は、リンク先のレポートの表から取った。
- 流れ図は、Mermaid 11 と headless Chrome で描画して目で確かめた。

確かめていないこと。

- GROOPS のビルドと実行。
  このページの時間と倍率は、すべて見積もりである。
- 実データでの 1 アークの行の数、手順書の例での前処理の反復の回数、運用での設定。
- 正規行列のブロックの実際の分かれ方。
  重力場の係数が 2,048 ごとに分かれると置いた。
- 正規行列の条件数。
- 実データの計画行列 `A` や正規行列 `N` の要素のばらつきで、スライス数の増加やネイティブ FP64 へのフォールバックが起きるかどうか。
- NVBLAS を通した `dsyrk_` と `dtrsm_` が、エミュレーションで動くかどうか。
- NVBLAS が β = 1 の呼び出しで `C` を送るかどうか。
- 衛星の高度 (490 km と置いた) と、range rate の標準偏差の単位。
- GRACE と GRACE-FO の一般的な説明 (2 機が前後に並んで飛ぶ、など) は、出典を引いていない。
- Lu et al. (2023) の数値は、[[応用例の候補]] を書いたときに本文で確かめた値をそのまま使った。

## 参考文献

- Mayer-Gürr, T., et al. (2021). GROOPS: A software toolkit for gravity field recovery and GNSS processing. *Computers & Geosciences*, 155, 104864. [doi:10.1016/j.cageo.2021.104864](https://doi.org/10.1016/j.cageo.2021.104864)
- Kvas, A., et al. (2019). ITSG-Grace2018: Overview and evaluation of a new GRACE-only gravity field time series. *Journal of Geophysical Research: Solid Earth*. [doi:10.1029/2019JB017415](https://doi.org/10.1029/2019JB017415)
- Kvas, A., Mayer-Gürr, T. (2019). GRACE gravity field recovery with background model uncertainties. *Journal of Geodesy*, 93, 2543–2552. [doi:10.1007/s00190-019-01314-1](https://doi.org/10.1007/s00190-019-01314-1)
- Lu, B., Luo, Z., Zhong, B., Zhou, H. (2023). *Frontiers in Earth Science*, 11. [doi:10.3389/feart.2023.1080879](https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2023.1080879/full)

[groops-tree]: https://github.com/groops-devs/groops/tree/93235495fcb972d85f27ddcfd3b0eec35e696598
[cookbook-simplified]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L7
[cookbook-data]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L31-L35
[cookbook-arcs]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L80-L90
[cookbook-variational]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L96-L104
[cookbook-preprocessing]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L215-L221
[cookbook-sigma]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L254-L258
[cookbook-normals]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L291-L307
[cookbook-solve]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/latex/cookbook.gravityFieldGrace.tex#L309-L320
[doc-normalsbuild]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/html/NormalsBuildShortTimeStaticLongTime.html
[doc-solver]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/docs/html/NormalsSolverVCE.html
[install-ubuntu]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/INSTALL.md?plain=1#L185-L211
[groops-readme-cite]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/README.md?plain=1#L26-L31
[groops-readme-contrib]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/README.md?plain=1#L78-L80
[groops-readme-license]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/README.md?plain=1#L82-L85
[matrix-gemm]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/base/matrix.cpp#L852-L911
[matrix-syrk]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/base/matrix.cpp#L921-L934
[matrix-potrf]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/base/matrix.cpp#L1356-L1366
[matrix-trsm]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/base/matrix.cpp#L1495-L1510
[cov-decorrelate]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/misc/observation/covarianceSst.cpp#L143-L148
[obs-rows]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/misc/observation/observationMiscSstVariational.cpp#L223-L240
[acc-diag]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/misc/normalsShortTimeStaticLongTime.cpp#L350-L354
[acc-offdiag]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/misc/normalsShortTimeStaticLongTime.cpp#L356-L366
[block-divide]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/misc/normalsShortTimeStaticLongTime.cpp#L200-L205
[block-default]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/programs/normals/normalsBuildShortTimeStaticLongTime.cpp#L124
[acc-loop]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/programs/normals/normalsBuildShortTimeStaticLongTime.cpp#L147-L162
[pre-iter]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/programs/preprocessing/preprocessingSst.cpp#L222
[pre-loop]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/programs/preprocessing/preprocessingSst.cpp#L373-L386
[eliminate]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/programs/normals/normalsBuildShortTimeStaticLongTime.cpp#L178-L196
[block-cholesky]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/parallel/matrixDistributed.cpp#L451-L530
[solve]: https://github.com/groops-devs/groops/blob/93235495fcb972d85f27ddcfd3b0eec35e696598/source/classes/normalEquation/normalEquation.cpp#L224-L249
[itsg-readme]: https://ftp.tugraz.at/pub/ITSG/GRACE/ITSG-Grace2018/monthly/README.txt
[scenario]: https://ftp.tugraz.at/pub/ITSG/groops/scenario/scenarioGraceGravityfieldRecovery.zip
[groops-data]: https://ftp.tugraz.at/pub/ITSG/groops/data/
[res-main]: https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/80d51e3fbde7f570b7621a0344a7678f54328d55/results/report.md
[res-cusolver]: https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/6da29a200d58d6eff65325cb22f042aa94071f17/results-cusolver/report.md
[res-readme]: https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/7bd627d80f994d4d8cc630b23c9de9698ac03db3/README.md?plain=1#L142-L166
[res-blas3]: https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/6da29a200d58d6eff65325cb22f042aa94071f17/src/benchmark_blas3.py#L30-L49
[mintpy-pr]: https://github.com/insarlab/MintPy/pull/1490
[tasti-poster]: https://github.com/s-sasaki-earthsea-wizard/tasti2026-poster/blob/20b1a09e38bdaf6cfda4e71fe683d7c3285b38cc/poster.tex
[insar-lt]: https://github.com/s-sasaki-earthsea-wizard/vrc-insar-batched-cholesky-LT/blob/0d86ebe679035df54dcf4ef8d5c776975a7116cb/slides-jp/index.html
[cublas-emu]: https://docs.nvidia.com/cuda/archive/13.4.2/cublas/index.html#floating-point-emulation
