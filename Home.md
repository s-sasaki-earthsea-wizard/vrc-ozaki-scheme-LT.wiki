# vrc-ozaki-scheme-LT 測定結果

GeForce RTX 5080 で、CUDA 13.4 の cuBLAS に入った **FP64 エミュレーション (Ozaki scheme)** が、
倍精度の行列積と偏微分方程式の計算をどれだけ速くするか、精度は保たれるかを測った記録。
比較対象は CUDA 12 (ネイティブ FP64)、同じ CUDA 13.4 でエミュレーションを切った場合、CPU (C++/Eigen と NumPy/OpenBLAS)。

成果は VRChat 物理学集会の LT で発表する予定。

## 要点

![DGEMM speedup relative to cpu-eigen](images/dgemm_speedup_vs_cpu.png)

| | 結果 |
|---|---|
| 行列積 (DGEMM, N=16000) | ネイティブ FP64 0.82 TFLOPS → Ozaki **15.6 TFLOPS (19.1 倍)** |
| CPU (C++/Eigen) との比較 | ネイティブ GPU は Eigen の **2.5 倍**どまり。Ozaki ありだと **48 倍** |
| 2D 熱方程式 (ADI, N=8192) | 1 ステップ 2.69 s → 0.17 s (**15.9 倍**)。Eigen 比 39 倍 |
| 2D 熱方程式 (ステンシル) | 全 GPU 条件で速度は同じ。**行列積でない FP64 計算は速くならない** |
| 精度 | Ozaki の誤差は 0.05〜1.9u。ネイティブ GPU (最大 86u)、Eigen (最大 25u)、OpenBLAS (最大 27u) のどれより小さい |
| 実際に動いたカーネル | エミュレーション時は常に **Ozaki-II** (INT8 Tensor Core)。Ozaki-I は一度も選ばれなかった |
| CUDA を上げただけの効果 | なし。CUDA 12.9 と 13.4 (エミュレーション off) は同じ速さ |
| ADI を三重対角ソルバで解くと | N = 8192 の 1 ステップは 15.7 ms。密行列の Ozaki (169.5 ms) より **10.8 倍速い** (FP64 のままなら 171 倍)。構造を使える問題では、構造を使うのが先 ([[ADIのソルバ比較]]) |
| cuSOLVER (LU など) | math mode を API で指定すると、LU (連立一次方程式) が N = 12000 で **4.9 倍**。Cholesky は 1.0〜1.1 倍。cuBLAS の環境変数では切り替わらない ([[cuSOLVER]]) |

u = 2⁻⁵³ (FP64 の単位丸め誤差)。誤差の定義は [[実験設計]] を参照。

## ページ

| ページ | 内容 |
|---|---|
| [[実験設計]] | 比較する条件、ワークロード、精度の測り方、実験環境、再現手順 |
| [[DGEMM]] | 行列積の速度と精度 |
| [[2D熱方程式]] | ADI (行列積で回る陰解法) とステンシル (負の対照) |
| [[入力の指数レンジ依存性]] | 行列要素の大きさのばらつき φ を変えたときの速度と精度 |
| [[カーネル解析]] | Nsight Systems で見た、実際に動いた cuBLAS カーネル |
| [[CPUベースライン]] | C++/Eigen と NumPy の実装、ハイブリッド CPU のスレッド掃引 |
| [[cuSOLVER]] | LU・Cholesky・QR・固有値のエミュレーション。切り替え方、実際に動いたカーネル、cuBLAS の SYRK / TRSM |
| [[ADIのソルバ比較]] | 同じ ADI を、三重対角ソルバ・密な LU・密な伝播行列で解いた比較。「三重対角ソルバで解けば?」への答え |
| [[制約と今後の課題]] | 測定の限界、注意点、次にやること |
| [[応用例の候補]] | リモートセンシング・測地・点群処理で尾崎スキームが効く問題の調査、OSS実装の隙間、検証案 |
| [[GROOPSの衛星重力場決定]] | 最初に試す応用の計画。問題の中身、BLAS が呼ばれる場所、転送を入れた見積もり、試す順番 (未測定) |
| [[中国剰余定理]] | Ozaki-II の「余りで計算して、あとで復元する」部分を、孫子算経の例題で 1 段ずつ解説 |

## データの出どころ

- コードと生データ: リポジトリの `results/` (サイズ掃引) と `results-phi/` (φ 掃引)
- この Wiki の数値は commit `3f68d05` (PR #2 `feature/cpp-eigen-benchmark`) 時点の JSON から生成した
- [[cuSOLVER]] の数値は commit `3ed6611`、[[ADIのソルバ比較]] の数値は commit `3d3ef83` (どちらも `feature/slides-draft`) の `results-cusolver/` と `results-adi/` から作った (2026-11-22、ドライバ 595.99.02)
- 各条件の詳細な表は `results/report.md`、カーネル集計は `results/nsys/kernels.md`
