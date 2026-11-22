# cuSOLVER (LU・Cholesky・QR・固有値)

密な行列の LU 分解 (連立一次方程式)、Cholesky 分解、QR 分解、対称行列の固有値を、cuSOLVER の FP64 エミュレーションあり / なしで比べた記録。
10 月の時点では「cuSOLVER は Ozaki で速くならない」と書いていたが、それは切り替え方の誤りだった ([下記](#10-月の予備測定の訂正))。

## 要点

| | 結果 |
|---|---|
| 切り替え方 | cuBLAS の環境変数では切り替わらない。cuSOLVER のハンドルに `cusolverDnSetMathMode` で指定する |
| LU (連立一次方程式) | N = 12000 で 1.53 s → 0.31 s (**4.9 倍**)。N = 2048 でも 1.4 倍 |
| QR / 固有値 | 最大 2.0 倍 / 1.3 倍 (N = 8192、eager) |
| Cholesky | 1.0〜1.1 倍。時間の約 8 割を占める SYRK のカーネルが、FP64 のまま |
| 精度 | どのルーチンも GPU FP64 と同じ桁。QR はむしろ小さい |
| 実際に動いたカーネル | LU の更新の行列積が Ozaki-II (INT8 Tensor Core) になる (N = 8192) |

## 切り替え方

cuSOLVER は cuBLAS の環境変数 (`CUBLAS_EMULATE_DOUBLE_PRECISION` など) では切り替わらない。
cuSOLVER のドキュメント (13.5 版、2.1.10 Floating Point Emulation) に、次の一文がある。

> Please note that cuBLAS environment variables, enabling floating point emulated math, won't affect the cuSOLVERDn internal cuBLAS handles.

エミュレーションは cuSOLVER のハンドルごとに、API で有効にする。

```mermaid
flowchart LR
  env["環境変数<br>CUBLAS_EMULATE_DOUBLE_PRECISION=1"] --> user["利用者の cuBLAS ハンドル<br>(CuPy の a @ b)"]
  env -. 届かない .-> inner["cuSOLVER の中の cuBLAS ハンドル"]
  api["cusolverDnSetMathMode(handle,<br>CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH)"] --> inner
  user --> g1["DGEMM が Ozaki-II になる"]
  inner --> g2["LU の更新の GEMM が Ozaki-II になる"]
```

C から使う場合は、ハンドルを作ったあとに 2 行足す。

```c
cusolverDnSetMathMode(handle, CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH);
cusolverDnSetEmulationStrategy(handle, CUDA_EMULATION_STRATEGY_PERFORMANT);  /* or _EAGER */
```

CuPy 14.2.0 にはこの API のバインディングがない。
CuPy が内部で使う cuSOLVER のハンドルに、ctypes で直接設定すれば、`cupy.linalg` の関数がそのままエミュレーションを使う。

```python
import ctypes

import cupy as cp
from cupy.cuda import device

CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH = 4  # cusolver_common.h
CUDA_EMULATION_STRATEGY_PERFORMANT = 1      # library_types.h

lib = ctypes.CDLL("libcusolver.so.12")
handle = ctypes.c_void_p(device.get_cusolver_handle())
assert lib.cusolverDnSetMathMode(handle, CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH) == 0
assert lib.cusolverDnSetEmulationStrategy(handle, CUDA_EMULATION_STRATEGY_PERFORMANT) == 0

x = cp.linalg.solve(a, b)  # getrf + getrs, now with FP64 emulation
```

- CuPy の `solve` / `cholesky` / `qr` は旧来の API (`cusolverDnDgetrf`、`cusolverDnDpotrf`、`cusolverDnDgeqrf` + `cusolverDnDorgqr`) を、`eigh` は 64 bit 版の `cusolverDnXsyevd` を呼ぶ。
  math mode はどちらにも効いた
- 定数の値は、CUDA 13.4.2 イメージのヘッダ (`cusolver_common.h`、`library_types.h`) で確認した
- `libcusolver.so.12` は CuPy が読み込んだものと同じライブラリを開く必要がある。
  測定スクリプトは `/proc/self/maps` からパスを取っている

## 測定の設定

| 項目 | 内容 |
|---|---|
| GPU / ドライバ | GeForce RTX 5080 16 GB / **595.99.02** (ほかのページの結果は 590.48.01) |
| ライブラリ | CUDA 13.4.2、cuSOLVER 12.3.4 (`cusolverGetVersion` = 12304)、cuBLAS 13.8.0、CuPy 14.2.0 |
| 実行日 | 2026-11-22 |
| cuBLAS の環境変数 | `cuda13-native` (`CUBLAS_EMULATE_DOUBLE_PRECISION=0`)。同じベンチを `cuda13-emu` でも流した ([下記](#環境変数が届かないことの確認)) |

cuSOLVER の math mode は、同じプロセスの中で次の 4 つを切り替えた。

| モード | math mode | 戦略 |
|---|---|---|
| default | `CUSOLVER_DEFAULT_MATH` | - (GPU FP64) |
| performant | `CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH` | `performant` (得なときだけ使う) |
| eager | `CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH` | `eager` (使えるときはいつも使う) |
| default-again | `CUSOLVER_DEFAULT_MATH` | - (最後に戻せることの確認) |

| ルーチン | CuPy の関数 | cuSOLVER の関数 | 入力 |
|---|---|---|---|
| LU (solve) | `cupy.linalg.solve(A, b)` | `Dgetrf` + `Dgetrs` (右辺 1 本) | A |
| Cholesky | `cupy.linalg.cholesky(S)` | `Dpotrf` | S = AAᵀ + N I |
| QR | `cupy.linalg.qr(A)` | `Dgeqrf` + `Dorgqr` | A |
| 固有値 (eigh) | `cupy.linalg.eigh(H)` | `Xsyevd` (固有ベクトルも) | H = (A + Aᵀ) / 2 |
| GEMM (対照) | `A @ A` | (cuBLAS、CuPy のハンドル) | A |

- A は [[実験設計]] の DGEMM と同じ形の乱数行列 (φ = 0.5)。
  S は条件数の小さい正定値行列
- 時間は CUDA event で測り、1 回のウォームアップのあと、LU・Cholesky・GEMM は 5 回、QR・固有値は 3 回の中央値をとった
- QR と固有値は N ≤ 8192 だけ (時間とメモリの都合)
- 入力は NumPy で CPU 上に作るので、条件をまたいでビット単位で同じ

## 時間

| ルーチン | N | FP64 (default) [s] | performant [s] | eager [s] | 倍率 (速いほう) |
|---|---:|---:|---:|---:|---:|
| LU (solve) | 2048 | 0.0178 | 0.01238 | 0.01469 | 1.44x (performant) |
| LU (solve) | 4096 | 0.07963 | 0.03962 | 0.04582 | **2.01x** (performant) |
| LU (solve) | 8192 | 0.5075 | 0.1455 | 0.1489 | **3.49x** (performant) |
| LU (solve) | 12000 | 1.531 | 0.3101 | 0.3132 | **4.94x** (performant) |
| QR | 2048 | 0.06195 | 0.05553 | 0.08163 | 1.12x (performant) |
| QR | 4096 | 0.3153 | 0.2338 | 0.2514 | 1.35x (performant) |
| QR | 8192 | 2.109 | 1.362 | 1.072 | **1.97x** (eager) |
| 固有値 (eigh) | 2048 | 0.1166 | 0.1105 | 0.1049 | 1.11x (eager) |
| 固有値 (eigh) | 4096 | 0.6377 | 0.5739 | 0.5125 | 1.24x (eager) |
| 固有値 (eigh) | 8192 | 4.67 | 4.055 | 3.515 | 1.33x (eager) |
| Cholesky | 2048 | 0.009352 | 0.008457 | 0.01104 | 1.11x (performant) |
| Cholesky | 4096 | 0.04412 | 0.04032 | 0.04674 | 1.09x (performant) |
| Cholesky | 8192 | 0.2713 | 0.263 | 0.2703 | 1.03x (performant) |
| Cholesky | 12000 | 0.8135 | 0.7845 | 0.7841 | 1.04x (eager) |
| GEMM (対照) | 2048 | 0.02237 | 0.02237 | 0.02237 | 1.00x |
| GEMM (対照) | 4096 | 0.1689 | 0.1689 | 0.1689 | 1.00x |
| GEMM (対照) | 8192 | 1.348 | 1.348 | 1.348 | 1.00x |
| GEMM (対照) | 12000 | 4.242 | 4.243 | 4.243 | 1.00x |

### 読み取れること

- **LU は N が大きいほど効く** (1.44 → 4.94 倍)。
  いちばん時間のかかる「残りの行列の更新」が行列積だから ([下記](#実際に動いたカーネル-nsight-systems))
- この倍率は乱数の密行列での値で、行列の中身による。
  三重対角行列を密行列として getrf すると 1.06 倍 (N = 8192) で、行列積のほとんどが FP64 に戻っていた ([[ADIのソルバ比較]])
- QR と固有値は、N = 8192 で eager のほうが速い。
  performant は行列積の多くを GPU FP64 のまま残す
- Cholesky はほとんど変わらない。
  小さい N の eager は逆に遅くなる (N = 2048 で 0.85 倍)
- GEMM (対照) は 4 つのモードで同じ時間だった。
  cuSOLVER の math mode は、CuPy の cuBLAS ハンドルに影響しない
- 最後の default-again は最初の default と 0.67% 以内で一致し、繰り返しの相対標準偏差は最大 0.71% だった

## 精度

残差は、GPU の FP64 (cuBLAS は FP64 のまま) で計算し、u = 2⁻⁵³ を単位にした。

- LU: 後退誤差 ‖b − Ax‖∞ / (‖A‖∞‖x‖∞ + ‖b‖∞)
- Cholesky: ‖LLᵀ − S‖F / ‖S‖F
- QR: ‖QR − A‖F / ‖A‖F と直交性 ‖QᵀQ − I‖F / √N
- 固有値: ‖HV − VΛ‖F / ‖H‖F と直交性 ‖VᵀV − I‖F / √N

| ルーチン | 指標 | N | FP64 (default) | performant | eager |
|---|---|---:|---:|---:|---:|
| LU (solve) | 後退誤差 / u | 2048 | 11.6 | 8.9 | 11.4 |
| LU (solve) | 後退誤差 / u | 4096 | 17.0 | 17.1 | 16.1 |
| LU (solve) | 後退誤差 / u | 8192 | 34.9 | 38.2 | 41.9 |
| LU (solve) | 後退誤差 / u | 12000 | 47.6 | 48.3 | 54.3 |
| Cholesky | ‖LLᵀ−S‖/‖S‖ / u | 2048 | 2.8 | 2.8 | 2.8 |
| Cholesky | ‖LLᵀ−S‖/‖S‖ / u | 4096 | 2.8 | 2.8 | 2.8 |
| Cholesky | ‖LLᵀ−S‖/‖S‖ / u | 8192 | 3.0 | 3.0 | 3.0 |
| Cholesky | ‖LLᵀ−S‖/‖S‖ / u | 12000 | 2.1 | 2.1 | 2.1 |
| QR | ‖QR−A‖/‖A‖ / u | 2048 | 23.5 | 16.4 | 10.4 |
| QR | ‖QR−A‖/‖A‖ / u | 4096 | 25.2 | 19.1 | 13.0 |
| QR | ‖QR−A‖/‖A‖ / u | 8192 | 32.5 | 22.9 | 17.2 |
| QR | ‖QᵀQ−I‖/√N / u | 2048 | 25.1 | 25.0 | 14.3 |
| QR | ‖QᵀQ−I‖/√N / u | 4096 | 31.5 | 31.5 | 19.2 |
| QR | ‖QᵀQ−I‖/√N / u | 8192 | 38.2 | 38.2 | 26.2 |
| 固有値 (eigh) | ‖HV−VΛ‖/‖H‖ / u | 2048 | 41.5 | 41.0 | 28.1 |
| 固有値 (eigh) | ‖HV−VΛ‖/‖H‖ / u | 4096 | 41.7 | 44.4 | 43.0 |
| 固有値 (eigh) | ‖HV−VΛ‖/‖H‖ / u | 8192 | 63.9 | 66.1 | 65.0 |
| 固有値 (eigh) | ‖VᵀV−I‖/√N / u | 2048 | 50.8 | 50.2 | 38.9 |
| 固有値 (eigh) | ‖VᵀV−I‖/√N / u | 4096 | 57.8 | 58.3 | 56.9 |
| 固有値 (eigh) | ‖VᵀV−I‖/√N / u | 8192 | 81.5 | 82.3 | 81.5 |

### 読み取れること

- どのルーチンも、エミュレーションの誤差は GPU FP64 と同じ桁だった
- QR はエミュレーションのほうが小さい (N = 8192 の再構成で 32.5u → eager 17.2u)
- Cholesky は 3 つのモードで 3 桁まで同じ値。
  時間のほとんどが GPU FP64 のカーネルのままなことと合う
- 残差の計算そのものにも FP64 の丸め誤差が入るので、これより細かい差は見分けられない。
  入力も条件数の小さい行列だけ

## 環境変数が届かないことの確認

同じベンチを `cuda13-emu` (`CUBLAS_EMULATE_DOUBLE_PRECISION=1`、`performant`) でも流し、どちらも default のモードで比べた。

| ルーチン | N | cuda13-native [s] | cuda13-emu [s] | 比 |
|---|---:|---:|---:|---:|
| GEMM (対照) | 2048 | 0.02237 | 0.003028 | 7.39x |
| GEMM (対照) | 4096 | 0.1689 | 0.01446 | 11.68x |
| GEMM (対照) | 8192 | 1.348 | 0.07908 | 17.05x |
| GEMM (対照) | 12000 | 4.242 | 0.1952 | 21.73x |
| LU (solve) | 2048 | 0.0178 | 0.01778 | 1.00x |
| LU (solve) | 4096 | 0.07963 | 0.07962 | 1.00x |
| LU (solve) | 8192 | 0.5075 | 0.508 | 1.00x |
| LU (solve) | 12000 | 1.531 | 1.53 | 1.00x |
| Cholesky | 2048 | 0.009352 | 0.009336 | 1.00x |
| Cholesky | 4096 | 0.04412 | 0.04399 | 1.00x |
| Cholesky | 8192 | 0.2713 | 0.2716 | 1.00x |
| Cholesky | 12000 | 0.8135 | 0.8129 | 1.00x |
| QR | 2048 | 0.06195 | 0.06172 | 1.00x |
| QR | 4096 | 0.3153 | 0.3145 | 1.00x |
| QR | 8192 | 2.109 | 2.135 | 0.99x |
| 固有値 (eigh) | 2048 | 0.1166 | 0.1165 | 1.00x |
| 固有値 (eigh) | 4096 | 0.6377 | 0.6358 | 1.00x |
| 固有値 (eigh) | 8192 | 4.67 | 4.657 | 1.00x |

cuBLAS の環境変数は CuPy の GEMM を 7.4〜21.7 倍にするが、cuSOLVER のルーチンの時間は 0.99〜1.00 倍で変わらない。
10 月の予備測定が「速くならない」に見えたのは、このためだった。

## 実際に動いたカーネル (Nsight Systems)

N = 8192 で、ルーチンとモードの組ごとに 1 回の呼び出しを NVTX の範囲で囲み、`nsys stats --report nvtx_kern_sum` で集計した。
表の % は、その呼び出しの GPU カーネル時間に占める割合。

| 列 | カーネル名 (判定に使った部分) | 意味 |
|---|---|---|
| Ozaki-II | `oz2_` を含むもの、`nvjet_*_biu_mma` | Ozaki-II の前処理・復元と、INT8 Tensor Core の行列積 |
| emu の FP64 | `cublasLt_imma_emu::...d884gemm` | エミュレーションの経路が起動する FP64 の行列積 (下記) |
| FP64 GEMM / SYRK | `d884gemm` / `d884syrk` | GPU FP64 (DMMA) の行列積 / 対称な行列積 |
| TRSM | `trsm` を含むもの | 三角行列の求解 |
| その他 | 上のどれでもないもの | パネル分解、ピボット、ハウスホルダー変換、三重対角化など |

| 範囲 | カーネル時間 [ms] | Ozaki-II (oz2 + INT8) | emu の FP64 | FP64 GEMM | FP64 SYRK | TRSM | その他 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cholesky/default | 271.8 | 0% | 0% | 6% | 81% | 11% | 3% |
| cholesky/emu-eager | 269.5 | 8% | 0% | 0% | 78% | 11% | 3% |
| cholesky/emu-performant | 263.3 | 0% | 0% | 6% | 80% | 11% | 3% |
| eigh/default | 4658.0 | 0% | 0% | 47% | 0% | 0% | 53% |
| eigh/emu-eager | 3495.5 | 8% | 20% | 0% | 0% | 0% | 72% |
| eigh/emu-performant | 4042.1 | 3% | 14% | 21% | 0% | 0% | 61% |
| lu_solve/default | 507.7 | 0% | 0% | 89% | 0% | 2% | 9% |
| lu_solve/emu-eager | 147.1 | 42% | 0% | 0% | 0% | 9% | 49% |
| lu_solve/emu-performant | 145.1 | 29% | 0% | 13% | 0% | 9% | 49% |
| qr/default | 2111.5 | 0% | 0% | 96% | 0% | 0% | 4% |
| qr/emu-eager | 1061.5 | 68% | 12% | 0% | 0% | 0% | 20% |
| qr/emu-performant | 1362.0 | 13% | 0% | 75% | 0% | 0% | 13% |

### 読み取れること

- **LU**: GPU FP64 では時間の 89% が行列積 (449 ms)。
  performant では Ozaki-II 42 ms と GPU FP64 の行列積 19 ms になった。
  パネル分解のカーネルも `getrf_pivot` から `getf5_kernel` に替わり、その他は 48 ms → 71 ms に増えている。
  N = 8192 で速くなった分は、すべて行列積から来ている
- **LU の小さい N**: N = 2048 (performant) では Ozaki-II は時間の 8% だけで、69% が `getf5_kernel` だった ([CSV](https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/3ed6611a02449c8f965359f59d8326fe8f439a6b/results-cusolver/nsys/cusolver_n2048_nvtx_kern_sum.csv))。
  小さい N で速くなった分 (1.44 倍) は、Ozaki とアルゴリズムの変更の寄与を分けられない
- **Cholesky**: どのモードでも時間の 78〜81% が GPU FP64 の SYRK (`d884syrk`)。
  eager で Ozaki-II が出てくるのは 8% だけ。
  cuBLAS 単体の SYRK は一部が Ozaki-II になる ([下記](#cublas-の-level-3-n--8192)) のに、`potrf` の中では変わらない理由は確かめていない
- **QR**: performant では行列積の 75% が GPU FP64 のまま。
  eager にすると 68% が Ozaki-II になり、速さも 1.55 → 1.97 倍に上がる
- **固有値**: GPU FP64 で 53% が行列積以外 (三重対角化など)。
  ここは速くならないので、行列積を速くしても 1.3 倍で頭打ちになる

### `cublasLt_imma_emu::...d884gemm` について

名前に `imma` を含むが、中身は FP64 (DMMA) の行列積のカーネル。
引数に `const int *` が足されていて、[[カーネル解析]] の DGEMM でも、エミュレーションが使われた 10 ケースすべてで起動されていたが、時間は 0.3% 以下だった。
このことから、エミュレーションの精度が足りないときに GPU FP64 で計算し直す経路で、ふだんはすぐに終わるものと推定している (ドキュメントには書かれていない)。
cuSOLVER では、固有値の eager で 20%、QR の eager で 12% を占め、実際に計算していた。

なお [[カーネル解析]] の集計 (`summarize_nsys.py`) は、このカーネルを INT8 MMA に数えている。
DGEMM では時間の 0.3% 以下なので、そのページの結論は変わらない。

## cuBLAS の Level-3 (N = 8192)

ブロック分解の部品になる cuBLAS の演算を、環境変数の 3 条件で測った (CuPy の cuBLAS ハンドル)。
`gemm_rank<k>` は、N × k の行列 P で P Pᵀ を計算するもので、ブロック幅 k の「残りの行列の更新」にあたる。
Ozaki-II の割合は、nsys で見た GPU カーネル時間の割合。

| 演算 | GPU FP64 [s] | performant [s] | eager [s] | performant の倍率 | eager の倍率 | Ozaki-II の割合 (performant / eager) |
|---|---:|---:|---:|---:|---:|---:|
| `gemm` | 1.348 | 0.07878 | 0.07872 | 17.11x | 17.12x | 96% / 96% |
| `syrk` | 0.6912 | 0.242 | 0.2419 | 2.86x | 2.86x | 19% / 19% |
| `trsm` | 0.7359 | 0.1616 | 0.1484 | 4.55x | 4.96x | 37% / 47% |
| `gemm_rank128` | 0.02154 | 0.02151 | 0.008291 | 1.00x | 2.60x | 0% / 83% |
| `gemm_rank256` | 0.04265 | 0.04259 | 0.009159 | 1.00x | 4.66x | 0% / 86% |
| `gemm_rank512` | 0.08468 | 0.0112 | 0.01122 | 7.56x | 7.55x | 88% / 88% |
| `gemm_rank1024` | 0.1689 | 0.0158 | 0.01578 | 10.69x | 10.70x | 91% / 91% |
| `gemm_rank2048` | 0.3383 | 0.02468 | 0.02464 | 13.71x | 13.73x | 94% / 94% |

### 読み取れること

- **幅 k の行列積は、performant だと k ≤ 256 で GPU FP64 のまま** (1.00 倍、カーネルも 100% FP64)。
  k = 512 で 7.6 倍、2048 で 13.7 倍。
  eager なら k = 128 でも 2.6 倍、256 で 4.7 倍になる。
  自前でブロック分解を書くなら、ブロック幅 512 以上か eager が要る
- **SYRK は 2.9 倍だが、時間の 80% は GPU FP64 の SYRK カーネルのまま**。
  Ozaki-II になるのは 19% だけ。
  GPU FP64 の条件では SYRK のカーネル 1 本だったが、エミュレーションを入れると SYRK 4 本と Ozaki-II の行列積 6 本に分かれた。
  4 × 4 のブロックに分けて、対角の 4 個を SYRK、非対角の 6 個 (4 × 3 / 2) を行列積で計算していると推定している
- **TRSM は 4.55 倍 (performant)、4.96 倍 (eager)**。
  GPU FP64 でも TRSM の時間の 90% は内部の行列積で、そこが Ozaki-II になる

## 10 月の予備測定の訂正

- 2026-10-06 の予備測定 (N = 4096、リポジトリ外のスクリプト) では、cuBLAS の環境変数だけを切り替えて LU・Cholesky・QR・固有値を測り、時間が変わらないことから「cuSOLVER の中の行列積は Ozaki を通らない」と結論していた
- 実際は、cuBLAS の環境変数が cuSOLVER に届かないだけだった。
  math mode を API で指定すれば、LU は速くなる
- スライドの「速くならないもの」の表と「どんな計算に効く?」の表から cuSOLVER を外し、LU の結果のスライドを足した (commit `7cfd8ff`)

## 次にやるなら

| 内容 | 目的 |
|---|---|
| 自前のブロック Cholesky (更新を幅 512 以上の GEMM で書く、または eager) | `potrf` が速くならない原因が SYRK かを確かめ、Cholesky を速くする。N = 8192 で `potrf` の 2〜3 倍と見積もっている (未測定) |
| 悪条件の行列、φ の掃引 | 今回は条件数の小さい乱数行列だけ。精度の差が出る入力を探す |
| `cusolverDnSetFixedPointEmulationMantissaBitOffset` などの掃引 | cuSOLVER 側で、速度と精度のトレードオフを描く |
| 他のルーチン (`gesvd`、`syevdx`、64 bit 版の `Xgetrf` など) | どこまで効くかを広げる |

Cholesky の見積もりは次の考え方による。
更新を正方形の行列積で書くと計算量は SYRK の 2 倍 (約 N³/3 × 2) になるが、幅 512 の行列積は Ozaki-II で 7.6 倍速い。
パネル分解と TRSM (今の `potrf` で約 35 ms) が残っても、合計は 100 ms 前後になり、今の 263 ms (performant) の 2〜3 倍と見込んでいる。

## データの出どころ

- 表の数値は、commit `3ed6611` の [results-cusolver/report.md](https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/3ed6611a02449c8f965359f59d8326fe8f439a6b/results-cusolver/report.md) と同じ JSON (`results-cusolver/<condition>/cusolver.json`、`blas3.json`) から作った
- カーネルの表は [results-cusolver/nsys/](https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/tree/3ed6611a02449c8f965359f59d8326fe8f439a6b/results-cusolver/nsys) の `*_nvtx_kern_sum.csv`。
  `.nsys-rep` も置いてある
- コード: [src/benchmark_cusolver.py](https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/3ed6611a02449c8f965359f59d8326fe8f439a6b/src/benchmark_cusolver.py)、[src/benchmark_blas3.py](https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/3ed6611a02449c8f965359f59d8326fe8f439a6b/src/benchmark_blas3.py)、[src/report_cusolver.py](https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/3ed6611a02449c8f965359f59d8326fe8f439a6b/src/report_cusolver.py)、[run_cusolver_benchmarks.sh](https://github.com/s-sasaki-earthsea-wizard/vrc-ozaki-scheme-LT/blob/3ed6611a02449c8f965359f59d8326fe8f439a6b/run_cusolver_benchmarks.sh)
- 再現: `make build && make cusolver-bench` (15〜20 分)
- cuSOLVER のドキュメントは 2026-11-22 に 13.5 版を確認した。
  手元は CUDA 13.4.2 だが、API は実在し、動作した
