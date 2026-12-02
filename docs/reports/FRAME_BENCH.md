# フレームベンチ (`npm run bench:frame`)

光を動かす操作 1 フレームの GPU 時間 (段ごと) とメインスレッドの CPU 時間を、前面で動く Chrome で測るベンチ。
パイプライン見直し (フェーズ 0〜3) の物差しとして使う。目標は M4 Pro・2240×1200 (A 案・B 案の DPR 2) で
GPU 4 ms 以下、メインスレッド CPU 2 ms 以下。

## 使い方

```
npm run bench:frame                      # A/B × DPR 1/2、240 フレーム × 2 回 (約 1.5 分)
node packages/renderer/scripts/bench-frame.mjs --variants b --dprs 2 --runs 1
```

フェーズ 3-1 で足したモード (計測の合否には使わない):

```
node packages/renderer/scripts/bench-frame.mjs --screenshots <dir> [--screenshot-prefix after] [--repo-root <checkout>] [--dprs 2]
node packages/renderer/scripts/screenshot-diff.mjs <dir> --before before --after after
node packages/renderer/scripts/bench-frame.mjs --stress [--frames 20] [--repo-root <checkout>]
```

- `--screenshots`: A・B を固定の 4 つの光 (`low` / `high` / `diagonal` / `grazing`、`SCREENSHOT_LIGHTS`) で描き、ステージを PNG で保存する。
  `--repo-root` に別のチェックアウト (例: `git worktree add` した古いコミットに node_modules をリンクしたもの) を渡すと、そのデモを撮る。
  `screenshot-diff.mjs` は同名の 2 組を比べ、RGBA8 の段差の最大・平均・1/2/8 段超えの割合を出し、差を赤で示した `diff-*.png` を書く。
- `--stress`: 同じ 4 つの光で、光をわずかに揺らしながら `render()` を待たずに連続で投げ、GPU を飽和させた状態の段ごとの中央値を出す。
  操作中の計測は GPU が遊ぶ分だけクロックが下がり (下記)、段の値が水増しされるので、アルゴリズムの比較にはこちらを使う。

遅い GPU を模すオプション (フェーズ 3-2 で足し、動的品質の取りやめ後も残している):

- `--slowdown N` (1〜16): 遅い GPU を模す。ページが `UkiboriDom.debugSetGpuRepeat(N)` を呼び、毎フレームの shadow 段と composite の
  レンダーパスを N 回エンコードする (画素は同じ、これらの段の GPU 時間が N 倍)。height / normal (幾何のフレーム) は模さない。

オプション: `--frames N` (操作中の計測フレーム数、既定 240)、`--gpu-frames N` (GPU 単体、既定 120)、
`--warmup N` (既定 30)、`--runs N` (既定 2)、`--variants a,b`、`--dprs 1,2`、`--headless`、
`--no-trace` (メインスレッドのトレースを取らない)、`--keep-open`、`--out <dir>`。`CHROME_PATH` で Chrome を差し替えられる。

出力:

- stdout に Markdown の表と、1 行のマーカー `UKIBORI_FRAME_BENCH {...}` (条件ごとの中央値・p90 の要約 JSON)。失敗時は `UKIBORI_FRAME_BENCH_FAIL <理由>`。
- `packages/renderer/bench-results/frame-<時刻>.json` / `.md` と `frame-latest.json` / `.md` (全フレームから集計した完全な結果)。

## 何をしているか

1. デモを本番ビルド (`vite build`、React は production) して一時ディレクトリに出し、127.0.0.1 の空きポートで配信する
   (5173 の開発サーバーとは衝突しない)。COOP/COEP を付けて cross-origin isolated にし、`performance.now()` の分解能を 5 µs にする
   (付けないと 100 µs に丸められる。外れた場合は結果に警告が出る)。
2. 分離したプロファイルで Chrome を **ウィンドウ付き** で起動する (`--disable-background-timer-throttling`
   `--disable-renderer-backgrounding` `--disable-backgrounding-occluded-windows` 付きなので、ウィンドウが隠れても rAF は絞られない)。
   `--enable-webgpu-developer-features` で timestamp-query を丸めなしにする。ビューポートは 1280×800 CSS px に合わせる。
3. 条件ごとに `demo/roughs.html?v=a|b&bench=1&dpr=1|2` を開く。`?bench=1` のときだけ、ページは
   `gpuProfiling` を有効にし、待機中の光の周回を止め、`dpr` を強制し、`window.__ukiboriBench.layer` に `UkiboriDom` を出す。
   通常表示 (`bench` なし) の動作は変わらない。
4. 光は **ポインタ移動として** 動かす: ステージ内の楕円上を 1 周する `pointermove` を `window` に送る。
   ページ自身のハンドラー → React の state → `<Ukibori>` → `UkiboriDom.setLight` / `setLightPosition` → `scheduleRender` → `render()`
   という実際の経路をそのまま通る。`render()` の各呼び出しはインスタンスの `render` を包んで観測し、直後に `debugState()` を読む。
   - **操作中 (interactive)**: rAF ごとに 1 回動かす。GPU の処理は前のフレームと重なってよい (実際の操作と同じ)。
     この間だけ Chrome のトレース (`toplevel` カテゴリ) を取り、ページのレンダラーのメインスレッドが各 rAF 区間で忙しかった時間を出す。
   - **GPU 単体 (gpuOnly)**: 前のフレームの timestamp-query の結果が返ってから次を動かす (パイプラインの重なりなし)。
5. 条件の行列を `--runs` 回 (条件を交互に) 繰り返し、全フレームをまとめて中央値と p90 を出す。回ごとの中央値とばらつきも表にする。
   rAF 間隔の中央値が 17 ms を超えたら、ページが絞られているとして警告を出す。

### 指標

| 指標 | 意味 |
|---|---|
| rAF interval | 操作中の rAF 間隔。表示のリフレッシュ (この Mac は 120 Hz = 8.33 ms) で回っていれば絞られていない |
| effective fps | 操作中に GPU パイプラインが実際に描いたフレーム数 / 計測時間 |
| render() CPU | `UkiboriDom.render()` 1 回の時間 (`debugState().lastRenderPhases.totalMs`)。GPU で描いたフレームのみ |
| main-thread busy | トレースから求めた、rAF 区間ごとのレンダラーメインスレッドの稼働時間 (React・スタイル・レイアウト・ペイント・`render()` を含む) |
| GPU total | timestamp-query の段ごとの GPU 時間の合計 (`gpuTiming.totalGpuMs`)。アップロードのコピーは含まない |
| upload / submits | 1 フレームの `queue.writeBuffer` バイト数と `queue.submit` 回数 (`gpuFrame.frame.frame`) |

`render()` の内訳 (計測用の統計として追加。描画結果・既定値・公開 API の意味は変えていない):

| 列 | 出どころ |
|---|---|
| floor / DOM measure / region / scene build / overlay | `UkiboriDom.debugState().lastRenderPhases` (床の計測、登録要素の計測ループ、領域と光源位置の解決、`buildScene()`、GPU 描画後のキャンバス配置) |
| encode / fingerprint / diff / planning / finalize | `GpuScenePipelineFrameStats.hostPhases` (`encodeScene()`、`computeFrameKey()`、無効化判定と完全一致の比較、部分描画の計画、profiler の確定と timestamp の resolve) |
| upload | `frame.passDurations.upload` (SceneUploader の `writeBuffer`) |
| GPU commands | `frame.passDurations` の height〜presentation の合計 (各段の検証・bind group 作成・エンコード・submit) |

## フェーズ 0 時点の計測結果

- 2026-12-02、commit `afb2157` (作業ツリーの差分はこのベンチの追加のみ。レンダラーの計算は `afb2157` と同じ)
- Apple M4 Pro (Metal 3)、Chrome 158.0.8127.37、ウィンドウ付き、表示 120 Hz、ビューポート 1280×800 CSS px
- 240 フレーム (GPU 単体は 120 フレーム) × 2 回をまとめた値。セルは「中央値 / p90」。
- 「—」は、そのフレームで実行されなかった段 (光だけの変化では height と normal は保持され再計算されない)

#### Overview

| condition | render size | rAF interval ms | effective fps | render() CPU ms | main-thread busy ms/frame | GPU total ms (interactive) | GPU total ms (GPU only) | upload KB | submits |
|---|---|---|---|---|---|---|---|---|---|
| A · DPR 1 | 1120×600 | 8.34 / 8.84 | 111.5 | 7.22 / 7.78 | 7.47 / 8.23 | 2.58 / 3.42 | 5.13 / 5.97 | 2279.4 | 6 |
| A · DPR 2 | 2240×1200 | 8.33 / 8.68 | 112.5 | 7.28 / 7.77 | 7.53 / 8.25 | 5.32 / 5.66 | 7.61 / 9.81 | 2279.4 | 6 |
| B · DPR 1 | 1120×600 | 8.33 / 8.42 | 120.5 | 2.04 / 2.28 | 2.51 / 2.90 | 4.41 / 5.46 | 4.64 / 7.18 | 256.0 | 8 |
| B · DPR 2 | 2240×1200 | 8.34 / 16.68 | 94.1 | 4.16 / 4.38 | 4.56 / 6.16 | 10.09 / 10.39 | 10.07 / 10.22 | 786.3 | 8 |

#### Frame composition (interactive)

| condition | GPU frames / renders | executed stages (most common) | invalidation reasons | dispatches | upload KB median / p90 |
|---|---|---|---|---|---|
| A · DPR 1 | 446 / 446 | upload,shadow,reconstruction,lighting,presentation | light-direction | 5 | 2279.4 / 2279.4 |
| A · DPR 2 | 450 / 450 | upload,shadow,reconstruction,lighting,presentation | light-direction | 5 | 2279.4 / 2279.4 |
| B · DPR 1 | 482 / 482 | upload,shadow,reconstruction,lighting,presentation | light-direction,lighting-options | 8 | 256.0 / 256.0 |
| B · DPR 2 | 477 / 477 | upload,shadow,reconstruction,lighting,presentation | light-direction,lighting-options | 8 | 786.3 / 786.3 |

#### GPU time by stage (GPU only, ms, median / p90; — = stage not executed)

| condition | height | normal | shadow | reconstruction | lighting | presentation | total |
|---|---|---|---|---|---|---|---|
| A · DPR 1 | — / — | — / — | 3.31 / 4.06 | 1.12 / 1.12 | 0.29 / 0.37 | 0.41 / 0.43 | 5.13 / 5.97 |
| A · DPR 2 | — / — | — / — | 3.12 / 3.90 | 3.50 / 4.65 | 0.44 / 0.75 | 0.52 / 0.62 | 7.61 / 9.81 |
| B · DPR 1 | — / — | — / — | 0.84 / 1.68 | 0.51 / 1.12 | 0.20 / 0.37 | 2.86 / 4.24 | 4.64 / 7.18 |
| B · DPR 2 | — / — | — / — | 0.96 / 1.17 | 2.32 / 2.56 | 0.36 / 0.36 | 6.25 / 6.30 | 10.07 / 10.22 |

#### GPU time by stage (interactive, ms, median)

| condition | height | normal | shadow | reconstruction | lighting | presentation | total |
|---|---|---|---|---|---|---|---|
| A · DPR 1 | — | — | 1.72 | 0.48 | 0.13 | 0.18 | 2.58 |
| A · DPR 2 | — | — | 2.18 | 2.34 | 0.36 | 0.43 | 5.32 |
| B · DPR 1 | — | — | 0.63 | 0.47 | 0.16 | 3.00 | 4.41 |
| B · DPR 2 | — | — | 0.89 | 2.32 | 0.36 | 6.48 | 10.09 |

#### render() CPU breakdown (interactive, ms, median / p90)

| condition | floor | DOM measure | region | scene build | encode | fingerprint | diff | planning | upload | GPU commands | finalize | overlay | render() total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A · DPR 1 | 0.005 / 0.010 | 0.005 / 0.010 | 0.000 / 0.005 | 0.343 / 0.405 | 0.665 / 0.775 | 2.155 / 2.310 | 0.680 / 0.780 | 0.005 / 0.010 | 0.550 / 0.610 | 2.700 / 2.955 | 0.020 / 0.025 | 0.020 / 0.030 | 7.225 / 7.780 |
| A · DPR 2 | 0.005 / 0.005 | 0.005 / 0.010 | 0.000 / 0.005 | 0.335 / 0.375 | 0.635 / 0.750 | 2.180 / 2.320 | 0.730 / 0.820 | 0.005 / 0.010 | 0.552 / 0.620 | 2.725 / 2.975 | 0.020 / 0.025 | 0.020 / 0.030 | 7.280 / 7.770 |
| B · DPR 1 | 0.005 / 0.010 | 0.010 / 0.015 | 0.005 / 0.005 | 0.160 / 0.180 | 0.140 / 0.160 | 0.410 / 0.455 | 0.130 / 0.150 | 0.005 / 0.010 | 0.110 / 0.125 | 0.995 / 1.110 | 0.015 / 0.020 | 0.015 / 0.025 | 2.040 / 2.280 |
| B · DPR 2 | 0.005 / 0.005 | 0.010 / 0.010 | 0.000 / 0.005 | 0.330 / 0.375 | 0.320 / 0.350 | 0.990 / 1.035 | 0.305 / 0.330 | 0.005 / 0.010 | 0.250 / 0.265 | 1.870 / 1.970 | 0.020 / 0.030 | 0.020 / 0.030 | 4.165 / 4.385 |

#### Run-to-run spread (medians per run)

| condition | metric | run 1 | run 2 | spread |
|---|---|---|---|---|
| A · DPR 1 | GPU only total ms | 5.01 | 5.27 | 5.0% |
| A · DPR 1 | interactive GPU total ms | 2.60 | 2.55 | 1.7% |
| A · DPR 1 | render() CPU ms | 7.32 | 7.16 | 2.3% |
| A · DPR 1 | main-thread busy ms/frame | 7.58 | 7.41 | 2.2% |
| A · DPR 1 | effective fps | 107.57 | 115.50 | 7.1% |
| A · DPR 2 | GPU only total ms | 7.34 | 8.10 | 9.8% |
| A · DPR 2 | interactive GPU total ms | 5.31 | 5.32 | 0.1% |
| A · DPR 2 | render() CPU ms | 7.30 | 7.25 | 0.7% |
| A · DPR 2 | main-thread busy ms/frame | 7.55 | 7.51 | 0.4% |
| A · DPR 2 | effective fps | 109.91 | 115.00 | 4.5% |
| B · DPR 1 | GPU only total ms | 4.63 | 4.66 | 0.7% |
| B · DPR 1 | interactive GPU total ms | 3.98 | 4.53 | 12.9% |
| B · DPR 1 | render() CPU ms | 2.00 | 2.07 | 3.2% |
| B · DPR 1 | main-thread busy ms/frame | 2.48 | 2.54 | 2.3% |
| B · DPR 1 | effective fps | 120.50 | 120.50 | 0.0% |
| B · DPR 2 | GPU only total ms | 10.07 | 10.05 | 0.2% |
| B · DPR 2 | interactive GPU total ms | 10.09 | 10.09 | 0.0% |
| B · DPR 2 | render() CPU ms | 4.16 | 4.17 | 0.3% |
| B · DPR 2 | main-thread busy ms/frame | 4.56 | 4.57 | 0.2% |
| B · DPR 2 | effective fps | 94.09 | 94.20 | 0.1% |

No throttling warnings (rAF interval median ≤ 17 ms in every condition).

### 読み取れること (事実のみ)

- 4 条件とも rAF 間隔の中央値は 8.33〜8.34 ms で、絞られていない (B · DPR 2 の p90 16.68 ms は、GPU が 1 フレームに 10 ms かかりフレームを落としているため)。
- 光だけのフレームでも、毎フレーム upload → shadow → reconstruction → lighting → presentation が走り、A 案は約 2.2 MB、B 案は 256 KB (DPR 1) / 786 KB (DPR 2) を毎フレーム GPU に送っている。A 案のアップロード量は DPR によらず同じ。
- A 案の `render()` 約 7.2 ms のうち、fingerprint が約 2.2 ms、encode と diff が約 0.7 ms ずつ、GPU コマンド発行が約 2.7 ms、upload が約 0.55 ms。B 案 (DPR 2) は約 4.2 ms で、GPU コマンド発行が約 1.9 ms、fingerprint が約 1.0 ms。
- メインスレッドの稼働時間は `render()` より 0.25〜0.5 ms 多いだけで、`render()` 以外 (React など) の比重は小さい。
- GPU の重い段は、A 案 (DPR 2) が shadow と reconstruction (合わせて約 4.5〜6.6 ms)、B 案 (DPR 2) が presentation (仕上げ・発光・表示、約 6.3 ms)。
- A 案は「GPU 単体」の方が「操作中」より GPU 時間が長い (DPR 1 で 5.1 ms 対 2.6 ms)。GPU 単体では各フレームの間に GPU が数 ms 遊ぶため、
  クロックが下がっている可能性がある (未検証)。目標との比較には、実際の操作に近い「操作中」の値を主に使い、GPU 単体は段の比率を見るのに使う。

### 2 回のばらつき

回ごとの中央値の差は、CPU 時間とメインスレッドで 0.2〜3.2%、操作中の GPU 時間で 0〜12.9% (B · DPR 1 が最大)、
GPU 単体で 0.2〜9.8% (A · DPR 2 が最大)。上の「Run-to-run spread」表を参照。比較するときは同じ条件で 2 回以上流し、
ばらつきより大きい差だけを改善とみなす。

## フェーズ 1 後の計測結果

- 2026-12-02、commit `b9ff527` + 作業ツリー (フェーズ 1 の renderer 側 = 1 フレーム 1 submit・幾何だけで決まる GPU 結果の保持・`geometryGeneration` の近道、
  DOM・React 側 = 光などのフレーム値だけが変わったフレームでシーンを組み立て直さず近道に乗せる)
- 同じ機材・条件 (Apple M4 Pro、Chrome 158、ウィンドウ付き、120 Hz、1280×800 CSS px)。`npm run bench:frame` を 2 回 (各 240 フレーム × 2 回) 流した。
- 「Frame composition」表に `scene source / DOM scene reused` 列を足した (パイプラインの `sceneSource` と `lastRenderPhases.sceneReused` の最頻値)。
  4 条件とも全フレームが `frame-values` / `true` (操作中に `buildScene`・encode・fingerprint・全体 diff を一度も通っていない)。

#### 3 段比較 (操作中の中央値、ms)

「renderer 後」は直前のタスク (renderer 側だけ変更、DOM は通常経路) の値で、A·B の DPR 2 のみ計測されている。

| condition | 指標 | フェーズ 0 | renderer 後 | フェーズ 1 後 (1 回目) | フェーズ 1 後 (2 回目) |
|---|---|---|---|---|---|
| A · DPR 1 | render() CPU | 7.22 | — | 0.19 | 0.82 |
| A · DPR 1 | main-thread busy | 7.47 | — | 0.45 | 1.85 |
| A · DPR 1 | GPU total (interactive) | 2.58 | — | 2.04 | 2.25 |
| A · DPR 2 | render() CPU | 7.28 | 4.42 | 0.23 | 0.53 |
| A · DPR 2 | main-thread busy | 7.53 | — | 0.57 | 1.30 |
| A · DPR 2 | GPU total (interactive) | 5.32 | 5.22 | 5.22 | 5.24 |
| B · DPR 1 | render() CPU | 2.04 | — | 0.36 | 0.84 |
| B · DPR 1 | main-thread busy | 2.51 | — | 1.00 | 2.23 |
| B · DPR 1 | GPU total (interactive) | 4.41 | — | 1.93 | 2.32 |
| B · DPR 2 | render() CPU | 4.16 | 1.71 | 0.37 | 0.54 |
| B · DPR 2 | main-thread busy | 4.56 | — | 1.03 | 1.64 |
| B · DPR 2 | GPU total (interactive) | 10.09 | 5.06 | 5.06 | 5.13 |
| 全条件 | upload KB / submits | A 2279 / 6、B 256〜786 / 8 | — | A 0.0 / 1、B 4.6 / 1 | 同左 |

#### Overview (フェーズ 1 後、1 回目 / 2 回目。セルは中央値 / p90)

| condition | effective fps | render() CPU ms | main-thread busy ms/frame | GPU total ms (interactive) | GPU total ms (GPU only) |
|---|---|---|---|---|---|
| A · DPR 1 | 120.4 / 120.4 | 0.19/0.27 · 0.82/1.01 | 0.45/0.66 · 1.85/2.23 | 2.04/4.16 · 2.25/5.25 | 4.33/5.45 · 4.51/5.78 |
| A · DPR 2 | 120.5 / 120.3 | 0.23/0.60 · 0.53/0.85 | 0.57/1.48 · 1.30/1.88 | 5.22/5.41 · 5.24/5.42 | 5.97/7.59 · 5.64/7.08 |
| B · DPR 1 | 120.6 / 120.5 | 0.36/1.00 · 0.84/1.05 | 1.00/2.55 · 2.23/2.76 | 1.93/3.79 · 2.32/4.80 | 3.58/3.78 · 3.60/4.79 |
| B · DPR 2 | 120.5 / 120.5 | 0.37/0.77 · 0.54/0.92 | 1.03/2.26 · 1.64/2.43 | 5.06/5.24 · 5.13/5.62 | 6.02/7.56 · 5.43/7.07 |

#### render() CPU breakdown (フェーズ 1 後 2 回目、interactive、ms、median / p90)

| condition | floor | DOM measure | region | scene build | encode | fingerprint | diff | planning | upload | GPU commands | finalize | overlay | render() total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A · DPR 1 | 0.020 / 0.030 | 0.030 / 0.040 | 0.005 / 0.010 | 0.025 / 0.035 | 0.020 / 0.025 | 0.073 / 0.090 | 0.015 / 0.025 | 0.015 / 0.025 | 0.020 / 0.030 | 0.370 / 0.460 | 0.030 / 0.040 | 0.065 / 0.080 | 0.820 / 1.010 |
| A · DPR 2 | 0.015 / 0.020 | 0.020 / 0.035 | 0.005 / 0.005 | 0.015 / 0.025 | 0.015 / 0.020 | 0.045 / 0.075 | 0.010 / 0.020 | 0.010 / 0.020 | 0.015 / 0.025 | 0.235 / 0.395 | 0.020 / 0.035 | 0.045 / 0.075 | 0.528 / 0.850 |
| B · DPR 1 | 0.015 / 0.025 | 0.030 / 0.045 | 0.010 / 0.015 | 0.020 / 0.035 | 0.015 / 0.025 | 0.080 / 0.125 | 0.015 / 0.020 | 0.015 / 0.025 | 0.020 / 0.030 | 0.405 / 0.515 | 0.025 / 0.035 | 0.055 / 0.075 | 0.840 / 1.055 |
| B · DPR 2 | 0.010 / 0.015 | 0.020 / 0.040 | 0.005 / 0.010 | 0.015 / 0.025 | 0.010 / 0.020 | 0.045 / 0.080 | 0.010 / 0.020 | 0.015 / 0.025 | 0.010 / 0.025 | 0.265 / 0.460 | 0.015 / 0.030 | 0.040 / 0.065 | 0.540 / 0.920 |

(近道のフレームでは scene build = 前回のシーンのフレーム値の差し替え、encode = ヘッダーのフレーム値の書き直し、fingerprint = フレームキーの計算、diff = ヘッダーの比較。)

### 読み取れること (事実のみ)

- 4 条件とも操作中の全フレームが近道 (`sceneSource: "frame-values"`) を通り、アップロードは A 案 0 KB (ヘッダーのフレーム値だけ。表示上 0.0)、B 案 4.6 KB、submit は 1 回。
- `render()` の中央値は 0.19〜0.84 ms で、目安 (1 ms 以下) に入っている。メインスレッドの稼働時間は 0.45〜2.23 ms で、B · DPR 1 の 2 回目 (2.23 ms) だけ目安 (2 ms) を超えた。
- 2 回のベンチで CPU 時間が約 2〜4 倍違う (1 回目の各 run 内でも 0.2 ms 台と 0.5〜0.9 ms 台に分かれる)。GPU 時間と rAF 間隔は変わらないので、
  負荷が軽くなった CPU のクロックや効率コアへの割り当ての違いと考えられる (未検証)。どちらの回でも内訳の比率は同じで、`render()` の約半分は GPU コマンド発行。
- メインスレッドの稼働時間は `render()` の約 2〜3 倍になった (フェーズ 0 では `render()` + 0.25〜0.5 ms)。`render()` が小さくなり、React の再レンダーやスタイル・ペイントなど
  `render()` 以外の比重が相対的に見えるようになった。
- GPU 時間は DOM 側の変更では変わらない (A · DPR 2 で 5.2 ms、B · DPR 2 で 5.1 ms)。フェーズ 1 の GPU 目標 (4 ms) との差はフェーズ 2・3 の対象。

## フェーズ 2-2 後の計測結果

- 2026-12-02、commit `c1bf221` + 作業ツリー (フェーズ 2-2 = 照明・AO の適用・AA・発光の合成・ブルーム縦・床の影・表示を `CompositePass` の
  フラグメントパスに統合)。同じ機材・条件 (Apple M4 Pro、Chrome 158、ウィンドウ付き、120 Hz、1280×800 CSS px)、`npm run bench:frame` (240 フレーム × 2 回)。
- **段の区切りが変わった**: GPU timestamp の `lighting` と `presentation` は `composite` 1 段にまとめた (`lighting` は
  デバッグ用の照明 compute パス `debugLightingOutputs` を使ったときだけ出る)。`composite` は AO 係数・発光の光の項・ブルーム横の
  保持された compute (そのフレームで作り直したときだけ) と、統合パスの render pass (AA 有効時は 2 本) を含む。
  比較の「変更前」は同じ日に同じ手順で取った `c1bf221` の値 (DPR 2 のみ) の `lighting + presentation`。
- 計測上の注意: render pass の先頭に timestamp を置くと、全画面三角形の頂点段がどのバッファにも依存しないため、Apple の GPU では
  直前の shadow / reconstruction の compute と重なって先に始まり、`composite` が約 4 ms 水増しされた (中身を空にしたシェーダーでも 4.4 ms)。
  そこで段の開始 timestamp は、可視性バッファを 1 texel 読む 1 workgroup の compute パスに置いている (`CompositePass.encodeTimestampAnchor`)。

#### 段別の前後比較 (操作中の中央値、ms、DPR 2)

| condition | 段 | 変更前 (`c1bf221`) | フェーズ 2-2 後 | 差 |
|---|---|---|---|---|
| A · DPR 2 | lighting + presentation → composite | 0.26 + 0.42 = 0.68 | 0.42 | −0.26 |
| A · DPR 2 | shadow / reconstruction | 2.05 / 2.52 | 2.06 / 2.57 | (対象外) |
| A · DPR 2 | GPU total | 5.30 | 5.03 | −0.27 |
| B · DPR 2 | lighting + presentation → composite | 0.28 + 1.49 = 1.77 | 1.32 | −0.45 |
| B · DPR 2 | shadow / reconstruction | 0.78 / 2.34 | 0.79 / 2.44 | (対象外) |
| B · DPR 2 | GPU total | 5.08 | 4.60 | −0.48 |

GPU 単体 (GPU only) の composite は A 0.44 ms (変更前 0.27 + 0.42)、B 1.49 ms (変更前 0.30 + 1.55)。

#### Overview (フェーズ 2-2 後。セルは中央値 / p90)

| condition | render size | effective fps | render() CPU ms | main-thread busy ms/frame | GPU total ms (interactive) | GPU total ms (GPU only) | upload KB | submits |
|---|---|---|---|---|---|---|---|---|
| A · DPR 1 | 1120×600 | 120.5 | 0.78 / 0.95 | 1.88 / 2.18 | 2.40 / 5.06 | 4.23 / 6.00 | 0.3 | 1 |
| A · DPR 2 | 2240×1200 | 120.5 | 0.52 / 0.87 | 1.31 / 1.95 | 5.03 / 5.14 | 5.58 / 7.08 | 0.3 | 1 |
| B · DPR 1 | 1120×600 | 120.5 | 0.78 / 1.03 | 2.18 / 2.79 | 2.05 / 4.23 | 3.35 / 3.93 | 4.6 | 1 |
| B · DPR 2 | 2240×1200 | 120.5 | 0.53 / 0.93 | 1.65 / 2.49 | 4.60 / 5.22 | 5.43 / 7.16 | 4.6 | 1 |

#### GPU time by stage (interactive, ms, median)

| condition | height | normal | shadow | reconstruction | lighting | composite | total |
|---|---|---|---|---|---|---|---|
| A · DPR 1 | — | — | 1.49 | 0.58 | — | 0.28 | 2.40 |
| A · DPR 2 | — | — | 2.06 | 2.57 | — | 0.42 | 5.03 |
| B · DPR 1 | — | — | 0.66 | 0.61 | — | 0.61 | 2.05 |
| B · DPR 2 | — | — | 0.79 | 2.44 | — | 1.32 | 4.60 |

compute dispatch は光だけのフレームで 2 (shadow、reconstruction) になった (変更前は A 5・B 8)。DPR 1 の操作中の GPU total は回ごとのばらつきが
約 40% あり (クロックの違いと考えられる。未検証)、比較には使わない。

#### テクスチャ化の計測 (B · DPR 2、120 フレーム × 1 回、操作中の composite 中央値)

| 試したこと | composite ms | 採否 |
|---|---|---|
| 基準 (ブルーム横はストレージバッファ `array<vec4<f32>>`) | 1.38 | 採用 |
| ブルーム横を rgba32float のストレージテクスチャに書き、縦は `textureLoad` | 1.42 | 不採用 (差なし。値は完全一致) |
| 同 rgba16float | 1.31 | 不採用 (−0.07 ms はばらつき程度。f16 化で分かれたパスとの完全一致が崩れる) |
| (参考) ブルームを切った B | 0.55 | — (ブルーム縦の 33 タップの読み込みが B の composite の約 0.8 ms) |

### 読み取れること (事実のみ)

- 照明以降の段は A で 0.68 → 0.42 ms、B で 1.77 → 1.32 ms。GPU total は A 5.30 → 5.03 ms、B 5.08 → 4.60 ms (DPR 2、操作中)。
- 残りの 4 ms 超過分は shadow と reconstruction (A で合わせて約 4.6 ms、B で約 3.2 ms) で、フェーズ 3 の対象。
- B の composite の大半はブルーム縦の 33 タップ (radius 8 × DPR 2)。テクスチャ化では縮まなかった。ハードウェアの線形補間で
  隣り合うタップを 1 回の読みにまとめる手 (タップ数がほぼ半分) は、ブルームのアルゴリズム (CPU 参照実装) を変えるので今回はやっていない。

## フェーズ 3-1 後の計測結果 (影のスイープ化)

- 2026-12-02、commit `8b21de7` + 作業ツリー (影を受け手ごとのレイマーチから光の方向に沿ったスイープに置き換え。
  半解像度の影・タイル最大高さ・ソフトのノイズ除去をやめ、ソフトシャドウは 4 本の走査 × 4 段の仰角を補間)。
  同じ機材・条件 (Apple M4 Pro、Chrome 158、ウィンドウ付き、120 Hz、1280×800 CSS px)。
- 変更前は同じ日に同じ手順で取った `8b21de7` の値。

#### GPU を飽和させた計測 (`--stress`、DPR 2、20 フレームの中央値、ms)

| 条件 | 光 | 変更前 shadow + reconstruction | 変更後 shadow (reconstruction 0) | 変更前 GPU 計 | 変更後 GPU 計 |
|---|---|---|---|---|---|
| A | low | 2.83 + 2.32 = 5.15 | 1.19 | 5.56 | 1.61 |
| A | high | 1.41 + 2.31 = 3.72 | 1.02 | 4.14 | 1.45 |
| A | diagonal | 2.75 + 2.31 = 5.06 | 0.86 | 5.48 | 1.28 |
| A | grazing (窓あり) | 3.68 + 2.31 = 5.99 | 2.37 | 6.40 | 2.79 |
| B | low | 0.93 + 2.31 = 3.24 | 1.17 | 4.48 | 2.41 |
| B | high | 0.65 + 2.31 = 2.96 | 1.01 | 4.20 | 2.26 |
| B | diagonal | 0.92 + 2.31 = 3.23 | 0.84 | 4.47 | 2.09 |
| B | grazing | 1.17 + 2.31 = 3.48 | 1.20 | 4.71 | 2.44 |

composite は変更前後で同じ (A 0.42、B 1.24)。`grazing` (ステージの外の極端に低い光) は A の杭の影が `maxDistance` 420 px を超えるので
窓付きの最大値 (前後 2 回の走査) になり、約 2 倍重い。

#### サンプル数と時間 (A・DPR 2、`--stress`、shadow の中央値、ms)

| `samples` | 走査 × 仰角 | low | high | diagonal | 見た目 |
|---|---|---|---|---|---|
| 1 (ハード) | 1 × 1 | 1.15 (+ 縁補正 0.26) | 1.01 | 0.77 | — |
| **4 (既定)** | 4 × 4 | 1.19 | 1.02 | 0.86 | 変更前とほぼ同じ |
| 8 | 8 × 4 | 1.61 | 1.52 | 1.46 | 4 と見分けがつかない |
| 16 | 16 × 4 | 2.92 | 2.72 | 2.60 | — |

1 と 4 の時間がほぼ同じなのは、走査の線が少ないと GPU が埋まらず、1 本の線を歩く逐次の時間 (最大 2240 歩) で決まるため。
4 本からは線の数に比例して増える。

#### 操作中の計測 (`npm run bench:frame`、240 フレーム × 2 回、中央値、ms)

| 条件 | 変更前 shadow / reconstruction / composite / 計 (フェーズ 2-2 後) | 変更後 shadow / reconstruction / composite / 計 |
|---|---|---|
| A · DPR 1 | 1.49 / 0.58 / 0.28 / 2.40 | 1.24 / 0.00 / 0.45 / 1.72 |
| A · DPR 2 | 2.06 / 2.57 / 0.42 / 5.03 | 1.87 / 0.00 / 0.94 / 2.86 |
| B · DPR 1 | 0.66 / 0.61 / 0.61 / 2.05 | 1.19 / 0.00 / 1.07 / 2.25 |
| B · DPR 2 | 0.79 / 2.44 / 1.32 / 4.60 | 1.56 / 0.00 / 2.15 / 3.73 |

render() CPU は A 0.72 / B 0.57 ms (DPR 2)、アップロードと submit 数は変わらない (A 0.3 KB・B 4.6 KB、1 submit)。

### 読み取れること (事実のみ)

- GPU を飽和させた計測では、DPR 2 の shadow + reconstruction は A 3.7〜5.2 → 0.86〜1.19 ms、B 3.0〜3.2 → 0.84〜1.17 ms
  (`grazing` を除く)。目標の 1.5 ms 以下に入った。GPU 計は A 1.3〜1.6 ms、B 2.1〜2.4 ms。
- 操作中の計測では GPU 計が A 5.03 → 2.86 ms、B 4.60 → 3.73 ms で 4 ms 以下。ただし shadow は A 1.87、B 1.56 ms で 1.5 ms を超えた。
  同じ計測で **コードを変えていない composite が A 0.42 → 0.94 ms、B 1.32 → 2.15 ms に増えている** ので、
  GPU の仕事が減ってフレームの合間に遊ぶ時間が増え、GPU のクロックが下がったと考えられる (未検証。飽和させた計測では composite は変わらない)。
- B の操作中の shadow が 0.79 → 1.56 ms に増えたのは、変更前の B はソフトの影を半解像度で計算していた (再構成 2.44 ms に拡大を含む) ため。
  影の段だけを比べると増えるが、shadow + reconstruction では 3.23 → 1.56 ms。

## フェーズ 3-2 後の計測結果 (動的品質)

> **取りやめた**。この節の動的品質 (`adaptiveQuality`、品質段 `medium` / `low`、`--tier` / `--adaptive off`、「Adaptive quality」表) は
> 削除した。Playground でスライダーを動かすと段が下がって影がガタつくため。ブルームの間引きだけ残す案も採らない。描画は常に全品質で、
> 全品質の出力は導入前と同じ。以下は経緯として残す。`--slowdown N` は残っている。

- 2026-12-02、commit `a904b83` + 作業ツリー (フェーズ 3-2 = 操作中だけ軽い品質段で描き、止まって 150 ms で全品質を 1 回描く `adaptiveQuality`)。
  同じ機材・条件 (Apple M4 Pro、Chrome 158、ウィンドウ付き、120 Hz、1280×800 CSS px)。
- 全品質の経路は変えていない (全品質の WGSL・uniform・コマンドは従来と同一。`quality` を渡さない入力と画素単位で一致することを実機で確認)。

### 品質段の定義

| 段 | 影 (`shadowScale`) | ブルーム縦 (`bloomStride`) | 備考 |
|---|---|---|---|
| `full` | 走査を表示解像度で (従来どおり) | 33 タップ全部 (従来どおり) | 静止表示・幾何のフレーム・止まった後の描き直しは常にこれ |
| `medium` | 走査を 1/2 解像度で (遮蔽物は 2×2 の最大、受け手は最小) し、受け手の高さで重みを絞った双線形で表示解像度に戻す | 間引き 2 | |
| `low` | 同 1/4 解像度 (ただし 1 走査 texel が 2 CSS px を超えないよう、DPR 2 未満では 1/2) | 間引き 4 | |

- ブルームの間引きはさらに `floor(半径 texel / 4)` で頭打ち (ガウスの σ = 半径/3 に対して間隔 ≤ 3/4 σ)。
- 仰角の段数を減らす案は採らなかった (仰角 4 段は vec4 で同時評価しており、1 段にしても読み込みは同じで速くならない)。
  走査の本数 (`samples`) を減らす案もフェーズ 3-1 の計測どおり M4 Pro では効かないので採らなかった。
- 描画解像度 (DPR) を下げる案は採らなかった。DPR が変わると高さ場・SDF・法線・保持した結果がすべて作り直しになり (幾何のフレーム)、
  操作の開始と停止のたびに重い 1 フレームが入る。上の 2 つの段だけで、遅い GPU を模した条件で予算に収まった (下)。

### 段ごとの GPU 時間 (`--stress --tier <段>`、DPR 2、20 フレームの中央値、ms)

| 条件 | 光 | full shadow / composite / 計 | medium shadow / composite / 計 | low shadow / composite / 計 |
|---|---|---|---|---|
| A | low | 1.18 / 0.42 / 1.60 | 0.81 / 0.44 / 1.24 | 0.80 / 0.72 / 1.52 (*) |
| A | high | 1.02 / 0.42 / 1.44 | 0.71 / 0.45 / 1.16 | 0.51 / 0.48 / 0.99 |
| A | diagonal | 0.86 / 0.42 / 1.28 | 0.62 / 0.44 / 1.05 | 0.43 / 0.43 / 0.86 |
| A | grazing | 2.36 / 0.42 / 2.78 | 1.27 / 0.44 / 1.71 | 0.73 / 0.43 / 1.16 |
| B | low | 1.23 / 1.37 / 2.61 | 0.77 / 0.94 / 1.70 | 0.50 / 0.76 / 1.26 |
| B | high | 1.01 / 1.25 / 2.26 | 0.69 / 0.94 / 1.63 | 0.47 / 0.77 / 1.24 |
| B | diagonal | 0.84 / 1.24 / 2.09 | 0.60 / 0.94 / 1.54 | 0.42 / 0.77 / 1.19 |
| B | grazing | 1.20 / 1.24 / 2.44 | 0.78 / 0.93 / 1.71 | 0.50 / 0.76 / 1.27 |

(*) この 1 件だけ composite が他の回の 0.43 より大きく、計測のばらつきと考えられる (同じ条件の別の回は 0.63 / 0.44 / 1.08)。

同じ計測を `--slowdown 6` (shadow と composite を 6 回ずつ) で取った値 (ms、計):

| 条件 | full | medium | low |
|---|---|---|---|
| A low / high / diagonal / grazing | 9.61 / 8.72 / 7.68 / 16.74 | 7.19 / 6.73 / 6.33 / 10.09 | 5.40 / 5.29 / 5.06 / 6.75 |
| B low / high / diagonal / grazing | 14.45 / 13.54 / 12.54 / 14.63 | 9.98 / 9.54 / 9.11 / 10.01 | 7.36 / 7.24 / 6.98 / 7.38 |

- M4 Pro では走査が「1 本の線を歩く逐次の時間」で決まる (フェーズ 3-1)。1/2 解像度で線の長さが半分になり shadow は 30〜45 %、
  1/4 で 45〜70 % 減る。表示解像度への拡大 (upsample) と 1/4 解像度の走査が残りの大半。
  内蔵 GPU のように走査が演算量で決まる GPU では、1/2 で走査の仕事が 1/4、1/4 で 1/16 になるので、減り方はこれより大きいはず (未計測)。
- B の composite はブルーム縦の間引きで 1.24 → 0.94 (間引き 2) → 0.77 ms (間引き 4)。A はブルームがないので composite は変わらない。

### 予算の判定 (`debugState().adaptiveQuality`)

信号 (既定の構成、timestamp-query なし):

1. 表示の周期: 起動時の rAF 約 20 回の間隔と、操作中に続けて描いたフレームの rAF 時刻の間隔から、
   よくある周期 (240/165/144/120/100/90/75/60/50/30 Hz) のうち ±10 % に入る間隔が最も多いものを選ぶ (同数なら長い方)。
   操作中の間隔は推定を短くする方向にだけ使う (遅い GPU や入力装置は間隔を伸ばすだけなので)。
2. GPU の 1 フレームの時間: submit の直後に `GPUQueue.onSubmittedWorkDone()` を呼び (待たない)、解決した時刻から
   `完了 − max(submit, 前のフレームの完了)` を推定値とする。promise の配信の遅れを含むので、この Mac では timestamp-query の GPU 時間より約 1.5〜3.5 ms 大きい。
3. 遅れ: `完了 − submit` が周期の 1.25 倍を超えたフレーム、または続けて描いたフレームの間隔が周期の 1.5 倍を超えた回。

判定 (ヒステリシス):

- 予算 = 周期 × 0.9 (120 Hz で 7.5 ms、60 Hz で 15 ms)。推定値に配信の遅れが入るので、周期のほぼ全部を予算にしている。
- 下げる: いまの段で描いた直近 8 フレームのうち 6 フレーム以上が予算超過、かつ 4 フレーム以上が遅れ → 1 段下げる。
  予算超過だけ (配信の遅れ) や遅れだけ (メインスレッドが忙しい、入力が遅い) では下げない。段を変えたら窓を空にし、古い段のフレームは数えない。
- 上げる: いまの段で 24 フレーム以上、前の変更から 1 秒以上 (上げた直後 3 秒以内に下がったら倍、最大 16 秒)、
  かつ 1 つ重い段の予測が予算の 0.6 倍未満。予測は、その段の 10 秒以内の実測 (全品質は止まった後の描き直しのたびに測る) があればそれ、なければいまの中央値 × 2。
- 止まったら: 軽い段で描いた操作中のフレームのたびに 150 ms のタイマーを掛け直し、満了したら全品質で 1 回描く。幾何が変わるフレーム・静止表示は常に全品質。

### 操作中の計測 (`npm run bench:frame`、240 フレーム × 2 回)

速い環境 (この Mac の既定状態): 4 条件 × 2 回とも段は全品質のまま (変化 0 回、全品質の描き直し 0 回)。

| 条件 | GPU frames full / medium / low | refresh / budget ms | GPU 推定値の中央値 ms (回ごと) | GPU total (interactive、timestamp) ms | effective fps |
|---|---|---|---|---|---|
| A · DPR 1 | 482 / 0 / 0 | 8.33 / 7.50 | 3.69, 2.04 | 1.68 | 121.1 |
| A · DPR 2 | 482 / 0 / 0 | 8.33 / 7.50 | 5.34, 6.97 | 3.53 | 120.4 |
| B · DPR 1 | 482 / 0 / 0 | 8.33 / 7.50 | 3.57, 4.27 | 2.28 | 120.5 |
| B · DPR 2 | 482 / 0 / 0 | 8.33 / 7.50 | 4.64, 5.21 | 3.33 | 120.5 |

render() CPU は 0.68〜0.90 ms、メインスレッドは 1.72〜2.37 ms/frame (フェーズ 3-1 後と同程度。`onSubmittedWorkDone` 1 回と判定の分の差は計測のばらつきに埋もれる)。

遅い環境を模した条件 (`--slowdown 6 --no-trace`、自動 2 回 / 無効 `--adaptive off` 1 回):

| 条件 | 自動: frames full / medium / low | 自動: GPU total ms / effective fps | 無効: GPU total ms / effective fps | 止めた後の全品質の描き直し (回ごと) / その後の段 |
|---|---|---|---|---|
| A · DPR 1 | 482 / 0 / 0 | 3.66 / 120.5 | 3.48 / 120.5 | 0, 0 / full (下げていない) |
| A · DPR 2 | 0 / 7 / 475 | 5.63 / 120.5 | 9.48 / 104.5 | 1, 1 / full |
| B · DPR 1 | 482 / 0 / 0 | 4.39 / 120.5 | 4.33 / 120.5 | 0, 0 / full (下げていない) |
| B · DPR 2 | 0 / 0 / 480 | 7.60 / 119.7 | 14.71 / 68.1 | 1, 1 / full |

- 予算 (8.33 ms) を超える条件 (A·DPR 2 は 9.5 ms、B·DPR 2 は 14.7 ms) だけが段を下げ、操作中の GPU 時間が 5.6 / 7.6 ms に下がって 120 fps に戻った。
  段の変化は 2 回 (full→medium→low) で、ウォームアップ (30 フレーム) の間に決まり、その後は行き来しない。
- 予算に収まる条件 (DPR 1) は 6 倍にしても段を下げない。
- 止めた後は 150 ms で全品質の 1 フレームが描かれ、最後のフレームは全品質。
- 別に `--slowdown 3` を 1 回流したとき、B·DPR 2 (GPU 約 5 ms、120 fps に収まる) が 1 回だけ medium に下がったことがある (推定値の中央値 6.42 ms。
  予算超過と遅れが同時に 8 フレーム中 6/4 を満たした)。この Mac の既定状態 (`--slowdown 1`) では、表示周期の推定を
  「最も多くの間隔を説明する周期」に直した後の 3 回 (4 条件ずつ) で誤判定 0 回。直す前 (中央値を最寄りの周期に丸めていた) は、
  120 Hz の rAF の揺れ (7.6 / 9.1 ms) で 144 Hz と推定して予算が 6.25 ms になり、A·DPR 2 が 1 回 medium に下がった。

### 見た目 (`--screenshots --tier <段>`)

画像は `scratchpad/adaptive/` (このセッションの作業領域。`{full,medium,low}-{a,b}-dpr{1,2}-{low,high,diagonal,grazing}.png`、
差分は `medium-vs-full-diff-*.png` / `low-vs-full-diff-*.png`)。全品質との差 (`screenshot-diff.mjs`、RGBA8):

| 段 | mean step | > 8 steps | 最大 |
|---|---|---|---|
| medium (DPR 1 / 2) | 0.03〜0.20 | 0.01〜0.9 % | 19〜60 |
| low (DPR 2、影 1/4) | 0.09〜0.26 | 0.10〜1.1 % | 40〜67 |
| low (DPR 1、上限で影 1/2) | medium の DPR 1 と同じ (A・B ともブルームの間引きは画素差に出なかった) | | |

- 差は影の縁 (文字・杭・ノブの影の輪郭) に 1〜2 画素幅で出るだけで、影の形・濃さ・半影の幅は変わらない。ブルームの欠けや段差は見えない。
- 1/4 解像度を DPR 1 で使うと (1 texel = 4 CSS px)、ノブの影の縁が粗く波打つのが見えたので (`old-low-dpr1-scale4/` に残した、
  DPR 1 の mean step 0.10〜0.38、> 8 steps 最大 2.1 %)、`low` の影は 1 texel ≤ 2 CSS px に制限した (DPR 1 では 1/2)。
  DPR 2 の `low` (1/4 = 2 CSS px) は縁がわずかに柔らかくなる程度。
- 止まったときの全品質への切り替えは、影の縁が 1〜2 画素締まるだけで、全体の明るさや影の位置は変わらない。

## 形状が変わるフレームの軽量化 (発光の範囲制限・高さ合成の統合)

発光 3 処理 (光の項、ブルームの横、ブルームの縦) を発光体の外接矩形の周りだけで計算し、高さの合成を 5 パスから 2 パスにまとめた。
出力はビット単位で変わらない (golden は no changes、`fused-compose-parity` と `emissive-region-parity` は完全一致)。
条件はどれも M4 Pro、Chrome、本番ビルド、前面ウィンドウ。比較元は 660ca08。

### Playground の操作 (`#playground`、DPR 2、描画 1976×1587)

スライダーを 1 rAF に 1 回動かしたときの effective fps (300 フレーム × 2 回):

| スライダー | 変更前 660ca08 | 変更後 |
|---|---|---|
| Elevation | 63.3 / 63.5 | 120 / 120 |
| Radius | 67.3 / 66.8 | 120 / 120 |
| Light x | 120 | 120 |

- Thickness、Light size、Emissive bloom も、変更後は 120 fps。

### GPU 段の中央値 (Playground の Elevation、逐次、150 フレーム、ms)

| | height | normal | shadow | reconstruction | composite | 合計 |
|---|---|---|---|---|---|---|
| 変更前 | 2.20 | 0.31 | 1.35 | 0.30 | 12.93 | 17.10 |
| 変更後 | 1.43 | 0.51 | 2.26 | 0.53 | 3.76 | 8.57 |

- 逐次の計測では GPU が軽くなるとクロックが下がるため、shadow などの触っていない段が見かけ上増えている。シェーダーは変えていない。

高さの段だけの比較 (逐次の計測、別エージェントの値):

- roughs B 案 (2240×1200、`body-top` の elevation を毎フレーム ±1): 8.68 → 1.91 ms
- Playground: 2.20 → 0.74 ms

### 光だけのフレーム (`npm run bench:frame`)

A・B ともに DPR 1 と DPR 2 で 120 fps を保った。GPU total (interactive、中央値 / p90、ms):

| 条件 | 中央値 / p90 |
|---|---|
| A · DPR 1 | 2.36 / 2.59 |
| A · DPR 2 | 3.93 / 4.98 |
| B · DPR 1 | 2.54 / 2.69 |
| B · DPR 2 | 4.08 / 5.29 |

### 設計の要点

- 発光体の範囲は、発光する素材を持つ Surface の `surfaceTexelFootprint` の和集合で、保守的に求める (`emissive-region.ts`)。
- 余白は、光の項が `ceil(f32(lightRadius*dpr))+1`、ブルームが `ceil(f32(bloomRadius*dpr))+1`。
- 保持しているバッファの名残は `ZeroOutsideRegion` で 0 に消す。
- 縦ぼかしは範囲外でループだけを飛ばし、decode・encode の経路はそのまま通す。
- 高さの合成が 2 パスなのは、storage buffer の上限 8 本のため (owners 8 本、attributes 6 本)。
