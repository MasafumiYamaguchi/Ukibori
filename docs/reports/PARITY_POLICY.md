# 一致方針 (CPU 参照実装と GPU) — v2

CPU 参照実装 (TypeScript) と WebGPU 実装の結果をどこまで一致させるかの方針。パイプライン見直しのフェーズ 2-1 で定めた。
フェーズ 2-2 (照明〜表示の 1 パス化、場のテクスチャ化とハードウェア補間) とフェーズ 3-1 (影のスイープ化) は、
この方針の許容誤差の中で CPU 参照実装と一致させる。

数値の置き場は 1 か所: `packages/renderer/test-browser/parity-policy.mjs` (型は `parity-policy.d.mts`)。
実機一致テスト・単体テスト・`catalog.mjs` の `POLICY_TABLE` はすべてここを参照する。

v2 (フェーズ 3-2) は v1 に「操作中の軽い段」の扱いを足しただけで、v1 の許容誤差・予算・GPU どうしの完全一致は変えていない (下の「v2: 操作中の軽い段」)。

## 旧方針からの差分

| | 旧方針 (〜フェーズ 1) | 新方針 v1 |
|---|---|---|
| CPU 参照実装の役割 | GPU と演算順序・補間の手書き・f32 まで揃えた「ビット単位の双子」 | **意味の基準**。同じアルゴリズム・同じ式の意味で計算する。演算順序・補間の実装・数値型 (f16、テクスチャ補間など) は揃えなくてよい |
| 影の可視性 (生) | 完全一致 (hard は 0/1、soft は k/n の完全一致) | hard: 境界画素の 0↔1 の入れ替わりだけ予算内で許す。soft: 1/64 以内、超えるのは境界画素で予算内 |
| 再構成した可視性 | soft 2e-6、hard (k/16) 完全一致 | soft・hard・半解像度の拡大とも 1/64 以内、超えるのは境界画素で予算内 |
| 照明の RGBA8 | 1 画素で 1 チャンネルだけ 1 段まで、alpha は完全一致 | 全チャンネル 1 段以内、境界画素は 2 段まで (予算内)。alpha は両方 255 |
| 最終画像 (キャンバス) | alpha 完全一致、1 画素で 1 チャンネルだけ 1 段まで。再構成の値が丸めの境目に近い fixture は失敗扱い | 全チャンネル 1 段以内、境界画素は 2 段まで (予算内)。参照の alpha が 0 / 255 の画素は完全一致、premultiplied の不正値は禁止。丸めの余裕の報告は参考情報に格下げ |
| 高さ・遮蔽物の高さ | 1e-4 | 5e-4 |
| 法線 | 成分・長さとも 1e-4 | 成分・長さとも 1e-3 |
| diffuse / specular | 1e-3 | 1e-3 + 1e-3 × \|CPU 値\| |
| マスクの SDF | 1e-4 | 5e-4 |
| ID・被覆・エンコード済みバイト | 完全一致 | 完全一致 (変更なし) |
| GPU どうしの比較 | (一部は許容誤差つき) | **すべて完全一致** (下記) |
| 静的 golden | CPU 参照実装の digest | 変更なし。量子化の幅を許容誤差から切り離した (下記) |

## 許容誤差と根拠

### 最終画像 (キャンバスに出る premultiplied RGBA8)

- 各チャンネル **1 段以内** (全画素)。GPU のストレージ → f32 → unorm 変換、テクスチャ補間、f16 の中間値などで 1 段ずれるのは
  見た目に区別できず、実装の自由度のために許す。
- **境界画素は 2 段まで**。境界画素 = CPU 参照で、可視性または所有者 (objectId) の 3×3 近傍が一様でない画素。
  影の縁・段差の縁のように離散的な判定が境目で入れ替わりうる場所に限る。数は「境界の予算」(下記) の中。
  境界の情報 (可視性・所有者の場) を渡せない比較では全画素を候補にするが、予算の上限はそのままかかる。
  ソフトシャドウでは半影全体が「可視性が一様でない」ので候補になる。候補を広く取るぶん、守りは予算の上限 (割合) が担う。
- 3 段以上はどこでも失敗。
- **透明度は厳密**: 参照の alpha が 0 (完全に透明な床) と 255 (不透明な面) の画素は alpha が完全一致すること。
  これは被覆の判定であり連続値ではないため。影の色合いのような中間の alpha は可視性から連続に決まる値なので、色と同じ 1 段の許容に従う。
  さらに全画素で r, g, b ≤ a (premultiplied として正しい値) を要求し、違反は 1 画素でも失敗。
- 照明パスの RGBA8 (`lightingColor`) も同じ 1 段 / 境界 2 段。alpha は両方とも 255 であること (固定の約束)。

### 可視性 (影)

- 値は有限で [0, 1] の中、生の hard は 0 か 1 (ここは許容なし。違反は「contract」に分類)。
- **soft (生の k/n、再構成、半解像度の拡大、hard の k/16 化)**: |GPU − CPU| ≤ **1/64**。
  1/64 は 1 本の光線の寄与の最小値 1/16 (`SHADOW_MAX_SAMPLES` = 16) の 4 分の 1。
  光線 1 本の判定の入れ替わりは許容誤差に埋もれず、必ず「境界の逸脱」として数えられる。
  一方で f16 の保存 (2^-11) やテクスチャ補間・累積順序の違い (現状の実測は 1e-6 程度) には十分な余裕がある。
- **hard (生)**: 完全一致。ただし境界画素 (CPU 参照の 3×3 近傍に 0 と 1 が混じる画素) での 0↔1 の入れ替わりは予算内で許す。
  影の縁がずれるのは 1 画素まで。縁から離れた画素の入れ替わりは失敗。
- soft でも 1/64 を超えてよいのは境界画素 (参照の 3×3 近傍の最大と最小の差が 1/64 を超える画素) だけで、予算内。

### 中間の連続値の場

| 場 | 許容誤差 | 根拠 | 実測 (v1 導入時) |
|---|---|---|---|
| 高さ (`height`) | 5e-4 論理 px | 影の fixture は高さを ±5e-4 (`SHADOW_PERTURBATION`) 動かしても判定が変わらないことを事前に検査している。高さの誤差がこの幅なら影の判定は変わらない | 9.5e-7 |
| 遮蔽物の高さ (`casterHeight`) | 5e-4 論理 px | 同上 | 0 |
| マスクの SDF | 5e-4 px | 高さと同じ幅。最終的な高さは別に高さの許容誤差で検査する | 2.3e-5 |
| 法線 | 成分 1e-3、\|長さ − 1\| 1e-3 | 成分 1e-3 の誤差は N·L を最大で約 1.7e-3 動かし、全強度でも 8 bit の 0.5 段未満。f16 (2^-11) の保存も入る | 4.3e-7 / 8.4e-8 |
| diffuse / specular (線形 HDR) | 1e-3 + 1e-3 × \|CPU 値\| | 絶対項は旧基準のまま。相対項は大きな HDR 値で f32 の積の順序が変わる分を受け止める。最終的な見た目は最終画像の基準で別に検査する | 2.4e-7 / 1.5e-7 |
| ID・被覆・素材 ID・エンコード済みヘッダー | 完全一致 | 離散的な判定で、アルゴリズムの変更予定がない | — |

中間の場の許容誤差は「その段だけを見たときの上限」。最終画像の基準はそれとは独立にかかる。
たとえば可視性が広い範囲で 1/64 近くずれると、照らされた面の色は数段動いて最終画像の基準で落ちる。
これは意図どおりで、見た目に出る誤差は最終画像の基準が決める。

### 境界の予算

1 つの場 (1 フレーム・1 バッファ) で境界の許容 (可視性の入れ替わり・1/64 超え、画像の 2 段) を使ってよい画素数:

```
許容数 = max(count, floor(fraction × 全画素数))      既定: count = 4、fraction = 0.005 (0.5 %)
```

- `fraction` は fixture の大きさに比例する上限。`count` は小さい fixture (800 画素未満だと 0.5 % が 4 未満) を 0 に縛らないための下限。
- fixture ごとに上書きできる: catalog の fixture に `parityBudget: { <バッファ名>: { count, fraction } }` を書く
  (`budgetFor(fixture, buffer)` が既定値に重ねる)。バッファ名は `visibility` / `visibility-reconstructed` /
  `visibility-reconstructed-hard` / `lightingColor` / `canvas`。
- v1 の既定値は、現状の実装 (境界の逸脱 0) では余裕で満たされる初期値。フェーズ 3-1 (影のスイープ化) で実測を見て見直した結果、
  既定値は変えていない (スイープ化後も CPU と GPU の境界の逸脱は 0。下の「フェーズ 3-1 の実測」)。
- **razor-edge の事前検査も同じ予算を使う** (フェーズ 3-1)。`oracle.stableShadowOracle` は、CPU 参照の hard の判定が
  高さの ±5e-4 の摂動で入れ替わる texel を、境界画素であり fixture の `visibility` 予算の内なら許す
  (それ以外は従来どおり fixture を失敗にする)。soft (被覆率の連続値) は事前検査の対象外で、比較は許容誤差と予算で行う。

## 一致を要求しないもの

- 実装の内部: 中間バッファの配置と形式、パスの数、dispatch・submit の数、演算順序、補間の実装、数値型。
- ベンチの数値は合否に使わない (報告専用。従来どおり)。

## 同じ GPU 実装どうしの比較は完全一致

許容誤差を使うのは **CPU 参照実装と GPU の比較だけ**。同じ GPU 実装を 2 回走らせた結果の比較は、
決定性とキャッシュ・保持の正しさの検査なので、新方針でも完全一致 (`compareExactValues` / `bytesEqual`) を要求する。

| 比較 | 場所 |
|---|---|
| 光だけの近道の画面 = 通常経路の画面 = 作り直したパイプラインの画面 | `frame-values-parity.mjs` |
| 保持した結果 = 強制的な全体の作り直し (部分描画、マスク、素材、床、再構成) | `parity.mjs` の retained / partial / recon-partial、`base-plane-parity.mjs`、`retained-mask-parity.mjs`、`dynamic-material-parity.mjs` |
| 保持したフレーム B = 新しいパイプラインのフレーム B (global-change / material-change / light-color) | `parity.mjs` (`exactGpuProblems`)。旧方針では許容誤差つきだったが、v1 で完全一致に揃えた |
| 保持した高さの組 = 作り直した組 = 帯 dispatch (影は常に全体を再計算) | `sweep-shadow-parity.mjs` (フェーズ 3-1 で `tile-skip-shadow-parity.mjs` を置き換え) |
| 上流のバッファが照明 dispatch で変わらないこと | `parity.mjs` の mutation 検査 |
| 統合パス (フェーズ 2-2) = 分かれたパスの連鎖 (FinishPass の AO/AA → EmissiveEffectsPass の apply/bloom)、統合パスの照明 = 照明 compute (debug)、`present()` = `render()`、保持した AO 係数・発光の光の項・ブルーム横 = 強制的な全体の作り直し | `composite-parity.mjs` |
| 同じ seed の grain が同じ画素を再現すること | `dynamic-material-parity.mjs` |

例外: `dynamic-material-parity.mjs` の「面の大きさを変えても grain の局所スケールが保たれる」「平行移動した grain」は
異なるジオメトリの 2 回の描画を比べる意味の検査で、従来どおり 1 段の許容を持つ。

## 実装

- `test-browser/parity-policy.mjs`: 定数 (`FINAL_IMAGE_POLICY`、`LIGHTING_COLOR_POLICY`、`VISIBILITY_POLICY`、`FIELD_POLICY`、
  `DEFAULT_BOUNDARY_BUDGET`) と共通の比較関数。
  - `compareRgba8Image` (最終画像・照明色)、`compareVisibilityField` (可視性)、`compareScalarField` / `compareUnitVectorField` (連続値の場)、
    `compareExactValues` (GPU どうし)、`boundaryMaskFromFields` (境界画素)、`allowedBoundaryCount` / `budgetFor` (予算)、
    `createParityLedger` (実測最大値の集計)。
  - どの比較関数も合否と一緒に実測の最大誤差・境界画素数・予算を返す。
- `test-browser/oracle.mjs` の `compare*` は上の関数への薄い包み (返す形は従来と互換。報告の項目を足した)。
- `test-browser/catalog.mjs` の `POLICY_TABLE`: `tolerance` は上の定数、`goldenQuantum` は静的 golden の量子化の幅 (下記)。
  `CATALOG_VERSION` は 14 (フェーズ 3-1)。
- 実機一致テスト (`npm run test:webgpu -w ukibori-renderer`) は、結果に `parity policy report (v1 ...)` の行と
  `SUMMARY` の `parityPolicy.measured` (バッファごとの実測最大誤差・境界画素数・最大の境界割合) を出す。
  各サブテスト (base-plane / emissive effects / tile-skip / large-mask SDF / dynamic material / profile) も自分の実測最大値を返す。
- 単体テスト `src/gpu/parity-policy.test.ts` が比較関数の意味 (予算、境界、alpha、premultiplied、定義域) を固定する。

## 静的 golden (`npm run test:golden -w ukibori-renderer`)

- 役割は変えない: **CPU 参照実装の退行検知**。GPU の許容誤差とは無関係に、CPU の出力を digest で固定する。
- f32 のバッファは `goldenQuantum` (高さ・遮蔽物の高さ・法線 1e-4、diffuse / specular 1e-3、可視性 0) で量子化してから hash する。
  v1 で `tolerance` (CPU と GPU の許容誤差) から切り離したので、許容誤差を変えても digest は変わらない。
  v1 の導入で変わったのはファイルのヘッダー (`catalogVersion` と `policyTable`) だけで、digest は 1 つも変わっていない。

### golden の更新手順

アルゴリズムを意図して変えた (フェーズ 2-2 の補間の変更、フェーズ 3-1 の影のスイープ化など) ときは、次の順で更新してよい。

1. 変更の前に `npm run build -w ukibori-renderer && npm run test:golden -w ukibori-renderer` が通ることを確かめる。
2. 変更後に同じコマンドを流し、変わった fixture / バッファを出力から控える。
3. 変わった理由を分類する (contract / coordinate / precision / sampling / scheduling / color-space のどれか)。
   想定外の fixture が変わっていたら更新せずに原因を調べる。**golden を通すために CPU 参照実装を曲げない**。
4. `npm run goldens:update -w ukibori-renderer` で `test-browser/goldens/cpu-goldens.json` を作り直し、差分を確認する。
5. 記録: コミットメッセージに「変わった fixture / バッファ、分類、理由」を書く。あわせて、そのフェーズの報告
   (`docs/reports/` の該当ファイル、なければこの文書の末尾の「golden の更新記録」) に 1 行で残す。
6. fixture の中身を変えたときは `CATALOG_VERSION` も上げる (ヘッダーの `catalogVersion` が追随する)。

## 例外の追加手順

ある fixture が方針の許容誤差に収まらないが、それが正しい挙動だと説明できる場合:

1. まず実装の誤りでないことを確かめる (実測値、どの画素か、分類)。境界画素の数が予算を超えるだけなら、
   その fixture の `parityBudget` を上書きする (catalog の fixture 定義に書く)。値と理由を fixture の横にコメントで残す。
2. 予算ではなく許容誤差そのもの (1 段、1/64、場ごとの値) を変える必要がある場合は、`parity-policy.mjs` の定数を変え、
   `PARITY_POLICY_VERSION` を上げ、この文書の表と根拠を更新する。`src/gpu/parity-policy.test.ts` の定数の固定も直す。
3. どちらの場合も、`CATALOG_VERSION` を上げ、`npm run goldens:update -w ukibori-renderer` でヘッダーを追随させる
   (digest が変わらないことを差分で確認する)。
4. 例外は CPU と GPU の比較にだけ使う。GPU どうしの比較を緩める例外は作らない (決定性が崩れたら原因を直す)。

## v1 導入時の実測 (Apple M4 Pro、Metal、Chrome)

現状の実装は旧方針 (より厳しい) を満たしており、新方針の許容誤差に対して大きな余裕がある。

`npm run test:webgpu -w ukibori-renderer` (`parity policy report` の行と各サブテストの戻り値) から。

| テスト | 比較 | 許容誤差 | 実測の最大誤差 | 境界の逸脱 |
|---|---|---|---|---|
| parity.mjs (129 fixture) | 高さ | 5e-4 | 9.5e-7 | — |
| 〃 | 遮蔽物の高さ | 5e-4 | 0 | — |
| 〃 | 法線 (成分 / 長さ) | 1e-3 / 1e-3 | 4.3e-7 / 8.4e-8 | — |
| 〃 | 生の可視性 (85,832 画素) | hard 0・soft 1/64 + 予算 | 0 | 0 |
| 〃 | 再構成した可視性 (8,403 画素) | 1/64 + 予算 | 9.5e-7 (16 ulp) | 0 |
| 〃 | diffuse / specular | 1e-3 + 1e-3×\|CPU\| | 2.4e-7 / 1.5e-7 | — |
| 〃 | 照明の RGBA8 | 1 段 (境界 2 段) | 0 段 | 0 |
| 〃 (22 presentation fixture) | キャンバス | 1 段 (境界 2 段) | 0 段 | 0 |
| 〃 640×360 ベンチの場面 | 可視性・遮蔽物の高さ・照明・キャンバス | 同上 | 0 / 0 / 2.4e-7 以下 / 0 段 | 0 |
| base-plane-parity.mjs (74 fixture) | キャンバス (CPU の床・発光) | 1 段 (境界 2 段) | 0 段 | 0 |
| emissive-effects-parity.mjs (72 fixture) | 発光の合成 | 1 段 (境界 2 段) | 0 段 | 0 |
| tile-skip-shadow-parity.mjs (13 ケース) | 可視性 | hard 0・soft 1/64 + 予算 | 0 | 0 |
| large-mask-sdf-parity.mjs | マスクの SDF / 高さ | 5e-4 / 5e-4 | 2.3e-5 / 0 | — |
| retained-mask-parity.mjs | 高さ | 5e-4 | (合否のみ) | — |
| dynamic-material-parity.mjs | grain 入りの照明 RGBA8 | 1 段 (境界 2 段) | 0 段 | 0 |
| composite-parity.mjs (フェーズ 2-2 で追加、160 fixture) | キャンバス (CPU の照明 → applyFinish → 発光 / 床の合成) | 1 段 (境界 2 段) | 1 段 | 0 |

GPU どうしの完全一致の比較 (frame-values、retained / partial / recon-partial、global-change / material-change / light-color、
base-plane の保持と作り直し、tile-skip の復元と帯の外) もすべて通っている。
`profile-parity.mjs` と `emissive-parity.mjs` は任意のネイティブ Dawn ランナー (`webgpu` パッケージが必要) からだけ走り、
このマシンでは未実行 (比較関数は同じヘルパーに切り替え済み)。

## フェーズ 3-1 (影のスイープ化) の実測 (Apple M4 Pro、Metal、Chrome)

`npm run test:webgpu -w ukibori-renderer` (127 fixture、catalog v14)。

| 比較 | 許容誤差 | 実測の最大誤差 | 境界の逸脱 |
|---|---|---|---|
| 生の可視性 (87,715 画素、hard と soft のスイープ) | hard 0・soft 1/64 + 予算 | 5.96e-8 | 0 |
| 再構成した可視性 (hard の 3×3 補正、soft の単体 fixture) | 1/64 + 予算 | 7.2e-7 | 0 |
| 照明の RGBA8 / キャンバス | 1 段 (境界 2 段) | 0 段 / 0 段 | 0 |
| `sweep-shadow-parity.mjs` (16 ケース、498,805 画素。全象限・軸・対角、DPR 0.75〜2、窓あり 3 件) | hard 0・soft 1/64 + 予算 | 5.96e-8 | 0 |

soft の値は 1/255 に量子化した被覆率の平均で、GPU は f32 で同じ線・同じ傾き (ホストで f32 に丸めた計画) を歩くため、
差はほぼ f32 の丸めだけになった。

### 予算の例外 (フェーズ 3-1)

| fixture | バッファ | 予算 | 理由 |
|---|---|---|---|
| `lighting-frac-dpr2` | visibility (razor-edge 事前検査) | count 40 (既定 20) | DPR 2・45° の光で、スイープはボタンの左端の列を受け手の 4.5 単位上流の texel 中心で読み、閾値 0 + 0.5 + 1 × 4.5 がボタンの上面 5 とちょうど等しい (dyadic な値の厳密な等号)。端の列 28 texel が厳密比較の上に乗り、±5e-4 の摂動で入れ替わる。GPU は参照と完全に一致している。境界の列だけを許すための上書き |

## golden の更新記録

| 日付 | 変更 | 変わった fixture / バッファ | 理由 |
|---|---|---|---|
| v1 導入 | ヘッダーのみ (`catalogVersion` 12 → 13、`policyTable` に `goldenQuantum` と新しい許容誤差) | なし (digest は不変) | 一致方針 v1 |
| フェーズ 3-1 | 影のスイープ化。ヘッダー (`catalogVersion` 13 → 14: 半解像度の fixture 8 件を既定のソフトスイープの fixture 6 件に置き換え、`visibility-reconstructed` の説明から半解像度を削除) | `shadow-reconstruction-hard-thin-caster` の visibility / specular / lightingColor (他の 30 fixture は digest 不変) | sampling: 旧レイマーチは 0.5 単位ごとの連続位置で 2 次元の双線形補間を読み、幅 1 texel の遮蔽物の縁の傾斜も拾っていた。スイープは主軸方向に texel 中心だけを読むので、影の先端の列が 1 texel 動いた。旧方式との差: visibility 8/384 texel が 0↔1 (最大 1、平均 0.021)、specular 最大 4.9e-3 (平均 1.0e-4)、lightingColor 24/1536 チャンネル (最大 24 段、平均 0.375 段) |
| 影のオプション削除 | ヘッダー (`catalogVersion` 14 → 15: fixture の影のオプションから削除済みの `stepSize` / `resolution` の指定を外した) | `shadow-reconstruction-hard-thin-caster` の全バッファ (digest に含まれる fixture のパラメータから `stepSize` が消えたため。他の 30 fixture は digest 不変) | contract: 値は変わらない。新しいコードで計算したバッファを旧パラメータで hash すると 31 fixture・258 バッファすべて旧 digest と一致し、probes も不変 |

## v2: 操作中の軽い段 (フェーズ 3-2)

`adaptiveQuality` (DOM 層) が光を動かしている間だけ使う軽い品質段 (`RENDER_QUALITY_TIERS.medium` / `.low`、`packages/renderer/src/gpu/quality.ts`)
の扱い。数値は `test-browser/parity-policy.mjs` の `INTERACTIVE_TIER_POLICY`、比較関数は `compareInteractiveTier`、
実機テストは `test-browser/quality-tier-parity.mjs` (`npm run test:webgpu -w ukibori-renderer` の中で走る)。

### 方針

- **CPU 参照実装は全品質の意味の基準のまま**。軽い段の CPU 版は作らない。軽い段は「同じ GPU・同じフレームの全品質の出力」と比べる。
  理由: 軽い段は表示時間 150 ms 程度の一時的な絵で、意味 (どの画素が影か) は全品質と同じであることだけが要る。
  CPU に同じ近似 (間引いた走査と高さで重みを絞った拡大) を書くと、検証対象のコードが倍になるうえ、CPU 版自体が誤っていても検出できない。
- **全品質の段は従来と厳密一致**。`quality` を渡さない入力・`RENDER_QUALITY_TIERS.full` を渡した入力・軽い段を挟んでから全品質に戻ったフレームは、
  キャンバスが 1 バイトも違わない (`compareExactValues`)。全品質の WGSL・uniform・パス構成は変えていない (単体テストで全品質のシェーダー文字列が
  フェーズ 3-1 と同一であること、モックの GPU で入力・コマンド列が同一であることも固定)。CPU と GPU の比較 (v1) は全品質だけで行う。
- 軽い段の決定性: 同じ段を新しいパイプラインで描き直すと完全一致 (GPU どうしなので v1 の原則どおり)。

### 軽い段と全品質の差の上限 (`INTERACTIVE_TIER_POLICY`)

| 項目 | medium | low | 意味 |
|---|---|---|---|
| 可視性の平均絶対差 | 0.035 | 0.075 | 影の縁が走査 1 texel 程度ずれ、半影がなめらかになる分 |
| 可視性の差が 0.25 を超える texel の割合 | 4.5 % | 12 % | 縁の帯だけ。縁から離れた場所は一致する |
| 最終画像 (premultiplied RGBA8) の平均の段差 | 0.75 段 | 1.5 段 | |
| 16 段を超えるチャンネルを持つ画素の割合 | 4 % | 8 % | |
| premultiplied の不正値 (r, g, b > a) | 0 | 0 | 厳密 |
| 全品質で不透明 (alpha 255) な画素の alpha が 16 段を超えて下がる数 | 報告のみ | 報告のみ | 面の被覆は段によらない。透明な床の上で飽和したブルームの光だけが、間引いた和で alpha を変える (下記) |

- 上限は、密な固定シーン (180×120 論理 px に背の高い杭・薄い壁・台座を詰めたもの、縁の比率が実際のページよりずっと大きい) の実測に余裕を持たせた値:
  medium は最大 0.024 / 3.1 % / 0.42 段 / 2.5 %、low は最大 0.052 / 8.4 % / 0.88 段 / 5.7 %。デモ (A・B 案、2240×1200) のスクリーンショットでは
  medium の平均 0.03〜0.20 段、low の平均 0.09〜0.26 段 (`FRAME_BENCH.md` の「フェーズ 3-2 後」)。
- 実機テストのケース: ソフト (DPR 1 / 2、低い光)、ハード + 縁補正 (軽い段では縁補正を飛ばす)、`maxDistance` の窓あり、物理的な床、
  発光 + ブルーム (DPR 1 / 2、AO・AA あり)。7 ケース × 2 段 + 全品質の完全一致 28 件。
- ブルームの間引きの alpha: 縦のガウス (σ = 半径/3) を間隔 s (≤ 3/4 σ) で和を取ると、なめらかな入力では全タップの和とほぼ同じだが、
  発光体の縁 (ブルーム横の出力は縦方向に段差を持つ) では 1 次の誤差が出る。透明な床では glow の最大値がそのまま alpha になるので、
  発光体のすぐ脇の飽和した画素で alpha が数十段動くことがある (low・DPR 2 の固定シーンで 93 画素)。画素の差としては 16 段超えの割合に入る。

### 予算の例外

なし。

### 例外の追加手順 (軽い段)

軽い段の上限を変えるときは `INTERACTIVE_TIER_POLICY` を変え、`PARITY_POLICY_VERSION` を上げ、この節の表と `src/gpu/parity-policy.test.ts` の固定値を直す。
全品質の完全一致を緩める例外は作らない。

## v2 導入時の実測 (Apple M4 Pro、Metal、Chrome)

`npm run test:webgpu -w ukibori-renderer` (127 fixture、catalog v14、`parity policy report (v2 ...)`):
v1 の全項目はフェーズ 3-1 後と同じ (境界の逸脱 0、キャンバス 0 段)。`quality tier parity` は 7 ケース、全品質の完全一致 28 件、
軽い段の最大値は上の表のとおり。golden は変わっていない (`npm run test:golden -w ukibori-renderer`: 31 fixture / 258 digest、変更なし)。
