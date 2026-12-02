# 引き継ぎ書（2026-12-01）

ブランチ `claude/roadmap-planning-7llf92` の作業内容と、Mac で続きをやるための情報です。PR はまだ作っていません。作業が一段落したらこのファイルは消してください。

## 目的

「他の人が見てすげぇとなる要素が少ない」を解消するためのロードマップ作業です。決めた順番は次のとおりです。

1. **土台**: README、LICENSE、ルートの整理（済）
2. **見せ場**: ヒーローになるデモを作り、GitHub Pages で公開（ラフまで済、本制作は未着手）
3. **試せる状態**: npm 公開、StackBlitz、レシピ集（未着手）
4. **発信**: 記事と動画（未着手）
5. **表現力の拡張**: 2 のラフを詰める過程で一部を前倒しで実装（下記）

## Mac での始め方

```sh
git fetch origin
git checkout claude/roadmap-planning-7llf92
npm install
npm run dev            # デモを起動
npm run typecheck && npm test
npm run test:webgpu -w ukibori-renderer   # 実機 WebGPU の一致検証（Mac の Chrome が必要）
```

見るページは `/roughs.html` です。クエリで切り替えます。

| クエリ | 内容 |
| --- | --- |
| `?v=a` / `b` | A 日時計 / B ポケット機材 |
| `&profile=1` | パスごとの GPU 時間を上部に表示 |
| `&finish=off` / `ao` / `aa` | 仕上げ処理なし / 陰りだけ / アンチエイリアスだけ |
| `&backend=cpu` | CPU 参照描画に固定 |

## このブランチで入れたもの

### 土台

- README を紹介文として書き直し、詳細は `docs/reference.md` へ移動
- ルートにあった実装メモ・レポート 24 本を `docs/reports/` へ移動（生成スクリプト、契約テスト、デモの Coverage index、dev-loop の既定パスも追従）
- MIT ライセンスを追加
- 3 パッケージの `package.json` に description / keywords / repository / license を追加

### レンダラーの機能追加

いずれも既定では無効か、従来と同じ結果になります。

| 機能 | 使い方 | 主なファイル |
| --- | --- | --- |
| ヘアライン（粒を一方向に伸ばす） | `grain: { stretch, axis }` | `packages/renderer/src/grain.ts`, `gpu/grain-wgsl.ts` |
| 光源の位置（光だまり、近いほど明るい） | `<Ukibori lightPosition={{ x, y, z }}>` | `point-light.ts`, `gpu/lighting-pass-wgsl.ts` |
| 凹みの陰り（アンビエントオクルージョン） | `compositing.finish.ambientOcclusion` | `finish.ts`, `gpu/finish-wgsl.ts`, `gpu/finish-pass.ts` |
| 段差のアンチエイリアス | `compositing.finish.antialias` | 同上 |
| 文字・SVG の輪郭の小数精度化 | 常時有効 | `mask.ts`, `gpu/height-pass-wgsl.ts` |

使い方の説明は `docs/reference.md` と `docs/dynamic-surfaces/material.md` に書いてあります。

### デモ

`demo/src/roughs/` にヒーローのラフ 2 案があります。B 案は貼ってもらった目標画像（明るい床、細長いシルバーの筐体、黒いキーとオレンジ 1 色）に合わせて組んであり、ノブは SVG パス（ローレット、目盛り、指標線）で作っています。

## 検証の状況

- A 案の初回表示（vite dev）が DPR 1 で約 3.6 秒→0.6 秒、DPR 2 で約 14 秒→0.3 秒になった。原因は 2 つで、GPU の準備中に CPU で全画面を描いていたこと（`create()` 中の描画は保留する）と、React dev の props 差分の記録がマスク配列を走査していたこと（`UkiboriText` の `alpha` を列挙されないプロパティにした）
- 単体テストは全件通過（レンダラー 1,169 / DOM 229 / React 239。renderer の `mask.test.ts` の速度閾値 1 件は全体実行の負荷で落ちることがあり、単独では通る）
- CI の実機 WebGPU テスト（golden gate）は最新コミット `230199c` まで成功
- Playground で形状（Elevation・Radius など）を動かしたときの描画が 60 fps から 120 fps になった（M4 Pro、DPR 2。`docs/reports/FRAME_BENCH.md` 末尾）
- 高さの合成を 5 パスから 2 パス（owners と attributes）にまとめ、`composePasses` は 2 になった。所有者の解決は 1 テクセルにつき 1 回
- 実機 WebGPU テストを 2 つ足した（`fused-compose-parity`、`emissive-region-parity`）。どちらも変更前と完全一致
- 発光（光の項・ブルーム）は発光体の外接矩形の周りだけで計算する（`emissive-region.ts`）。この範囲は「高さパスは bounds の外に materialId を書かない」という前提に依っているので、高さパスを変えるときは確認すること
- 静的 golden は 1 件だけ更新（`mask-f32-edge`。輪郭の小数精度化による意図した変更）

**未検証のもの**（Mac で最初に確認してほしい点）

1. **実機 GPU での見た目**。ここまでの確認はすべて CPU 描画の静止画で行いました。WebGPU で `/roughs.html` の 2 案を実際に見てください。
2. **実機 GPU での速度**。`?v=b&profile=1` で次を見てください。
   - 光を動かしているときの `presentation` が `finish=off` と比べてどれだけ増えるか（小さいはず）
   - キーを押した瞬間の値（陰りの係数を再計算するので一番重い）
   - `?v=a` を開いた直後の待ち時間（大きな文字の SDF 生成が初回に走る）
3. **新機能を有効にしたときの CPU と WebGPU の一致**。CI の既存テストは「新機能を使わないとき結果が変わらない」ことの確認です。光源の位置・ヘアライン・仕上げ処理を有効にした場合の一致テストは CI に入っていません。仕上げ処理と SDF はソフトウェア実装の WebGPU で一致を確認済み、光源の位置は未確認です。

## 分かっている制約と課題

- **影は平行のまま**。`lightPosition` は陰影だけに効き、影は `light` の方向へ平行に落ちます。光源を低く近づけると不自然になります。
- **陰りは色全体に掛かる近似**。直接光や発光も一緒に暗くなるので、凹みの底の LED は少し沈みます。床に効かせるには `basePlaneColor` が必要です。
- **GPU の SDF 生成は探索範囲を絞り込み済み**。CPU 側と同じく「輪郭を持つ最も近いブロック」までの距離を先に求め（行走査・列走査の 2 パス）、その輪っかの中のブロックだけを調べるので、結果は総当たりと同じまま大きな文字でも GPU が固まりません（マスクが変わらない限り再利用）。
- **影は光の方向に沿った走査（スイープ）で求める**（フェーズ 3-1）。受け手ごとのレイマーチをやめ、光の水平方向に平行な線を光の側から 1 画素ずつ歩き、「上流の遮蔽物の高さ + 傾き × 距離」の最大値を持ち回って全画素を一度に判定します。計算量は画素数 × 走査数で、影の長さによりません。ソフトシャドウは光源円盤を横切る `samples` 本（既定 4）の走査で、各走査が光の方向に 4 段の仰角を同時に評価し、その間を補間するので半影は段にならず、ノイズ除去も不要です。半解像度の影、タイル最大高さ、レイマーチの切り詰め、ソフトのノイズ除去はなくなりました（意味を失ったレイの歩幅と半解像度の影のオプションも削除済み）。ハードシャドウの縁補正（3×3）は残しています。A 案（DPR 2）で shadow + reconstruction が 3.7〜5.2 → 0.9〜1.2 ms（GPU を飽和させた計測）。詳細は `docs/reports/FRAME_BENCH.md` の「フェーズ 3-1 後」。
- **操作中だけ品質を落とす仕組み（フェーズ 3-2）は取りやめた**。光を動かしている間だけ影の走査を 1/2・1/4 解像度にし、ブルーム縦を間引いて、止まって 150 ms 後に全品質で描き直す方式（`adaptiveQuality`）を入れたが、Playground でスライダーを動かすと段が下がって影がガタつくため、API・段の判定・段のテストごと削除した。ブルームの間引きだけ残す案も採らない。描画は常に全品質で、全品質の出力は導入前と同じ。遅い GPU を模す `bench:frame --slowdown N`（`UkiboriDom.debugSetGpuRepeat`）は残している。経緯と計測は `docs/reports/FRAME_BENCH.md` の「フェーズ 3-2 後」。
- **`maxDistance` が影を切る低い光では走査が 2 往復になる**。影が `maxDistance` より遠くまで届く場合（A 案ではステージ外の極端に低い光だけ）、窓付きの最大値を前後 2 回の走査で求めるため約 2 倍重くなります。
- **CPU 描画は遅い**。B 案（1120×600、ソフトシャドウ 8 サンプル）で 1 フレーム十数秒かかります。今回の変更以前からです。
- **彫り込みは登録順に依存**。彫り込み（`profile.mode: "inset"`）は先に登録された面だけを削ります。React では子が親より先に登録されるので、彫られる側を親要素にすると効きません。ラフでは兄弟要素として並べています。
- **物理層は CSS の `transform` と `%` の `border-radius` に追従しない**。回転はパスの座標に焼き込み、角丸は px で指定しています。

## B 案で目標画像に届いていない点

- 面取りの縁に走る細いハイライト（今は幅のあるベベルでしか縁を出せない）
- ノブの側面の艶（真上からの 2.5D では側面を描けない）
- ノブの歯がまだ粗く、周囲の陰りがやや放射状に出る
- アルミの平らな面がほぼ単色（環境光が法線によらず一様なため）
- ラベルが普通の DOM テキストで、刻印や印刷の質感がない

## 次にやること

優先順に並べています。

1. Mac の WebGPU で 2 案の見た目と速度を確認し、方向を確定する
2. B 案の残課題を詰める（面取りのハイライトが最も効く見込み）
3. ヒーローを本制作する。案は「A を入口、B をその下の触れる実例」。CSS との見比べ（旧 C 案）は外すと決めた
4. `demo/src/roughs/` を本制作のページに置き換えるか削除する
5. GitHub Pages で公開し、README の仮画像（`docs/assets/showcase.png`、1.2MB）を差し替える
6. npm 公開（`ukibori` という名前は 2026-12-01 時点で未登録）

## リポジトリ外でやること

- **GitHub の description と topics** はこの作業環境から変更できませんでした。画面から設定してください。
  - description: `本物のDOMを本物の光で照らす、React向け2.5D物理レンダリングUIレイヤー`
  - topics: `react` `webgpu` `ui-library` `typescript` `neumorphism` `rendering` `shadows`
- **PR** は未作成です。マージするなら `claude/roadmap-planning-7llf92` から `master` へ。
- 既存の PR #77（シンセのデモ）は未マージのままです。B 案と題材が重なるので、どちらを残すか決めてください。
