# Ukibori（浮彫）

**本物の DOM を、本物の光で照らす。** React 向けの 2.5D 物理レンダリング UI レイヤーです。

![Ukibori で描画したダッシュボード。カードとボタンが 1 つの光源で照らされ、互いに影を落としている](docs/assets/showcase.png)

`box-shadow` は要素ごとに影を「描く」だけです。Ukibori はページ上の要素を 1 枚の高さマップとして扱い、共有の光源から照明と影を**計算**します。

- **要素をまたいで影が落ちる** — 高いボタンの影が、隣のカードや文字の上に正しく落ちます。光源を動かせば全部の影が一緒に動きます。
- **DOM はそのまま** — `<button>` は本物の `<button>` です。フォーカス、キーボード操作、ARIA、フォーム、テキスト選択に手を加えません。
- **材質がある** — シリコーン、マット、金属、自己発光。発光体は周囲を照らし、ブルームします。文字や SVG も浮き彫りにできます。
- **止まっているときは何もしない** — 変化がなければ描画ゼロ。WebGPU で動き、使えない環境では CPU、さらに CSS 近似へ段階的に切り替わります。

## 使い方

```tsx
import { Ukibori, Surface, UkiboriText } from "ukibori";

<Ukibori light={{ x: -0.6, y: -0.8, z: 1 }}>
  <Surface as="button" elevation={6} thickness={2} bevelWidth={3.5}
           radius={12} material="silicone">
    Press me
  </Surface>
  <UkiboriText text="PLAY" elevation={9} thickness={0.8} material="metal" />
</Ukibori>
```

`<Ukibori>` が光源とレンダラーを 1 つ持ち、その中の `<Surface>` が高さと材質を持つ面になります。押下や選択に高さを追従させるには `useSurfaceProgress` を使います。

## 試す

npm への公開は準備中です。現在はリポジトリから動かします。

```sh
git clone https://github.com/MasafumiYamaguchi/Ukibori.git
cd Ukibori
npm install
npm run dev   # デモを起動
```

デモには、全パラメータを触れる Playground、押下と材質の比較、発光とブルーム、製品風のショーケースが入っています。

## 仕組み

```
DOM 要素 → SDF → 高さマップ → 法線 → 材質 BRDF による照明 + 要素間のキャストシャドウ
```

| パッケージ | 役割 |
| --- | --- |
| [`ukibori`](packages/ukibori) | React API（`Ukibori` / `Surface` / `UkiboriText` / `Bake` / `useSurfaceProgress`） |
| [`ukibori-dom`](packages/ukibori-dom) | フレームワーク非依存の DOM 統合層。要素の計測、差分更新、オーバーレイ合成 |
| [`ukibori-renderer`](packages/renderer) | DOM 非依存のレンダラー本体。WebGPU と CPU 参照実装 |

描画は入力を受け取らないオーバーレイに合成されます。SSR では通常の DOM だけを出力し、ハイドレーション後に物理層が加わります。レンダラーが失敗しても UI は操作できます。

## 対応範囲

- 単一の高さマップで表現できる 2.5D が対象です。オーバーハングや完全な 3D は扱いません。
- 面は `<Ukibori>` のステージ要素内に置きます。`transform` を持つ祖先や iframe は対象外です。
- `prefers-contrast` / `forced-colors` では物理層を無効にし、アプリ側のハイコントラスト CSS をそのまま通します。`prefers-reduced-motion` にも従います。

## ドキュメント

- [リファレンス](docs/reference.md) — 全 props、描画経路、材質、発光、床面、制約
- [操作との連動](docs/dynamic-surfaces/interaction.md) / [材質の契約](docs/dynamic-surfaces/material.md)
- [レンダラー](packages/renderer/README.md) / [DOM 統合層](packages/ukibori-dom/README.md)
- [実装・計測レポート](docs/reports) — 各機能の設計記録とベンチマーク

## 開発

```sh
npm run typecheck  # 型チェック
npm run test       # 単体テスト
npm run build      # ライブラリとデモのビルド
```

## ライセンス

[MIT](LICENSE)
