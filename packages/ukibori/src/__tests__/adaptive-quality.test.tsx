import { act } from "react";
import { render } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import type { UkiboriDom } from "ukibori-dom";
import { Surface, Ukibori } from "../index";
import type { AdaptiveQualitySetting } from "../index";
import { stubCanvas2d, stubElementRects } from "../test/dom";
const flush = () => act(async () => { await new Promise(resolve => setTimeout(resolve, 0)); });
afterEach(() => vi.restoreAllMocks());

it("phase 3-2: forwards adaptiveQuality at creation and on change, keeping the layer", async () => {
  stubElementRects(); stubCanvas2d();
  let layer: UkiboriDom | null = null;
  const tree = (adaptiveQuality?: AdaptiveQualitySetting) => <Ukibori backend="cpu" dpr={1} adaptiveQuality={adaptiveQuality}
    schedule={cb => cb()} onReady={value => { layer = value; }}>
    <Surface sceneId="s" material="matte" elevation={1}>S</Surface>
  </Ukibori>;
  const { rerender } = render(tree({ tier: "low" })); await flush();
  const first = layer!;
  expect(first.debugState().adaptiveQuality).toMatchObject({ mode: "fixed", tier: "low" });
  const setter = vi.spyOn(first, "setAdaptiveQuality");
  // a fresh object with the same values is not a change
  rerender(tree({ tier: "low" })); await flush();
  expect(setter).not.toHaveBeenCalled();
  rerender(tree(false)); await flush();
  expect(setter).toHaveBeenLastCalledWith(false);
  expect(first.debugState().adaptiveQuality.mode).toBe("off");
  rerender(tree()); await flush();
  expect(first.debugState().adaptiveQuality).toMatchObject({ mode: "auto", tier: "full" });
  expect(layer).toBe(first);
});
