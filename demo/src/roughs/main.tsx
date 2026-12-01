/**
 * Hero roughs: three candidate directions for the public landing page.
 * Select one with ?v=a | b | c. These are sketches for comparison, not the
 * final showcase.
 */
import { useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";
import { createRoot } from "react-dom/client";
import { Surface, Ukibori, UkiboriText, useSurfaceProgress } from "ukibori";
import type { LightVector, Material, UkiboriBackend } from "ukibori";
import "./style.css";

const query = new URLSearchParams(location.search);
const variant = (query.get("v") ?? "a").toLowerCase();
const backend = (query.get("backend") ?? "auto") as UkiboriBackend;

/**
 * The pointer is the light. Until the pointer first moves, the light orbits
 * slowly so the page shows its point without any input.
 */
function usePointerLight(z: number): { light: LightVector; ref: React.RefObject<HTMLDivElement | null> } {
  const ref = useRef<HTMLDivElement>(null);
  const [light, setLight] = useState<LightVector>({ x: -0.6, y: -0.8, z });
  useEffect(() => {
    let frame = 0;
    let orbiting = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    let pending: LightVector | null = null;
    const start = performance.now();
    const tick = (now: number) => {
      if (orbiting) {
        const t = (now - start) / 1000;
        pending = { x: Math.cos(t * 0.5 - 2.2) * 0.9, y: Math.sin(t * 0.5 - 2.2) * 0.9, z };
      }
      if (pending) { setLight(pending); pending = null; }
      frame = orbiting ? requestAnimationFrame(tick) : 0;
    };
    const move = (event: PointerEvent) => {
      const rect = ref.current?.getBoundingClientRect();
      if (!rect) return;
      orbiting = false;
      const half = Math.max(rect.width, rect.height) / 2;
      pending = {
        x: (event.clientX - (rect.left + rect.width / 2)) / half,
        y: (event.clientY - (rect.top + rect.height / 2)) / half,
        z,
      };
      if (!frame) frame = requestAnimationFrame(now => { frame = 0; tick(now); });
    };
    if (orbiting) frame = requestAnimationFrame(tick);
    window.addEventListener("pointermove", move);
    return () => { cancelAnimationFrame(frame); window.removeEventListener("pointermove", move); };
  }, [z]);
  return { light, ref };
}

function Shell({ id, title, note, children }: { id: string; title: string; note: string; children: ReactNode }) {
  return <main className={`rough rough-${id}`}>
    <nav aria-label="Rough directions">
      {[["a", "A 日時計"], ["b", "B 夜の機材"], ["c", "C 見比べる"]].map(([key, label]) =>
        <a key={key} href={`?v=${key}`} aria-current={key === id ? "page" : undefined}>{label}</a>)}
    </nav>
    {children}
    <footer><strong>{title}</strong><span>{note}</span></footer>
  </main>;
}

/* ── A: Sundial ─────────────────────────────────────────────────────────── */

function Sundial() {
  const { light, ref } = usePointerLight(0.32);
  const materials: Record<string, Material> = {
    porcelain: { baseColor: { r: 0.86, g: 0.84, b: 0.8 }, roughness: 0.62, metallic: 0 },
    vermilion: { baseColor: { r: 0.72, g: 0.1, b: 0.05 }, roughness: 0.45, metallic: 0 },
  };
  const pegs = [10, 18, 28, 40, 56];
  return <Shell id="a" title="A — 日時計" note="カーソルが太陽。低い光で長い影を引き、文字そのものを主役にする。静かで工芸的。">
    <div ref={ref} className="stage-wrap">
      <Ukibori backend={backend} materials={materials} light={light} intensity={2.6}
        environment={{ intensity: 0.5 }} angularRadius={0.03}
        shadow={{ samples: 8, maxDistance: 420, reconstruction: { enabled: true } }}
        basePlaneColor="#e6e0d6" margin={0} className="stage" style={{ background: "#e6e0d6" }}>
        <p className="kicker">UKIBORI — 2.5D PHYSICAL UI FOR REACT</p>
        <UkiboriText text="浮彫" className="wordmark" material="porcelain" elevation={0} thickness={16} />
        <p className="lede">本物の DOM を、本物の光で照らす。</p>
        <div className="pegs" aria-hidden="true">
          {pegs.map((height, index) => <Surface key={height} sceneId={`peg-${index}`} className="peg"
            material={index === 2 ? "vermilion" : "porcelain"} elevation={0} thickness={height} bevelWidth={3} radius={999} />)}
        </div>
        <Surface as="a" href="./" sceneId="cta" className="cta" material="porcelain" elevation={0} thickness={7} bevelWidth={5} radius={999}>
          デモを触る →
        </Surface>
      </Ukibori>
    </div>
  </Shell>;
}

/* ── B: Night hardware ──────────────────────────────────────────────────── */

function Key({ index, on, toggle }: { index: number; on: boolean; toggle: () => void }) {
  const [pressed, setPressed] = useState(false);
  const p = useSurfaceProgress(pressed ? 1 : on ? 0.35 : 0, { durationMs: 110 });
  return <div className="key-cell">
    <Surface sceneId={`led-${index}`} className="led" material={on ? (index % 4 === 3 ? "coral" : "cyan") : "dark"}
      elevation={7} thickness={2} bevelWidth={1.5} radius={4} aria-hidden="true" />
    <Surface as="button" type="button" sceneId={`key-${index}`} className="key" material="keycap"
      elevation={7} thickness={9 - 6 * p} bevelWidth={5} radius={10} aria-pressed={on}
      aria-label={`Step ${index + 1}`} onClick={toggle}
      onPointerDown={() => setPressed(true)} onPointerUp={() => setPressed(false)} onPointerLeave={() => setPressed(false)} />
  </div>;
}

function Night() {
  const { light, ref } = usePointerLight(0.5);
  const [steps, setSteps] = useState(() => [true, false, false, true, false, true, false, true]);
  const materials: Record<string, Material> = {
    chassis: { baseColor: { r: 0.075, g: 0.085, b: 0.1 }, roughness: 0.42, metallic: 0, grain: { scale: 2, strength: 0.25, seed: 7 } },
    keycap: { baseColor: { r: 0.05, g: 0.055, b: 0.065 }, roughness: 0.55, metallic: 0 },
    brass: { baseColor: { r: 0.83, g: 0.62, b: 0.28 }, roughness: 0.3, metallic: 1 },
    dark: { baseColor: { r: 0.02, g: 0.02, b: 0.02 }, roughness: 0.6, metallic: 0 },
    cyan: { baseColor: { r: 0.02, g: 0.02, b: 0.02 }, roughness: 0.5, metallic: 0, emissive: { r: 0.15, g: 3.2, b: 6 } },
    coral: { baseColor: { r: 0.02, g: 0.02, b: 0.02 }, roughness: 0.5, metallic: 0, emissive: { r: 6, g: 0.9, b: 0.25 } },
  };
  return <Shell id="b" title="B — 夜の機材" note="暗い床に金属と発光。キーは本物の button で、押すと沈み、LED が周囲を照らす。触れる実物感。">
    <div ref={ref} className="stage-wrap">
      <Ukibori backend={backend} materials={materials} light={light} intensity={2.4}
        lightColor={{ r: 0.85, g: 0.92, b: 1 }} environment={{ intensity: 0.1 }} angularRadius={0.04}
        shadow={{ samples: 8, reconstruction: { enabled: true } }}
        compositing={{ emissive: { illumination: { intensity: 2.6, radius: 150 }, bloom: { intensity: 1, radius: 34, threshold: 1 }, quality: 4 } }}
        basePlaneColor="#1b2027" margin={0} className="stage" style={{ background: "#1b2027" }}>
        <p className="kicker">UKIBORI — 2.5D PHYSICAL UI FOR REACT</p>
        <p className="lede">Real buttons.<br />Real light.</p>
        <Surface sceneId="chassis" className="chassis" material="chassis" elevation={0} thickness={7} bevelWidth={6} radius={22}>
          <UkiboriText text="UKIBORI" className="badge" material="brass" elevation={7} thickness={2.5} />
          <div className="keys" role="group" aria-label="Step sequencer">
            {steps.map((on, index) => <Key key={index} index={index} on={on}
              toggle={() => setSteps(current => current.map((value, i) => i === index ? !value : value))} />)}
          </div>
        </Surface>
      </Ukibori>
    </div>
  </Shell>;
}

/* ── C: Side by side ────────────────────────────────────────────────────── */

function Player({ mode, light }: { mode: UkiboriBackend; light: LightVector }) {
  const materials: Record<string, Material> = {
    shell: { baseColor: { r: 0.62, g: 0.66, b: 0.72 }, roughness: 0.6, metallic: 0 },
    accent: { baseColor: { r: 0.85, g: 0.25, b: 0.12 }, roughness: 0.4, metallic: 0 },
  };
  return <Ukibori backend={mode} materials={materials} light={light} intensity={1.6} color="#dfe4ea"
    environment={{ intensity: 0.45 }} angularRadius={0.035} shadow={{ samples: 8, reconstruction: { enabled: true } }}
    basePlaneColor={mode === "css" ? undefined : "#dfe4ea"} margin={0} className="half" style={{ background: "#dfe4ea" }}>
    <Surface sceneId="card" className="card" material="shell" elevation={0} thickness={6} bevelWidth={6} radius={28}>
      <UkiboriText text="Kyoto, 6am" className="track" material="shell" elevation={6} thickness={2} />
      <p className="artist">Field recordings · 04</p>
      <div className="transport">
        <Surface as="button" type="button" sceneId="prev" className="round" material="shell" elevation={6} thickness={6} bevelWidth={5} radius={999} aria-label="Previous">‹</Surface>
        <Surface as="button" type="button" sceneId="play" className="round big" material="accent" elevation={6} thickness={14} bevelWidth={7} radius={999} aria-label="Play">▶</Surface>
        <Surface as="button" type="button" sceneId="next" className="round" material="shell" elevation={6} thickness={6} bevelWidth={5} radius={999} aria-label="Next">›</Surface>
      </div>
    </Surface>
  </Ukibori>;
}

function Compare() {
  const { light, ref } = usePointerLight(0.45);
  return <Shell id="c" title="C — 見比べる" note="同じコンポーネントを CSS 近似と物理描画で並べる。光を動かすと、影が隣の要素に落ちるのは右だけ。理屈で納得させる。">
    <div ref={ref} className="stage-wrap split">
      <figure><Player mode="css" light={light} /><figcaption>CSS box-shadow</figcaption></figure>
      <figure><Player mode={backend} light={light} /><figcaption>Ukibori</figcaption></figure>
    </div>
  </Shell>;
}

createRoot(document.getElementById("root")!).render(variant === "b" ? <Night /> : variant === "c" ? <Compare /> : <Sundial />);
