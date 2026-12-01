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

/**
 * The pointer is a lamp held above the stage: a finite-position light whose
 * pool follows the cursor. The shadow direction is aimed from the stage
 * centre toward the lamp so shading and shadows agree.
 */
function usePointerLamp(height: number): { light: LightVector; position: { x: number; y: number; z: number }; ref: React.RefObject<HTMLDivElement | null> } {
  const ref = useRef<HTMLDivElement>(null);
  const [position, setPosition] = useState({ x: 240, y: 150, z: height });
  const [size, setSize] = useState({ w: 1120, h: 600 });
  useEffect(() => {
    let frame = 0;
    let orbiting = !matchMedia("(prefers-reduced-motion: reduce)").matches;
    let pending: { x: number; y: number } | null = null;
    const start = performance.now();
    const rect = () => ref.current?.getBoundingClientRect();
    const tick = (now: number) => {
      const r = rect();
      if (r) setSize(current => current.w === r.width && current.h === r.height ? current : { w: r.width, h: r.height });
      if (orbiting && r) {
        const t = (now - start) / 1000 * 0.45 - 2.4;
        pending = { x: r.width / 2 + Math.cos(t) * r.width * 0.36, y: r.height / 2 + Math.sin(t) * r.height * 0.36 };
      }
      if (pending) { const next = pending; pending = null; setPosition({ ...next, z: height }); }
      frame = orbiting ? requestAnimationFrame(tick) : 0;
    };
    const move = (event: PointerEvent) => {
      const r = rect();
      if (!r) return;
      orbiting = false;
      pending = { x: event.clientX - r.left, y: event.clientY - r.top };
      if (!frame) frame = requestAnimationFrame(now => { frame = 0; tick(now); });
    };
    frame = requestAnimationFrame(tick);
    window.addEventListener("pointermove", move);
    return () => { cancelAnimationFrame(frame); window.removeEventListener("pointermove", move); };
  }, [height]);
  return { ref, position, light: { x: position.x - size.w / 2, y: position.y - size.h / 2, z: position.z } };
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

const INSET = { kind: "smooth", mode: "inset" } as const;
const DOME = { kind: "concave", mode: "raised" } as const;
const TOP = 8;

/** A grid of round holes as one path, for the speaker grille. */
function grillePath(columns: number, rows: number, pitch: number, r: number): string {
  let d = "";
  for (let y = 0; y < rows; y++) for (let x = 0; x < columns; x++) {
    const cx = pitch / 2 + x * pitch, cy = pitch / 2 + y * pitch;
    d += `M${cx - r} ${cy}a${r} ${r} 0 1 0 ${r * 2} 0a${r} ${r} 0 1 0 ${-r * 2} 0Z`;
  }
  return d;
}
const GRILLE = { kind: "svgPath" as const, d: grillePath(9, 5, 12, 3.4), viewBox: [0, 0, 108, 60] as const };

function Key({ index, on, toggle }: { index: number; on: boolean; toggle: () => void }) {
  const [pressed, setPressed] = useState(false);
  const p = useSurfaceProgress(pressed ? 1 : on ? 0.3 : 0, { durationMs: 110 });
  const accent = index % 4 === 3;
  return <div className="key-cell">
    <Surface sceneId={`led-${index}`} className="led" material={on ? (accent ? "amber" : "cyan") : "dark"}
      elevation={TOP - 4} thickness={2} bevelWidth={1.5} aria-hidden="true" />
    <Surface as="button" type="button" sceneId={`key-${index}`} className="key" material={accent ? "capAccent" : "cap"}
      elevation={TOP - 4} thickness={14 - 7 * p} bevelWidth={9} aria-pressed={on}
      aria-label={`Step ${index + 1}`} onClick={toggle}
      onPointerDown={() => setPressed(true)} onPointerUp={() => setPressed(false)} onPointerLeave={() => setPressed(false)} />
  </div>;
}

function Knob({ id, label, angle }: { id: string; label: string; angle: number }) {
  const rad = (angle - 90) * Math.PI / 180;
  return <div className="knob-cell">
    <Surface sceneId={`${id}-skirt`} className="knob-skirt" material="keycapDark" elevation={TOP} thickness={3} bevelWidth={3} aria-hidden="true" />
    <Surface sceneId={id} className="knob" material="alu" elevation={TOP + 3} thickness={16} bevelWidth={7}
      role="slider" aria-label={label} aria-valuenow={angle} tabIndex={0} />
    <Surface sceneId={`${id}-dot`} className="knob-dot" material="amber" elevation={TOP + 19} thickness={1} bevelWidth={1} aria-hidden="true"
      style={{ left: `calc(50% + ${Math.cos(rad) * 21}px - 3px)`, top: `calc(41px + ${Math.sin(rad) * 21}px - 3px)` }} />
    <span>{label}</span>
  </div>;
}

function Night() {
  const { light, position, ref } = usePointerLamp(420);
  const [steps, setSteps] = useState(() => [true, false, false, true, false, true, false, true]);
  const dark = { r: 0.02, g: 0.02, b: 0.02 };
  const materials: Record<string, Material> = {
    chassis: { baseColor: { r: 0.42, g: 0.44, b: 0.47 }, roughness: 0.44, metallic: 1, grain: { scale: 1.4, strength: 0.7, seed: 7, stretch: 48 } },
    floor: { baseColor: { r: 0.022, g: 0.021, b: 0.02 }, roughness: 0.5, metallic: 0, grain: { scale: 3, strength: 0.1, seed: 11 } },
    well: { baseColor: { r: 0.012, g: 0.014, b: 0.018 }, roughness: 0.85, metallic: 0 },
    alu: { baseColor: { r: 0.9, g: 0.91, b: 0.92 }, roughness: 0.3, metallic: 1, grain: { scale: 1.2, strength: 0.4, seed: 3, stretch: 24, axis: "y" } },
    cap: { baseColor: { r: 0.62, g: 0.6, b: 0.55 }, roughness: 0.42, metallic: 0 },
    capAccent: { baseColor: { r: 0.8, g: 0.2, b: 0.03 }, roughness: 0.38, metallic: 0 },
    keycapDark: { baseColor: { r: 0.03, g: 0.032, b: 0.036 }, roughness: 0.5, metallic: 0 },
    glass: { baseColor: { r: 0.004, g: 0.006, b: 0.008 }, roughness: 0.55, metallic: 0 },
    dark: { baseColor: dark, roughness: 0.6, metallic: 0 },
    cyan: { baseColor: dark, roughness: 0.5, metallic: 0, emissive: { r: 0.15, g: 3.2, b: 6 } },
    amber: { baseColor: dark, roughness: 0.5, metallic: 0, emissive: { r: 6, g: 1.6, b: 0.12 } },
    readout: { baseColor: dark, roughness: 0.5, metallic: 0, emissive: { r: 0.2, g: 2.6, b: 1.2 } },
  };
  return <Shell id="b" title="B — 夜の機材" note="アルマイトの筐体、削り出しのノブ、沈むキー。光を動かすとハイライトが金属の上を走る。">
    <div ref={ref} className="stage-wrap">
      <Ukibori backend={backend} materials={materials} light={light} lightPosition={position} intensity={5}
        lightColor={{ r: 1, g: 0.9, b: 0.74 }} environment={{ intensity: 0.1, diffuseIntensity: 0.3, specularIntensity: 1 }} angularRadius={0.04}
        shadow={{ samples: 8, reconstruction: { enabled: true } }}
        compositing={{ emissive: { illumination: { intensity: 2.2, radius: 120 }, bloom: { intensity: 0.9, radius: 30, threshold: 1 }, quality: 4 } }}
        basePlaneColor="#0c0c0d" margin={0} className="stage" style={{ background: "#0c0c0d" }}>
        <Surface sceneId="floor" className="floor" material="floor" elevation={0} thickness={0} profile={{ kind: "flat" }} aria-hidden="true" />
        <p className="kicker">UKIBORI — 2.5D PHYSICAL UI FOR REACT</p>
        <p className="lede">Real buttons.<br />Real light.</p>
        {/* Scene order matters: the chassis registers first, insets carve it, raised parts follow. */}
        <div className="panel">
          <Surface sceneId="chassis" className="chassis" material="chassis" elevation={0} thickness={TOP} bevelWidth={5} aria-hidden="true" />
          <Surface sceneId="well" className="well" material="well" elevation={TOP} thickness={4} bevelWidth={4} profile={INSET} aria-hidden="true" />
          <Surface sceneId="display" className="display" material="glass" elevation={TOP} thickness={3} bevelWidth={3} profile={INSET} aria-hidden="true" />
          <Surface sceneId="grille" className="grille" shape={GRILLE} material="well" elevation={TOP} thickness={5} profile={INSET} aria-hidden="true" />
          <UkiboriText text="UKIBORI R-1" className="badge" material="chassis" elevation={TOP} thickness={1.6} profile={INSET} />
          {["tl", "tr", "bl", "br"].map(corner => <Surface key={corner} sceneId={`screw-${corner}`} className={`screw ${corner}`}
            material="alu" elevation={TOP - 1} thickness={3} bevelWidth={7} profile={DOME} aria-hidden="true" />)}
          <UkiboriText text="120 BPM" className="readout" material="readout" elevation={TOP - 3} thickness={0.6} />
          <div className="knobs">
            <Knob id="knob-cutoff" label="CUTOFF" angle={-40} />
            <Knob id="knob-decay" label="DECAY" angle={70} />
          </div>
          <div className="keys" role="group" aria-label="Step sequencer">
            {steps.map((on, index) => <Key key={index} index={index} on={on}
              toggle={() => setSteps(current => current.map((value, i) => i === index ? !value : value))} />)}
          </div>
        </div>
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
