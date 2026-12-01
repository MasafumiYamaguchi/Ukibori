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
import type { UkiboriDom } from "ukibori-dom";
import "./style.css";

const query = new URLSearchParams(location.search);
const variant = (query.get("v") ?? "a").toLowerCase();
const backend = (query.get("backend") ?? "auto") as UkiboriBackend;
/** ?finish=off | ao | aa switches the finishing passes for comparison. */
const finishMode = query.get("finish") ?? "on";
function finish(ambientOcclusion: { radius: number; intensity: number }) {
  if (finishMode === "off") return undefined;
  return { ...(finishMode !== "aa" ? { ambientOcclusion } : {}), antialias: finishMode !== "ao" };
}

/**
 * ?profile=1 shows GPU pass timings (timestamp queries, where the browser
 * allows them). "presentation" covers finishing, effects and presentation.
 */
const profiling = query.has("profile");
function useProfile() {
  const layer = useRef<UkiboriDom | null>(null);
  const [text, setText] = useState("");
  useEffect(() => {
    if (!profiling) return;
    const id = setInterval(() => {
      const state = layer.current?.debugState();
      if (!state) return;
      const size = state.renderSize ? `${state.renderSize.width}×${state.renderSize.height}` : "—";
      const timing = state.gpuFrame?.gpuTiming;
      const passes = timing?.status === "ok"
        ? Object.entries(timing.passGpuMs).map(([stage, ms]) => `${stage} ${ms.toFixed(2)}`).join(" · ") + ` · total ${timing.totalGpuMs?.toFixed(2) ?? "—"} ms`
        : state.backend === "webgpu" ? `GPU timing ${timing?.status ?? "pending"}${timing?.reason ? ` (${timing.reason})` : ""}` : `host ${state.lastRenderMs.toFixed(1)} ms`;
      setText(`${state.backend} · ${size} · finish ${finishMode} · ${passes}`);
    }, 250);
    return () => clearInterval(id);
  }, []);
  return {
    props: { gpuProfiling: profiling, onReady: (next: UkiboriDom | null) => { layer.current = next; } },
    hud: profiling ? <pre className="profile" aria-live="off">{text || "measuring…"}</pre> : null,
  };
}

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
function usePointerLamp(height: number, shadowHeight = height): { light: LightVector; position: { x: number; y: number; z: number }; ref: React.RefObject<HTMLDivElement | null> } {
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
  return { ref, position, light: { x: position.x - size.w / 2, y: position.y - size.h / 2, z: shadowHeight } };
}

function Shell({ id, title, note, children }: { id: string; title: string; note: string; children: ReactNode }) {
  return <main className={`rough rough-${id}`}>
    <nav aria-label="Rough directions">
      {[["a", "A 日時計"], ["b", "B ポケット機材"], ["c", "C 見比べる"]].map(([key, label]) =>
        <a key={key} href={`?v=${key}`} aria-current={key === id ? "page" : undefined}>{label}</a>)}
    </nav>
    {children}
    <footer><strong>{title}</strong><span>{note}</span></footer>
  </main>;
}

/* ── A: Sundial ─────────────────────────────────────────────────────────── */

function Sundial() {
  const { light, ref } = usePointerLight(0.32);
  const profile = useProfile();
  const materials: Record<string, Material> = {
    porcelain: { baseColor: { r: 0.86, g: 0.84, b: 0.8 }, roughness: 0.62, metallic: 0 },
    vermilion: { baseColor: { r: 0.72, g: 0.1, b: 0.05 }, roughness: 0.45, metallic: 0 },
  };
  const pegs = [10, 18, 28, 40, 56];
  return <Shell id="a" title="A — 日時計" note="カーソルが太陽。低い光で長い影を引き、文字そのものを主役にする。静かで工芸的。">
    <div ref={ref} className="stage-wrap">
      {profile.hud}
      <Ukibori backend={backend} {...profile.props} materials={materials} light={light} intensity={2.6}
        environment={{ intensity: 0.5 }} angularRadius={0.03}
        shadow={{ samples: 8, maxDistance: 420, reconstruction: { enabled: true } }}
        compositing={{ finish: finish({ radius: 8, intensity: 0.7 }) }}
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

/* ── B: Pocket hardware ─────────────────────────────────────────────────── */

const INSET = { kind: "smooth", mode: "inset" } as const;
const TOP = 12;

/** A grid of round holes as one path, for the speaker perforation. */
function grillePath(columns: number, rows: number, pitch: number, r: number): string {
  let d = "";
  for (let y = 0; y < rows; y++) for (let x = 0; x < columns; x++) {
    const cx = pitch / 2 + x * pitch, cy = pitch / 2 + y * pitch;
    d += `M${cx - r} ${cy}a${r} ${r} 0 1 0 ${r * 2} 0a${r} ${r} 0 1 0 ${-r * 2} 0Z`;
  }
  return d;
}
const GRILLE = { kind: "svgPath" as const, d: grillePath(24, 5, 8, 1.7), viewBox: [0, 0, 192, 40] as const };
const ACCENT_KEY = 2;

/* Knob artwork. Every part is an SVG path in a 100-unit box centred on (50, 50);
   rotation is baked into the coordinates because the physical layer does not
   follow CSS transforms. */
const BOX = [0, 0, 100, 100] as const;
const polar = (r: number, degrees: number) => {
  const a = (degrees - 90) * Math.PI / 180;
  return `${(50 + Math.cos(a) * r).toFixed(2)} ${(50 + Math.sin(a) * r).toFixed(2)}`;
};
/** Knurled grip: a ring of flat-topped teeth. */
function knurlPath(teeth: number, outer: number, inner: number): string {
  const step = 360 / teeth;
  let d = "";
  for (let i = 0; i < teeth; i++) {
    const a = i * step;
    d += `${i === 0 ? "M" : "L"}${polar(outer, a)}L${polar(outer, a + step * 0.42)}L${polar(inner, a + step * 0.58)}L${polar(inner, a + step)}`;
  }
  return `${d}Z`;
}
/** A radial bar from r0 to r1, `width` wide, pointing at `degrees`. */
function barPath(degrees: number, r0: number, r1: number, width: number): string {
  const a = (degrees - 90) * Math.PI / 180, nx = -Math.sin(a) * width / 2, ny = Math.cos(a) * width / 2;
  const at = (r: number, sign: number) => `${(50 + Math.cos(a) * r + nx * sign).toFixed(2)} ${(50 + Math.sin(a) * r + ny * sign).toFixed(2)}`;
  return `M${at(r0, 1)}L${at(r1, 1)}L${at(r1, -1)}L${at(r0, -1)}Z`;
}
/** Scale ticks engraved around the knob, longer at both ends and the centre. */
function ticksPath(count: number, from: number, to: number): string {
  let d = "";
  for (let i = 0; i < count; i++) {
    const major = i === 0 || i === count - 1 || i === (count - 1) / 2;
    d += barPath(from + (to - from) * i / (count - 1), 39, major ? 48 : 45, major ? 1.8 : 1.2);
  }
  return d;
}
const circle = (r: number) => `M${50 - r} 50a${r} ${r} 0 1 0 ${r * 2} 0a${r} ${r} 0 1 0 ${-r * 2} 0Z`;
const KNURL = { kind: "svgPath" as const, d: knurlPath(32, 31, 28.6), viewBox: BOX };
const TICKS = { kind: "svgPath" as const, d: ticksPath(11, -135, 135), viewBox: BOX };
const FLANGE = { kind: "svgPath" as const, d: circle(32.2), viewBox: BOX };
const CROWN = { kind: "svgPath" as const, d: circle(27), viewBox: BOX };
const DISH = { kind: "svgPath" as const, d: circle(18), viewBox: BOX };
const LINEAR = { kind: "linear", mode: "raised" } as const;
const DISHED = { kind: "smooth", mode: "inset" } as const;

function Key({ index, on, toggle }: { index: number; on: boolean; toggle: () => void }) {
  const [pressed, setPressed] = useState(false);
  const p = useSurfaceProgress(pressed ? 1 : on ? 0.3 : 0, { durationMs: 110 });
  const height = 9 - 5 * p;
  const material = index === ACCENT_KEY ? "orange" : "black";
  return <div className="key-cell">
    <Surface sceneId={`led-well-${index}`} className="led-well" material="hole" elevation={TOP} thickness={1.6} bevelWidth={1.5} profile={INSET} aria-hidden="true" />
    <Surface sceneId={`led-${index}`} className="led" material={on ? "ledOn" : "ledOff"}
      elevation={TOP - 1.6} thickness={1} bevelWidth={1} aria-hidden="true" />
    <Surface as="button" type="button" sceneId={`key-${index}`} className="key" material={material}
      elevation={TOP - 3} thickness={height} bevelWidth={2} profile={LINEAR} aria-pressed={on}
      aria-label={`Step ${index + 1}`} onClick={toggle}
      onPointerDown={() => setPressed(true)} onPointerUp={() => setPressed(false)} onPointerLeave={() => setPressed(false)} />
    {/* A shallow dish carved into the key top; it rides with the key. */}
    <Surface sceneId={`key-dish-${index}`} className="key-dish" material={material}
      elevation={TOP - 3 + height} thickness={0.9} bevelWidth={9} profile={DISHED} aria-hidden="true" />
  </div>;
}

function Knob({ id, label, angle, accent = false }: { id: string; label: string; angle: number; accent?: boolean }) {
  const grip = accent ? "orange" : "knurl";
  const pointer = { kind: "svgPath" as const, d: barPath(angle, 4, 26, 3), viewBox: BOX };
  const part = { className: "knob-part", "aria-hidden": true } as const;
  return <div className="knob-cell">
    <Surface sceneId={`${id}-ticks`} {...part} shape={TICKS} material="seam" elevation={TOP} thickness={1} profile={INSET} />
    <Surface sceneId={`${id}-flange`} {...part} shape={FLANGE} material="seam" elevation={TOP} thickness={1.5} bevelWidth={1} />
    <Surface sceneId={id} className="knob-part knob" shape={KNURL} material={grip} elevation={TOP + 1.5} thickness={24} bevelWidth={1}
      role="slider" aria-label={label} aria-valuenow={angle} tabIndex={0} />
    <Surface sceneId={`${id}-crown`} {...part} shape={CROWN} material={accent ? "orange" : "crown"} elevation={TOP + 25.5} thickness={2.5} bevelWidth={2.5} profile={LINEAR} />
    {!accent && <Surface sceneId={`${id}-dish`} {...part} shape={DISH} material="black" elevation={TOP + 28} thickness={1.4} bevelWidth={2} profile={INSET} />}
    <Surface sceneId={`${id}-pointer`} {...part} shape={pointer} material="white" elevation={accent ? TOP + 28 : TOP + 26.6} thickness={accent ? 0.8 : 1} bevelWidth={0.5} />
    <span>{label}</span>
  </div>;
}

function Night() {
  const { light, position, ref } = usePointerLamp(900, 300);
  const profile = useProfile();
  const [steps, setSteps] = useState(() => [true, true, false, true, false, true, false]);
  const dark = { r: 0.02, g: 0.02, b: 0.02 };
  const materials: Record<string, Material> = {
    body: { baseColor: { r: 0.66, g: 0.67, b: 0.69 }, roughness: 0.55, metallic: 0, grain: { scale: 1.3, strength: 0.22, seed: 7 } },
    seam: { baseColor: { r: 0.42, g: 0.43, b: 0.45 }, roughness: 0.7, metallic: 0 },
    recess: { baseColor: { r: 0.55, g: 0.56, b: 0.58 }, roughness: 0.6, metallic: 0 },
    crown: { baseColor: { r: 0.74, g: 0.75, b: 0.77 }, roughness: 0.3, metallic: 0 },
    knurl: { baseColor: { r: 0.6, g: 0.61, b: 0.63 }, roughness: 0.36, metallic: 0 },
    black: { baseColor: { r: 0.018, g: 0.018, b: 0.02 }, roughness: 0.5, metallic: 0 },
    white: { baseColor: { r: 0.9, g: 0.9, b: 0.9 }, roughness: 0.5, metallic: 0 },
    orange: { baseColor: { r: 0.9, g: 0.2, b: 0.02 }, roughness: 0.42, metallic: 0 },
    glass: { baseColor: { r: 0.004, g: 0.004, b: 0.005 }, roughness: 0.5, metallic: 0 },
    hole: { baseColor: dark, roughness: 0.9, metallic: 0 },
    ledOff: { baseColor: { r: 0.25, g: 0.25, b: 0.26 }, roughness: 0.6, metallic: 0 },
    ledOn: { baseColor: dark, roughness: 0.5, metallic: 0, emissive: { r: 5, g: 1.1, b: 0.3 } },
    readout: { baseColor: dark, roughness: 0.5, metallic: 0, emissive: { r: 1.6, g: 1.6, b: 1.6 } },
  };
  return <Shell id="b" title="B — ポケット機材" note="ビーズブラストのアルミに黒いキーとオレンジ 1 色。硬い光が長い影を引き、キーは本物の button として沈む。">
    <div ref={ref} className="stage-wrap">
      {profile.hud}
      <Ukibori backend={backend} {...profile.props} materials={materials} light={light} lightPosition={position} intensity={1.9}
        environment={{ intensity: 0.6, specularIntensity: 0.12 }} angularRadius={0.018}
        shadow={{ samples: 8, maxDistance: 320, reconstruction: { enabled: true } }}
        compositing={{ finish: finish({ radius: 10, intensity: 0.9 }),
          emissive: { illumination: { intensity: 0.12, radius: 20 }, bloom: { intensity: 0.25, radius: 8, threshold: 1 }, quality: 4 } }}
        basePlaneColor="#bcc0c6" margin={0} className="stage" style={{ background: "#bcc0c6" }}>
        <p className="kicker">UKIBORI — 2.5D PHYSICAL UI FOR REACT</p>
        <p className="lede">Real buttons. Real light.</p>
        {/* Scene order matters: the body registers first, insets carve it, raised parts follow. */}
        <div className="panel">
          <Surface sceneId="body" className="body" material="body" elevation={0} thickness={TOP - 2} bevelWidth={1} aria-hidden="true" />
          {/* The top face meets the sides in a 45-degree chamfer that catches the light. */}
          <Surface sceneId="body-top" className="body" material="body" elevation={TOP - 2} thickness={2} bevelWidth={2} profile={LINEAR} aria-hidden="true" />
          {["h", "v1", "v2", "v3", "v4"].map(line => <Surface key={line} sceneId={`seam-${line}`} className={`seam ${line}`}
            material="seam" elevation={TOP} thickness={1} bevelWidth={0.6} profile={INSET} aria-hidden="true" />)}
          <Surface sceneId="recess" className="recess" material="recess" elevation={TOP} thickness={3} bevelWidth={2} profile={INSET} aria-hidden="true" />
          <Surface sceneId="display" className="display" material="glass" elevation={TOP} thickness={1.5} bevelWidth={1.5} profile={INSET} aria-hidden="true" />
          <Surface sceneId="grille" className="grille" shape={GRILLE} material="hole" elevation={TOP} thickness={4} profile={INSET} aria-hidden="true" />
          <span className="badge">UKIBORI R-1</span>
          <UkiboriText text="120 BPM" className="readout" material="readout" elevation={TOP - 1.5} thickness={0.4} />
          <div className="knobs">
            <Knob id="knob-cutoff" label="CUTOFF" angle={-45} />
            <Knob id="knob-decay" label="DECAY" angle={-45} />
            <Knob id="knob-mix" label="MIX" angle={20} accent />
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
    compositing={{ finish: finish({ radius: 8, intensity: 0.8 }) }}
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
