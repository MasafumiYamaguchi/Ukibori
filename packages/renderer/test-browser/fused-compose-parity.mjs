import { createCatalog } from './catalog.mjs';

// Fused height composition vs the five per-output modules: HeightPass now
// resolves the owners once (owners pass: height / objectId / casterHeight)
// and derives coverage / materialId from that objectId (attributes pass).
// The five historical per-output modules (`COMPOSE_*_WGSL`, one owner search
// each) are dispatched here as the reference over the SAME maskMeta, mask
// SDF workspace and band, and every output must match BIT FOR BIT (u32
// views, so -0 / NaN payloads count too). Covers every catalog scene at its
// DPR, partial bands with full / odd / empty candidate bins, and a frame
// large enough to take the limit-split chunk path. All readbacks are TEST
// ONLY.

const OUTPUTS = [
  ['height', 'COMPOSE_HEIGHT_WGSL'],
  ['coverage', 'COMPOSE_COVERAGE_WGSL'],
  ['objectId', 'COMPOSE_OBJECT_ID_WGSL'],
  ['materialId', 'COMPOSE_MATERIAL_ID_WGSL'],
  ['casterHeight', 'COMPOSE_CASTER_HEIGHT_WGSL'],
];
const STAGE = 0x4; // GPUShaderStage.COMPUTE
const SCENE_MIN_SIZES = [128, 128, 32, 4, 64];

export async function runFusedComposeParity(api, device) {
  const check = (ok, message) => { if (!ok) throw new Error(`fused compose: ${message}`); };
  const catalog = createCatalog(api);

  // Reference pipelines: the historical layout (full scene group + uniform,
  // maskMeta, workspace, ONE output), one per output module.
  const sceneLayout = device.createBindGroupLayout({
    entries: SCENE_MIN_SIZES.map((minBindingSize, binding) => ({
      binding, visibility: STAGE, buffer: { type: 'read-only-storage', minBindingSize },
    })),
  });
  const passLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: STAGE, buffer: { type: 'uniform', minBindingSize: 16 } },
      { binding: 1, visibility: STAGE, buffer: { type: 'read-only-storage', minBindingSize: 4 } },
      { binding: 2, visibility: STAGE, buffer: { type: 'read-only-storage' } },
      { binding: 3, visibility: STAGE, buffer: { type: 'storage' } },
    ],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [sceneLayout, passLayout] });
  const pipelines = OUTPUTS.map(([, name]) => device.createComputePipeline({
    layout, compute: { module: device.createShaderModule({ code: api[name], label: name }), entryPoint: 'main' },
  }));
  const uniform = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const maxWorkgroups = device.limits.maxComputeWorkgroupsPerDimension;

  async function readU32(buffer, byteLength) {
    const staging = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, staging, 0, byteLength);
      device.queue.submit([encoder.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      const values = new Uint32Array(staging.getMappedRange().slice(0));
      staging.unmap();
      return values;
    } finally { staging.destroy(); }
  }

  /**
   * Run the five reference modules over rows [y0, y1] into copies of the
   * fused outputs (so retained texels outside the band compare too), with
   * the pass's own maskMeta / workspace of that dispatch.
   */
  async function reference(pass, bindings, y0, y1) {
    const snapshot = pass.getSnapshot();
    const { renderWidth: width, totalMaskCells } = snapshot.lastDispatch;
    const outputs = snapshot.outputs;
    const byteLength = outputs.height.byteLength;
    const copies = OUTPUTS.map(([key]) => {
      const copy = device.createBuffer({ size: Math.max(16, outputs[key].buffer.size), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(outputs[key].buffer, 0, copy, 0, byteLength);
      device.queue.submit([encoder.finish()]);
      return copy;
    });
    const sceneGroup = device.createBindGroup({
      layout: sceneLayout,
      entries: [bindings.header, bindings.surfaces, bindings.masks, bindings.maskPixels, bindings.materials]
        .map((b, binding) => ({ binding, resource: { buffer: b.buffer } })),
    });
    const groups = copies.map((copy) => device.createBindGroup({
      layout: passLayout,
      entries: [
        { binding: 0, resource: { buffer: uniform } },
        { binding: 1, resource: { buffer: pass.allocations.get('maskMeta') } },
        { binding: 2, resource: { buffer: pass.allocations.get('maskWorkspace') } },
        { binding: 3, resource: { buffer: copy } },
      ],
    }));
    const full = y0 === 0 && y1 === snapshot.lastDispatch.renderHeight - 1;
    const rowsPerChunk = Math.max(1, Math.floor((maxWorkgroups * 64) / width));
    for (let start = y0; start <= y1; start += rowsPerChunk) {
      const end = Math.min(y1, start + rowsPerChunk - 1);
      const texels = (end - start + 1) * width;
      const single = full && start === y0 && end === y1;
      // single full-frame dispatch: the regionEnd = 0 sentinel path
      device.queue.writeBuffer(uniform, 0, new Uint32Array([totalMaskCells, 64, start * width, single ? 0 : (start * width + texels)]));
      const encoder = device.createCommandEncoder();
      for (let i = 0; i < OUTPUTS.length; i++) {
        const computePass = encoder.beginComputePass();
        computePass.setPipeline(pipelines[i]);
        computePass.setBindGroup(0, sceneGroup);
        computePass.setBindGroup(1, groups[i]);
        computePass.dispatchWorkgroups(Math.ceil(texels / 64));
        computePass.end();
      }
      device.queue.submit([encoder.finish()]);
    }
    const values = {};
    for (let i = 0; i < OUTPUTS.length; i++) {
      values[OUTPUTS[i][0]] = await readU32(copies[i], byteLength);
      copies[i].destroy();
    }
    return values;
  }

  async function fused(pass) {
    const outputs = pass.getOutputs();
    const values = {};
    for (const [key] of OUTPUTS) values[key] = await readU32(outputs[key].buffer, outputs[key].byteLength);
    return values;
  }

  let compared = 0, texels = 0, owned = 0, casterDiffers = 0;
  async function compare(label, pass, bindings, y0, y1) {
    const expected = await reference(pass, bindings, y0, y1);
    const actual = await fused(pass);
    for (const [key] of OUTPUTS) {
      const a = actual[key], e = expected[key];
      check(a.length === e.length, `${label} ${key} extent ${a.length} vs ${e.length}`);
      for (let i = 0; i < a.length; i++) {
        if (a[i] !== e[i]) throw new Error(`fused compose: ${label} ${key}[${i}] fused 0x${a[i].toString(16)} vs per-output 0x${e[i].toString(16)}`);
      }
    }
    compared += 1;
    texels += actual.objectId.length;
    for (let i = 0; i < actual.objectId.length; i++) {
      if (actual.objectId[i] !== 0xffffffff) owned += 1;
      if (actual.height[i] !== actual.casterHeight[i]) casterDiffers += 1;
    }
  }

  const scenes = [];
  for (const fixture of [...catalog.computeFixtures, ...catalog.presentationFixtures]) {
    if (fixture.scene !== undefined) scenes.push({ label: fixture.id, scene: fixture.scene, dpr: fixture.dpr ?? 1 });
    for (const [i, frame] of (fixture.renders ?? []).entries()) {
      scenes.push({ label: `${fixture.id}#${i}`, scene: frame.scene, dpr: frame.dpr ?? 1 });
    }
  }

  device.pushErrorScope('validation');
  let scopeOpen = true;
  const uploader = new api.SceneUploader(device);
  const pass = new api.HeightPass(device);
  try {
    for (const { label, scene, dpr } of scenes) {
      const encoded = api.encodeScene(scene, dpr);
      uploader.upload(encoded);
      const bindings = uploader.getBindings();
      const rows = api.parseHeader(encoded.bytes).renderHeight;
      pass.dispatch(encoded, bindings, { forceMaskSdf: true });
      check(pass.getSnapshot().lastDispatch.composePasses === 2, `${label} composePasses`);
      await compare(`${label} full`, pass, bindings, 0, rows - 1);
      // partial bands (#32): every candidate, the odd ones, none
      const count = scene.surfaces.length;
      const all = Array.from({ length: count }, (_, i) => i);
      const bands = [[0, Math.floor((rows - 1) / 2)], [Math.floor(rows / 3), Math.floor((2 * rows) / 3)], [rows - 1, rows - 1]];
      for (const [bi, [y0, y1]] of bands.entries()) {
        const candidates = [all, all.filter((i) => i % 2 === 1), []][bi];
        pass.dispatch(encoded, bindings, { region: { y0, y1 }, candidates });
        await compare(`${label} band ${y0}..${y1} (${candidates.length} candidates)`, pass, bindings, y0, y1);
      }
    }

    // Limit-split path: more than maxComputeWorkgroupsPerDimension * 64
    // texels forces sequential row-band chunks of both compose passes.
    const big = scenes.find((s) => s.label.includes('mask')) ?? scenes[0];
    const side = Math.ceil(Math.sqrt(maxWorkgroups * 64 * 1.05));
    const bigScene = api.createScene({ ...big.scene, width: side, height: side });
    const bigEncoded = api.encodeScene(bigScene, 1);
    uploader.upload(bigEncoded);
    const bigBindings = uploader.getBindings();
    const stats = pass.dispatch(bigEncoded, bigBindings, { forceMaskSdf: true });
    check(stats.submissions > 1, `limit-split frame did not chunk (submissions ${stats.submissions})`);
    await compare(`limit-split ${side}x${side}`, pass, bigBindings, 0, side - 1);

    const error = await device.popErrorScope();
    scopeOpen = false;
    check(error === null, `validation error: ${error?.message}`);
  } finally {
    if (scopeOpen) await device.popErrorScope().catch(() => null);
    uploader.dispose();
    pass.dispose();
    uniform.destroy();
  }
  check(owned > 0 && casterDiffers > 0, `coverage too thin (owned ${owned}, caster != height ${casterDiffers})`);
  return { scenes: scenes.length, compared, texels, owned, casterDiffers };
}
