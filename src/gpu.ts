import { kernel } from "./kernel.js";
import { raster } from "./raster.js";
import { micro } from "./micro.js";
import { perTile } from "./perTile.js";
import type { Scene, Camera } from "./scene.js";
export type Options = {
  stride?: number;
  compensate?: boolean;
  degree: number;
  alpha: number;
  minRadius: number;
  dropBits: number;
  half: boolean;
  profile: "mobile" | "desktop" | "reference";
};
export function defaults(mobile = false): Options {
  return {
    degree: mobile ? 1 : 3,
    alpha: mobile ? 2 / 255 : 1 / 255,
    minRadius: mobile ? 0.6 : 0,
    dropBits: mobile ? 10 : 0,
    half: mobile,
    profile: mobile ? "mobile" : "desktop",
  };
}
export async function createGPU(
  canvas: HTMLCanvasElement,
  s: Scene,
  o: Options,
  onError: (e: string) => void,
  variant: "auto" | "shared" | "micro" | "perTile" = "auto",
  sampleInterval = 8,
) {
  const adapter = await navigator.gpu?.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) throw Error("WebGPU unavailable");
  if (variant === "auto")
    variant = adapter.info?.architecture === "gen-9" ? "micro" : "shared";
  const n = s.data.length / 12,
    lim = adapter.limits;
  const cap = Math.min(
    Math.floor(lim.maxStorageBufferBindingSize / 16),
    Math.max(262144, n * (o.profile === "mobile" ? 3 : 5)),
  );
  const max = Math.max(s.data.byteLength, n * 64, s.sh.byteLength, cap * 16);
  if (max > lim.maxStorageBufferBindingSize || cap < n)
    throw Error("GPU buffer limit. Reduce scene or SH degree");
  const timer = adapter.features.has("timestamp-query");
  const d = await adapter.requestDevice({
    requiredFeatures: timer ? ["timestamp-query"] : [],
    requiredLimits: {
      maxStorageBufferBindingSize: Math.max(134217728, max),
      maxBufferSize: Math.max(268435456, max),
    },
  });
  try {
    d.onuncapturederror = (e) => onError(e.error.message);
    const ctx = canvas.getContext("webgpu")!;
    const module = d.createShaderModule({
      code:
        variant === "perTile"
          ? kernel.replace(
              "let groups=total+stats[2];",
              "let groups=(total+stats[2])*16u;",
            ) + perTile
          : kernel + (variant === "micro" ? micro : raster),
    });
    const errors = (await module.getCompilationInfo()).messages.filter(
      (m) => m.type === "error",
    );
    if (errors.length)
      throw Error(errors.map((x) => x.lineNum + " " + x.message).join("\n"));
    const U = GPUBufferUsage;
    const buf = (size: number, usage = U.STORAGE | U.COPY_DST) =>
      d.createBuffer({ size, usage });
    const uni = (size: number) => buf(size, U.UNIFORM | U.COPY_DST);
    const fixed = [
      uni(112),
      buf(n * 48),
      buf(s.sh.byteLength),
      buf(n * 64),
      buf(20),
      buf(cap * 16),
      buf(8),
      buf(324, U.STORAGE | U.COPY_SRC),
      buf(16),
    ];
    const put = (b: GPUBuffer, a: ArrayBufferView) =>
      d.queue.writeBuffer(
        b,
        0,
        a.buffer as ArrayBuffer,
        a.byteOffset,
        a.byteLength,
      );
    put(fixed[1], s.data);
    put(fixed[2], s.sh);
    const indirect = buf(324, U.INDIRECT | U.COPY_DST),
      read = buf(40, U.COPY_DST | U.MAP_READ);
    const query = timer
      ? d.createQuerySet({ type: "timestamp", count: 4 })
      : null;
    const times = query ? buf(32, U.QUERY_RESOLVE | U.COPY_SRC) : null;
    let gpuMs = 0,
      rasterMs = 0;
    const stages: Record<string, number[]> = {
      project: [0, 1, 2, 3, 4, 5],
      scan: [0, 4, 6, 7],
      scatter: [0, 1, 3, 4, 5],
      sortLocal: [4, 5, 6, 7],
      merge: [4, 5, 6, 7, 10],
      render: [0, 3, 4, 5, 7, 8, 9],
      compose: [0, 4, 7, 8, 9],
    };
    const pipelines = new Map<string, GPUComputePipeline>();
    await Promise.all(
      Object.keys(stages).map(async (entryPoint) =>
        pipelines.set(
          entryPoint,
          await d.createComputePipelineAsync({
            layout: "auto",
            compute: { module, entryPoint },
          }),
        ),
      ),
    );
    const levels: GPUBuffer[] = [];
    for (let w = 128; w < n; w *= 2) {
      const u = uni(16),
        a = levels.length % 2;
      put(u, new Uint32Array([w, cap * a, cap * (1 - a), 0]));
      levels.push(u);
    }
    const format = navigator.gpu.getPreferredCanvasFormat();
    ctx.configure({ device: d, format });
    const blit = d.createShaderModule({
      code: `
@vertex fn vs(@builtin(vertex_index)i:u32)->@builtin(position) vec4f{
return vec4f(array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3))[i],0,1);}
@group(0) @binding(0) var t:texture_2d<f32>;
@fragment fn fs(@builtin(position)p:vec4f)->@location(0) vec4f{return textureLoad(t,vec2i(p.xy),0);}`,
    });
    const present = d.createRenderPipeline({
      layout: "auto",
      vertex: { module: blit },
      fragment: { module: blit, targets: [{ format }] },
    });
    let tex: GPUTexture,
      bind: GPUBindGroup,
      last = "",
      layers = 0,
      reading = false,
      pairs = 0,
      tick = 0;
    const groups = new Map<string, GPUBindGroup>();
    let pending = Promise.resolve();
    const values = new Float32Array(28),
      ints = new Uint32Array(values.buffer);
    function draw(c: Camera, opt = o) {
      const eyes = c.baseline ? 2 : 1,
        W = canvas.width,
        H = canvas.height,
        w = Math.floor(W / eyes),
        key = [W, H, eyes, opt.profile].join("-");
      if (last !== key) {
        last = key;
        groups.clear();
        tex?.destroy();
        const tiles = Math.ceil(w / 32) * Math.ceil(H / 32);
        layers =
          opt.profile === "reference"
            ? 0
            : Math.min(
                tiles * 2,
                Math.floor((opt.profile === "mobile" ? 512 : 3072) / eyes),
              );
        for (const i of [4, 6, 8]) fixed[i].destroy();
        fixed[4] = buf(tiles * 20);
        fixed[6] = buf((Math.ceil(cap / 128) + tiles) * 8);
        fixed[8] = buf(Math.max(16, layers * 16384 * eyes));
        tex = d.createTexture({
          size: [W, H],
          format: "rgba8unorm",
          usage:
            GPUTextureUsage.STORAGE_BINDING |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC,
        });
        bind = d.createBindGroup({
          layout: present.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: tex.createView() }],
        });
      }
      const half = (c.baseline || 0) * 0.5,
        degree = Math.min(opt.degree, s.order);
      values.set([
        ...c.eye,
        s.radius * 0.001,
        ...c.right,
        half,
        ...c.up,
        half / (c.convergence || 1),
        ...c.forward,
        c.focal,
      ]);
      ints.set([w, H, n, cap], 16);
      values.set([opt.alpha, opt.minRadius, layers, +opt.half], 20);
      ints.set(
        [degree * (degree + 2), s.order * (s.order + 2), opt.dropBits, eyes],
        24,
      );
      put(fixed[0], values);
      const enc = d.createCommandEncoder();
      const poll = !reading && tick++ % Math.max(1, sampleInterval) === 0;
      enc.clearBuffer(fixed[4]);
      function run(name: string, dims?: number[], level = 0) {
        const pipe = pipelines.get(name)!,
          id = name + level;
        if (!groups.has(id))
          groups.set(
            id,
            d.createBindGroup({
              layout: pipe.getBindGroupLayout(0),
              entries: stages[name].map((binding) => ({
                binding,
                resource:
                  binding === 9
                    ? tex.createView()
                    : {
                        buffer: binding === 10 ? levels[level] : fixed[binding],
                      },
              })),
            }),
          );
        const timestampWrites =
          query &&
          poll &&
          (name === "project" || name === "compose" || name === "render")
            ? {
                querySet: query,
                ...(name === "render"
                  ? { beginningOfPassWriteIndex: 1, endOfPassWriteIndex: 2 }
                  : name === "project"
                    ? { beginningOfPassWriteIndex: 0 }
                    : { endOfPassWriteIndex: 3 }),
              }
            : undefined;
        const p = enc.beginComputePass({ timestampWrites });
        p.setPipeline(pipe);
        p.setBindGroup(0, groups.get(id)!);
        if (dims) p.dispatchWorkgroups(dims[0], dims[1], dims[2]);
        else
          p.dispatchWorkgroupsIndirect(
            indirect,
            name === "render" ? 24 : name === "merge" ? 36 + 12 * level : 12,
          );
        p.end();
      }
      const size = [
        Math.min(65535, Math.ceil(n / 128)),
        Math.ceil(n / 8388480),
      ];
      run("project", size);
      run("scan", [1]);
      enc.copyBufferToBuffer(fixed[7], 0, indirect, 0, 324);
      run("scatter", size);
      run("sortLocal");
      levels.forEach((_, i) => run("merge", undefined, i));
      run("render");
      run("compose", [Math.ceil(w / 8), Math.ceil(H / 8), eyes]);
      const p = enc.beginRenderPass({
        colorAttachments: [
          {
            view: ctx.getCurrentTexture().createView(),
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      p.setPipeline(present);
      p.setBindGroup(0, bind);
      p.draw(3);
      p.end();
      if (poll && query && times) {
        enc.resolveQuerySet(query, 0, 4, times, 0);
        enc.copyBufferToBuffer(times, 0, read, 8, 32);
      }
      if (poll) enc.copyBufferToBuffer(fixed[7], 0, read, 0, 4);
      d.queue.submit([enc.finish()]);
      if (poll) {
        reading = true;
        pending = read
          .mapAsync(GPUMapMode.READ)
          .then(() => {
            const range = read.getMappedRange();
            pairs = new Uint32Array(range)[0];
            const ts = new BigUint64Array(range, 8);
            gpuMs = Number(ts[3] - ts[0]) / 1e6;
            rasterMs = Number(ts[2] - ts[1]) / 1e6;
            read.unmap();
            reading = false;
            if (pairs > cap)
              onError("Pair buffer overflow " + pairs + " / " + cap);
          })
          .catch(() => {});
      }
    }
    return {
      draw,
      sample: () => pending,
      info:
        "WebGPU · " + variant + " · " + (adapter.info?.architecture || "GPU"),
      get rasterMs() {
        return rasterMs;
      },
      get gpuMs() {
        return gpuMs;
      },
      get pairs() {
        return pairs;
      },
      finish: () => d.queue.onSubmittedWorkDone(),
      destroy() {
        ctx.unconfigure();
        d.destroy();
      },
      get texture() {
        return tex;
      },
      device: d,
    };
  } catch (err) {
    d.destroy();
    throw err;
  }
}
