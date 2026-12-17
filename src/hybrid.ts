import { kernel } from "./kernel.js";
import { hardware } from "./hardware.js";
import type { Options } from "./gpu.js";
import type { Scene, Camera } from "./scene.js";

export async function createHybrid(
  canvas: HTMLCanvasElement,
  s: Scene,
  o: Options,
  onError: (e: string) => void,
) {
  const adapter = await navigator.gpu?.requestAdapter({
    powerPreference: "high-performance",
  });
  if (!adapter) throw Error("WebGPU unavailable");
  const n = s.data.length / 12,
    limit = Math.max(134217728, n * 64, s.sh.byteLength);
  if (limit > adapter.limits.maxStorageBufferBindingSize)
    throw Error("Scene exceeds GPU buffer limit");
  const d = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: limit,
      maxBufferSize: Math.max(limit, 268435456),
    },
  });
  try {
    d.onuncapturederror = (e) => onError(e.error.message);
    const module = d.createShaderModule({ code: kernel + hardware });
    const errors = (await module.getCompilationInfo()).messages.filter(
      (m) => m.type === "error",
    );
    if (errors.length)
      throw Error(errors.map((x) => x.lineNum + " " + x.message).join("\n"));
    const format = navigator.gpu.getPreferredCanvasFormat();
    const blend: GPUBlendComponent = {
      srcFactor: "one-minus-dst-alpha",
      dstFactor: "one",
      operation: "add",
    };
    const [prepare, render, show] = await Promise.all([
      d.createComputePipelineAsync({
        layout: "auto",
        compute: { module, entryPoint: "prepare" },
      }),
      d.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module, entryPoint: "vertex" },
        primitive: { topology: "triangle-list" },
        fragment: {
          module,
          entryPoint: "fragment",
          targets: [
            { format: "rgba16float", blend: { color: blend, alpha: blend } },
          ],
        },
      }),
      d.createRenderPipelineAsync({
        layout: "auto",
        vertex: { module, entryPoint: "cover" },
        fragment: { module, entryPoint: "background", targets: [{ format }] },
      }),
    ]);
    const U = GPUBufferUsage;
    const buf = (size: number, usage = U.STORAGE | U.COPY_DST) =>
      d.createBuffer({ size, usage });
    const uniform = buf(112, U.UNIFORM | U.COPY_DST),
      data = buf(n * 48),
      sh = buf(s.sh.byteLength),
      order = buf((n + 1) * 4, U.STORAGE | U.COPY_SRC);
    const bins = buf(65536 * 4),
      ranks = buf(n * 8),
      offsets = buf(1024),
      args = buf(20, U.STORAGE | U.INDIRECT),
      depth = buf(16, U.UNIFORM | U.COPY_DST);
    const layouts: Record<string, number[]> = {
      countDepth: [0, 1, 13, 15, 16, 20],
      scanBins: [15, 17],
      scanGroups: [0, 17, 18, 19],
      emitOrder: [0, 15, 16, 17, 18],
    };
    const pipelines = await Promise.all(
      Object.keys(layouts).map((entryPoint) =>
        d.createComputePipelineAsync({
          layout: "auto",
          compute: { module, entryPoint },
        }),
      ),
    );
    let bindings: GPUBindGroup[] = [],
      updates = 0;
    const put = (b: GPUBuffer, a: ArrayBufferView) =>
      d.queue.writeBuffer(
        b,
        0,
        a.buffer as ArrayBuffer,
        a.byteOffset,
        a.byteLength,
      );
    put(data, s.data);
    put(sh, s.sh);
    // Keep an entire vertex wave occupied even with four vertices per splat.
    const indices = new Uint16Array(6 * 256);
    for (let i = 0; i < 256; i++) {
      const a = i * 4;
      indices.set([a, a + 1, a + 2, a + 2, a + 1, a + 3], 6 * i);
    }
    const quads = buf(indices.byteLength, U.INDEX | U.COPY_DST);
    put(quads, indices);
    put(depth, new Float32Array([...s.center, 1 / (3.465 * s.radius)]));
    const ctx = canvas.getContext("webgpu")!;
    ctx.configure({
      device: d,
      format,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const values = new Float32Array(28),
      ints = new Uint32Array(values.buffer);
    let cache: GPUBuffer,
      tex: GPUTexture,
      bg: GPUBindGroup,
      vs: GPUBindGroup,
      cs: GPUBindGroup,
      last = "",
      eyes = 0;
    function draw(c: Camera, opt = o) {
      const count = c.baseline ? 2 : 1,
        W = canvas.width,
        H = canvas.height,
        w = Math.floor(W / count);
      const stride = Math.max(1, Math.min(32, Math.round(opt.stride || 1))),
        active = Math.ceil(n / stride),
        batches = Math.ceil(active / 256);
      if (eyes !== count) {
        eyes = count;
        cache?.destroy();
        cache = buf(32 * n * eyes, U.STORAGE);
        const entry = (binding: number, buffer: GPUBuffer) => ({
          binding,
          resource: { buffer },
        });
        const buffers: Record<number, GPUBuffer> = {
          0: uniform,
          1: data,
          13: cache,
          15: bins,
          16: ranks,
          17: offsets,
          18: order,
          19: args,
          20: depth,
        };
        bindings = pipelines.map((pipe, i) =>
          d.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: Object.values(layouts)[i].map((k) => entry(k, buffers[k])),
          }),
        );
        cs = d.createBindGroup({
          layout: prepare.getBindGroupLayout(0),
          entries: [
            entry(0, uniform),
            entry(1, data),
            entry(2, sh),
            entry(12, cache),
            entry(15, bins),
            entry(16, ranks),
            entry(20, depth),
          ],
        });
        vs = d.createBindGroup({
          layout: render.getBindGroupLayout(0),
          entries: [entry(0, uniform), entry(11, order), entry(13, cache)],
        });
      }
      const key = W + "x" + H;
      if (last !== key) {
        last = key;
        tex?.destroy();
        tex = d.createTexture({
          size: [W, H],
          format: "rgba16float",
          usage:
            GPUTextureUsage.RENDER_ATTACHMENT |
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_SRC,
        });
        bg = d.createBindGroup({
          layout: show.getBindGroupLayout(0),
          entries: [{ binding: 14, resource: tex.createView() }],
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
      ints.set([w, H, active, stride], 16);
      values.set(
        [
          opt.alpha,
          opt.minRadius,
          opt.compensate === false ? 1 : Math.pow(stride, 0.28),
          1,
        ],
        20,
      );
      ints.set([degree * (degree + 2), s.order * (s.order + 2), 0, eyes], 24);
      put(uniform, values);
      const enc = d.createCommandEncoder();
      enc.clearBuffer(bins);
      const p = enc.beginComputePass();
      p.setPipeline(prepare);
      p.setBindGroup(0, cs);
      p.dispatchWorkgroups(
        Math.min(65535, Math.ceil(active / 128)),
        Math.ceil(active / 8388480),
        eyes,
      );
      for (let i = eyes === 1 ? 1 : 0; i < 4; i++) {
        p.setPipeline(pipelines[i]);
        p.setBindGroup(0, bindings[i]);
        if (i === 1 || i === 2) p.dispatchWorkgroups(i === 1 ? 256 : 1);
        else
          p.dispatchWorkgroups(
            Math.min(65535, batches),
            Math.ceil(active / 16776960),
          );
      }
      p.end();
      updates++;
      const pass = (view: GPUTextureView) =>
        enc.beginRenderPass({
          colorAttachments: [{ view, loadOp: "clear", storeOp: "store" }],
        });
      const r = pass(tex.createView());
      r.setPipeline(render);
      r.setIndexBuffer(quads, "uint16");
      r.setBindGroup(0, vs);
      for (let e = 0; e < eyes; e++) {
        r.setViewport(w * e, 0, w, H, 0, 1);
        r.setScissorRect(w * e, 0, w, H);
        if (e === 0) r.drawIndexedIndirect(args, 0);
        else r.drawIndexed(indices.length, batches, 0, 0, e * batches);
      }
      r.end();
      const b = pass(ctx.getCurrentTexture().createView());
      b.setPipeline(show);
      b.setBindGroup(0, bg);
      b.draw(3);
      b.end();
      d.queue.submit([enc.finish()]);
    }
    return {
      info: "WebGPU · GPU Hybrid · " + adapter.info?.architecture,
      draw,
      pairs: 0,
      get ready() {
        return true;
      },
      get sorts() {
        return updates;
      },
      get orderBuffer() {
        return order;
      },
      get texture() {
        return tex;
      },
      device: d,
      finish: () => d.queue.onSubmittedWorkDone(),
      destroy() {
        ctx.unconfigure();
        d.destroy();
      },
    };
  } catch (e) {
    d.destroy();
    throw e;
  }
}
