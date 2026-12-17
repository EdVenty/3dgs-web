import {
  camera,
  parsePLY,
  defaults,
  createGPU,
  createHybrid,
  createGL,
} from "../src/index";
import { external } from "./engines";
export async function test(name: string, frames: number, h = 1080) {
  const canvas = document.querySelector("canvas")!;
  canvas.width = Math.round((h * 16) / 9);
  canvas.height = h;
  const file = new File(
    [await (await fetch("/million.ply")).blob()],
    "million.ply",
  );
  const scene = parsePLY(await file.arrayBuffer());
  if (scene.data.length !== 12000000) throw Error("wrong count");
  const opts = defaults();
  if (name.startsWith("lod")) {
    opts.stride = Number(name.slice(3));
    opts.degree = 1;
  }

  const errors: string[] = [];
  const fail = (s: string) => {
    errors.push(s);
    console.error(s);
  };
  const r: any =
    name === "PlayCanvas"
      ? await external(name, canvas, file)
      : name === "suite" || name === "hybrid" || name.startsWith("lod")
        ? await createHybrid(canvas, scene, opts, fail)
        : name === "gl"
          ? await createGL(canvas, scene)
          : await createGPU(canvas, scene, opts, fail, name as any, 1);
  const gl =
    name === "PlayCanvas" || name === "gl" ? canvas.getContext("webgl2") : null;
  const draw = async (i: number) => {
    const c = camera(
      scene,
      canvas.width,
      h,
      (i * 2 * Math.PI) / frames,
      0.55,
      2.7,
    );
    r.draw(c, opts);
    await r.finish();
    if (gl) {
      const b = new Uint8Array(4);
      gl.readPixels(960, 540, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, b);
    }
    if (errors.length) throw Error(errors[0]);
  };
  const cases = name === "suite" ? [1, 4, 8, 16] : [opts.stride || 1];
  const rows = [];
  for (const stride of cases) {
    opts.stride = stride;
    if (name === "suite") opts.degree = stride === 1 ? 3 : 1;
    const first = r.sorts || 0;
    for (let i = 0; i < 8; i++) {
      await draw(0);
      await new Promise((a) => setTimeout(a, 80));
    }
    if (r.ready === false) throw Error("sort not ready");
    await (window as any).capture(stride);
    const times = [],
      gpu = [],
      raster = [];
    for (let i = 0; i < frames; i++) {
      const start = performance.now();
      await draw(i);
      times.push(performance.now() - start);
      if (r.sample) {
        await r.sample();
        gpu.push(r.gpuMs);
        raster.push(r.rasterMs);
      }
    }
    const q = (a: number[], p = 0.5) =>
      a.length
        ? +a.sort((x, y) => x - y)[Math.floor(p * a.length)].toFixed(2)
        : null;
    const result = {
      name,
      info: r.info,
      count: scene.data.length / 12,
      width: canvas.width,
      height: canvas.height,
      frames,
      stride: opts.stride || 1,
      degree: opts.degree,
      median: q(times),
      p95: q(times, 0.95),
      fps: +((frames * 1000) / times.reduce((a, b) => a + b, 0)).toFixed(2),
      gpu: q(gpu),
      raster: q(raster),
      sorts: r.sorts === undefined ? undefined : r.sorts - first,
    };
    rows.push(result);
  }
  r.destroy();
  return rows.length === 1 ? rows[0] : rows;
}
