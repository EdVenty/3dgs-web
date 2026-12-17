import { chromium } from "playwright-core";
import { createServer } from "vite";
import fs from "node:fs";
const server = await createServer({
  server: { host: "127.0.0.1", port: 5190 },
  optimizeDeps: { noDiscovery: true },
});
await server.listen();
let browser;
try {
  browser = await chromium.launch({
    channel: process.env.CHANNEL || "msedge",
    headless: true,
    args: ["--disable-blink-features=WebXR", "--disable-features=OpenXR,WebXR"],
  });
  const page = await browser.newPage();
  await page.addInitScript(() =>
    Reflect.deleteProperty(Navigator.prototype, "xr"),
  );
  page.on("console", (m) => console.log(m.text().slice(0, 320)));
  page.on("pageerror", (m) => console.error(m));
  await page.goto(server.resolvedUrls.local[0] + "bench/test.html");
  const result = await page.evaluate(
    async ({ h, tests, frames }) => {
      if (navigator.xr) throw Error("XR enabled");
      const { createGPU, createHybrid, camera, parsePLY, defaults } =
        await import("/src/index.ts");
      const s = parsePLY(await (await fetch("/shell.ply")).arrayBuffer());
      const o = defaults(),
        w = Math.round((h * 16) / 9),
        rows = [];
      const cam = (i) => camera(s, w, h, (i * 2 * Math.PI) / frames, 0.55, 2.7);
      let reference;
      for (const mode of tests) {
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        document.body.replaceChildren(canvas);
        const errors = [],
          fail = (e) => {
            errors.push(e);
            console.error(e);
          };
        const r =
          mode === "hybrid"
            ? await createHybrid(canvas, s, o, fail)
            : await createGPU(canvas, s, o, fail, mode);
        r.draw(cam(0), o);
        for (let t = 0; t < 500 && r.ready === false; t++)
          await new Promise((a) => setTimeout(a, 10));
        if (r.ready === false) throw Error("Sort unavailable");
        for (let i = 0; i < 5; i++) {
          r.draw(cam(0), o);
          await r.finish();
        }
        const read = async () => {
          const d = r.device,
            bytes = mode === "hybrid" ? 8 : 4,
            pitch = Math.ceil((w * bytes) / 256) * 256;
          const b = d.createBuffer({
            size: pitch * h,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          const enc = d.createCommandEncoder();
          enc.copyTextureToBuffer(
            { texture: r.texture },
            { buffer: b, bytesPerRow: pitch },
            [w, h],
          );
          d.queue.submit([enc.finish()]);
          await b.mapAsync(GPUMapMode.READ);
          const raw = b.getMappedRange(),
            pixels = new Uint8ClampedArray(w * h * 3);
          const a = bytes === 4 ? new Uint8Array(raw) : new Float16Array(raw);
          let count = 0;
          for (let y = 0; y < h; y++)
            for (let x = 0; x < w; x++) {
              const i = (y * pitch) / (bytes / 4) + x * 4,
                k = (y * w + x) * 3;
              for (let j = 0; j < 3; j++)
                pixels[k + j] =
                  bytes === 4
                    ? a[i + j]
                    : 255 *
                      (a[i + j] + (1 - a[i + 3]) * [0.033, 0.043, 0.063][j]);
              if (pixels[k] > 70) count++;
            }
          b.destroy();
          if (count < 100) throw Error("Blank " + mode);
          return pixels;
        };
        const pixels = await read();
        if (!reference) reference = pixels;
        let mae = 0;
        for (let i = 0; i < pixels.length; i++)
          mae += Math.abs(pixels[i] - reference[i]);
        mae /= pixels.length;
        const times = [],
          gpu = [],
          raster = [];
        for (let i = 0; i < frames; i++) {
          const c = cam(i),
            start = performance.now();
          r.draw(c, o);
          await r.finish();
          times.push(performance.now() - start);
          if (r.gpuMs > 0 && gpu.at(-1) !== r.gpuMs) {
            gpu.push(r.gpuMs);
            raster.push(r.rasterMs);
          }
        }
        if (errors.length) throw Error(errors[0]);
        const quantile = (a, p = 0.5) =>
          a.length
            ? +a.sort((x, y) => x - y)[Math.floor(p * a.length)].toFixed(3)
            : null;
        const row = {
          info: r.info,
          w,
          h,
          frames,
          count: s.data.length / 12,
          mae,
          medianMs: quantile(times),
          p95Ms: quantile(times, 0.95),
          gpuMs: quantile(gpu),
          rasterMs: quantile(raster),
          sorts: r.sorts,
        };
        rows.push(row);
        console.log(JSON.stringify(row));
        r.destroy();
      }
      return rows;
    },
    {
      h: +(process.env.HEIGHT || 1080),
      frames: +(process.env.FRAMES || 40),
      tests:
        process.argv.length > 2
          ? process.argv.slice(2)
          : ["perTile", "shared", "hybrid"],
    },
  );
  fs.writeFileSync(
    "bench/comparison-" + result[0].h + ".json",
    JSON.stringify(result, null, 2),
  );
} finally {
  await browser?.close();
  await server.close();
}
