// Paired measurements with AB/BA ordering. Independent canvases and identical poses.
import { chromium } from "playwright-core";
import { createServer } from "vite";
import fs from "node:fs";
const server = await createServer({
  server: { host: "127.0.0.1", port: 5192 },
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
  page.on("console", (m) => {
    if (m.type() === "error") console.error(m.text().slice(0, 200));
  });
  await page.goto(server.resolvedUrls.local[0] + "bench/test.html");
  const result = await page.evaluate(
    async ({ frames, h }) => {
      if (navigator.xr) throw Error("WebXR must be disabled");
      const { createGPU, defaults, camera, parsePLY } =
        await import("/src/index.ts");
      const s = parsePLY(await (await fetch("/shell.ply")).arrayBuffer());
      const opts = defaults(),
        w = Math.round((h * 16) / 9);
      const variants = ["perTile", "shared", "micro"];
      const instances = [],
        errors = [];
      for (const mode of variants) {
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        const r = await createGPU(
          canvas,
          s,
          opts,
          (m) => errors.push(m),
          mode,
          1,
        );
        instances.push(r);
      }
      const results = [];
      for (let i = -6; i < frames; i++) {
        const c = camera(s, w, h, (i * 2 * Math.PI) / frames, 0.55, 2.7);
        const row = {};
        const sequence = [
          [0, 1, 2],
          [2, 1, 0],
          [1, 2, 0],
          [0, 2, 1],
          [2, 0, 1],
          [1, 0, 2],
        ][(i + 6) % 6];
        for (const index of sequence) {
          const r = instances[index];
          const start = performance.now();
          r.draw(c, opts);
          await r.finish();
          const ms = performance.now() - start;
          await r.sample();
          if (errors.length) throw Error(errors[0]);
          row[variants[index]] = {
            ms: +ms.toFixed(3),
            compute: r.gpuMs,
            raster: r.rasterMs,
            pairs: r.pairs,
          };
        }
        if (new Set(Object.values(row).map((x) => x.pairs)).size !== 1)
          throw Error("Mismatched bins");
        if (i >= 0) results.push(row);
      }
      const summary = {};
      for (const key of variants) {
        const measure = (metric, p = 0.5) =>
          results.map((r) => r[key][metric]).sort((a, b) => a - b)[
            Math.floor(frames * p)
          ];
        summary[key] = {
          medianMs: measure("ms"),
          p95Ms: measure("ms", 0.95),
          medianCompute: measure("compute"),
          medianRaster: measure("raster"),
        };
      }
      const adapter = instances[0].info;
      for (const r of instances) r.destroy();
      return {
        adapter,
        frames,
        w,
        h,
        gaussians: s.data.length / 12,
        summary,
        results,
      };
    },
    { frames: +(process.env.FRAMES || 36), h: +(process.env.HEIGHT || 1080) },
  );
  console.log(JSON.stringify(result.summary));
  fs.writeFileSync(
    "bench/paired-" + result.h + ".json",
    JSON.stringify(result, null, 2),
  );
} finally {
  await browser?.close();
  await server.close();
}
