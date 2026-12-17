import { chromium } from "playwright-core";
import { createServer } from "vite";
const server = await createServer({
  server: { host: "127.0.0.1", port: 5183 },
  optimizeDeps: { noDiscovery: true },
});
await server.listen();
let browser;
try {
  browser = await chromium.launch({
    channel: "msedge",
    headless: true,
    args: [
      "--disable-blink-features=WebXR",
      "--disable-features=OpenXR,WebXR",
      ...(process.env.SOFT
        ? [
            "--enable-unsafe-webgpu",
            "--use-angle=swiftshader",
            "--enable-unsafe-swiftshader",
          ]
        : []),
    ],
  });
  const page = await browser.newPage();
  await page.addInitScript(() =>
    Reflect.deleteProperty(Navigator.prototype, "xr"),
  );
  page.on("console", (m) => console.log(m.text().slice(0, 600)));
  page.on("pageerror", (m) => console.error(m));
  await page.goto(server.resolvedUrls.local[0] + "bench/test.html");
  await page.evaluate(async () => {
    const { createGPU, defaults, camera, parsePLY } =
      await import("/src/index.ts");
    const s = parsePLY(await (await fetch("/shell.ply")).arrayBuffer());
    console.log(s.center.join(","), s.radius, s.data.length);
    const canvas = document.querySelector("canvas"),
      o = defaults();
    const errors = [];
    const r = await createGPU(canvas, s, o, (e) => {
      console.error(e);
      errors.push(e);
    });
    console.log(r.info);
    r.draw(camera(s, 320, 192, 0.4, 0.45, 3), o);
    await r.finish();
    await new Promise((a) => setTimeout(a, 200));
    console.log("pairs", r.pairs);
    if (errors.length || !r.pairs) throw Error("GPU failed");
    const d = r.device;
    async function pixels(profile, stereo = false) {
      r.draw(camera(s, 320, 192, 0.4, 0.45, 3, stereo), { ...o, profile });
      const b = d.createBuffer({
        size: 320 * 192 * 4,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const enc = d.createCommandEncoder();
      enc.copyTextureToBuffer(
        { texture: r.texture },
        { buffer: b, bytesPerRow: 1280 },
        [320, 192],
      );
      d.queue.submit([enc.finish()]);
      await b.mapAsync(GPUMapMode.READ);
      const a = new Uint8Array(b.getMappedRange()).slice();
      b.destroy();
      return a;
    }
    const a = await pixels("desktop"),
      b = await pixels("reference"),
      c = await pixels("desktop", true);
    let diff = 0,
      left = 0,
      right = 0;
    for (let i = 0; i < a.length; i += 4) {
      for (let j = 0; j < 3; j++) diff += Math.abs(a[i + j] - b[i + j]);
      if (c[i] > 50) {
        if (i % 1280 < 640) left++;
        else right++;
      }
    }
    console.log("MAE", diff / 184320, "stereo pixels", left, right);
    if (diff > 184320 || Math.min(left, right) < 500 || errors.length)
      throw Error("Mismatch");
    const glCanvas = document.createElement("canvas");
    glCanvas.width = 320;
    glCanvas.height = 192;
    const gl = await (await import("/src/gl.ts")).createGL(glCanvas, s);
    const cam = camera(s, 320, 192, 0.4, 0.45, 3);
    gl.draw(cam);
    for (let i = 0; i < 100 && !gl.ready; i++)
      await new Promise((a) => setTimeout(a, 100));
    gl.draw(cam);
    const context = glCanvas.getContext("webgl2"),
      rgba = new Uint8Array(320 * 192 * 4);
    context.readPixels(
      0,
      0,
      320,
      192,
      context.RGBA,
      context.UNSIGNED_BYTE,
      rgba,
    );
    if (!rgba.some((x, i) => i % 4 === 0 && x > 60)) throw Error("GL blank");
    gl.destroy();
    const target = document.createElement("canvas");
    target.width = 640;
    target.height = 192;
    const hybrid = await (
      await import("/src/index.ts")
    ).createHybrid(target, s, o, (e) => errors.push(e));
    for (const [yaw, stride, stereo] of [
      [0, 1, false],
      [2, 4, true],
      [-1, 1, true],
    ]) {
      const current = camera(s, 640, 192, yaw, 0.45, 3, stereo);
      hybrid.draw(current, { ...o, stride });
      const n = Math.ceil(s.data.length / 12 / stride),
        bytes = 4 * (n + 1);
      const dev = hybrid.device;
      const buf = dev.createBuffer({
        size: bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const enc = dev.createCommandEncoder();
      enc.copyBufferToBuffer(hybrid.orderBuffer, 0, buf, 0, bytes);
      dev.queue.submit([enc.finish()]);
      await buf.mapAsync(GPUMapMode.READ);
      const ids = new Uint32Array(buf.getMappedRange()),
        seen = new Uint8Array(n);
      if (ids[n] < n / 3 || ids[n] > n) throw Error("Invalid visible count");
      let max = -Infinity;
      for (let j = 0; j < ids[n]; j++) {
        const k = ids[j],
          base = k * stride * 12;
        if (k >= n || seen[k]++) throw Error("Invalid GPU permutation");
        const z = current.forward.reduce(
          (a, f, i) => a + f * s.data[base + i],
          0,
        );
        if (max - z > (s.radius * 3.47) / 65536 + 1e-6)
          throw Error("Stale depth order");
        max = Math.max(max, z);
      }
      console.log("GPU order OK", yaw, stride, stereo, ids[n]);
      buf.destroy();
    }
    if (errors.length) throw Error(errors.join(" "));
    hybrid.destroy();
    r.draw(cam, o);
    await r.finish();
  });
  await page.locator("canvas").screenshot({ path: "../work/check.png" });
} finally {
  await browser?.close();
  await server.close();
}
