import { build, preview } from "vite";
import { chromium } from "playwright-core";
import fs from "node:fs";
const h = +(process.env.HEIGHT || 1080);
const outDir = "../work/million-test";
const config = {
  publicDir: false,
  build: {
    outDir,
    reportCompressedSize: false,
    rollupOptions: {
      input: "bench/load.ts",
      preserveEntrySignatures: "strict",
      output: { entryFileNames: "test.js" },
    },
  },
};
await build(config);
fs.writeFileSync(
  outDir + "/index.html",
  "<style>*{margin:0}</style><canvas></canvas>",
);
fs.copyFileSync("million.ply", outDir + "/million.ply");
const server = await preview({
  ...config,
  preview: { host: "127.0.0.1", port: 5195 },
});
let browser;
try {
  browser = await chromium.launch({
    channel: "msedge",
    headless: true,
    args: ["--disable-blink-features=WebXR", "--disable-features=OpenXR,WebXR"],
  });
  for (const name of process.argv.slice(2)) {
    const page = await browser.newPage({
      viewport: { width: Math.round((h * 16) / 9), height: h },
    });
    const key = (process.env.TAG || "new") + "-" + name;
    try {
      await page.addInitScript(() =>
        Reflect.deleteProperty(Navigator.prototype, "xr"),
      );
      await page.exposeFunction("capture", (stride) =>
        page
          .screenshot({ path: "../work/" + key + "-" + stride + ".png" })
          .then(() => true),
      );
      page.on("pageerror", (e) => console.error(e.message.slice(0, 200)));
      await page.goto(server.resolvedUrls.local[0]);
      const row = await page.evaluate(
        async ({ name, n, h }) => {
          if (navigator.xr) throw Error("XR enabled");
          return (await import("/test.js")).test(name, n, h);
        },
        { name, h, n: +(process.env.FRAMES || 36) },
      );
      console.log(row);
      fs.writeFileSync(
        "bench/million-" + key + ".json",
        JSON.stringify(row, null, 2),
      );
    } catch (e) {
      console.error(String(e).slice(0, 500));
    } finally {
      await page.close();
    }
  }
} finally {
  await browser?.close();
  server.httpServer.close();
}
