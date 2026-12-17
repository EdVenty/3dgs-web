import { chromium } from "playwright-core";
import { preview } from "vite";
import fs from "node:fs";
const server = await preview({ preview: { host: "127.0.0.1", port: 5185 } });
let browser;
try {
  browser = await chromium.launch({
    channel: process.env.CHANNEL || "msedge",
    headless: true,
    args: ["--disable-blink-features=WebXR", "--disable-features=OpenXR,WebXR"],
  });
  const results = [];
  for (const name of process.argv.length > 2
    ? process.argv.slice(2)
    : [
        "WebGPU",
        "WebGL2",
        "PlayCanvas",
        "Spark",
        "GaussianSplats3D",
        "gsplat.js",
        "SuperSplat",
      ]) {
    const page = await browser.newPage({
      viewport: { width: 1180, height: 840 },
    });
    page.on("pageerror", (e) => console.log(name, e.message.slice(0, 200)));
    page.on("console", (m) => {
      if (m.type() === "error") console.log(m.text().slice(0, 180));
    });
    try {
      await page.addInitScript(() =>
        Reflect.deleteProperty(Navigator.prototype, "xr"),
      );
      await page.goto(server.resolvedUrls.local[0]);
      await page.waitForFunction(
        () =>
          document.querySelector("#api").innerText.includes("Web") ||
          document.querySelector("#api").innerText === "Ошибка",
      );
      await page.selectOption("#size", process.env.HEIGHT || "360");
      await page.selectOption("#engine", name);
      await page.waitForFunction(
        () =>
          !document.querySelector("#message").textContent ||
          document.querySelector("#api").innerText === "Ошибка",
      );
      await page.waitForFunction(
        () =>
          document.querySelector("#fps").textContent !== "—" ||
          document.querySelector("#api").innerText === "Ошибка",
      );
      await page.waitForTimeout(1800);
      console.log(
        name,
        await page.locator("#api").innerText(),
        await page.locator("#message").innerText(),
      );
      await page.screenshot({ path: "../work/" + name + ".png" });
      if (!process.env.SMOKE) {
        await page.click("#run");
        await page.waitForFunction(
          () => document.querySelector("#result").innerText.includes("p95"),
          null,
          { timeout: 100000 },
        );
        const row = await page.evaluate(() =>
          JSON.parse(localStorage["tone-results"]).at(-1),
        );
        console.log(row);
        results.push(row);
        fs.writeFileSync(
          "../work/results.json",
          JSON.stringify(results, null, 2),
        );
      }
    } catch (e) {
      console.error(name, String(e).slice(0, 220));
    } finally {
      await page.close();
    }
  }
} finally {
  await browser?.close();
  server.httpServer.close();
}
