import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
const root = fileURLToPath(new URL("./dist/", import.meta.url));
const types = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css",
  ".js": "text/javascript",
  ".wasm": "application/wasm",
};
const server = http.createServer((req, res) => {
  const name = req.url.split("?")[0];
  const file = path.resolve(root, name === "/" ? "index.html" : "." + name);
  if (
    !file.startsWith(root) ||
    !fs.statSync(file, { throwIfNoEntry: false })?.isFile()
  ) {
    res.writeHead(404);
    res.end();
    return;
  }
  res.setHeader(
    "Content-Type",
    types[path.extname(file)] || "application/octet-stream",
  );
  res.setHeader("Content-Length", fs.statSync(file).size);
  fs.createReadStream(file)
    .on("error", () => res.destroy())
    .pipe(res);
});
server.listen(4173, "127.0.0.1", () =>
  console.log("Tone HiGS   http://127.0.0.1:4173/   Ctrl+C to stop"),
);
