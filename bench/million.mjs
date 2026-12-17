import fs from "node:fs";
const b = fs.readFileSync("public/shell.ply");
const start = b.indexOf("end_header\n") + 11;
const n = 193984,
  stride = (b.length - start) / n;
if (stride !== 248) throw Error("Expected Seashell 62-float PLY");
const header = b
  .subarray(0, start)
  .toString()
  .replace("vertex 193984", "vertex 1000000");
const out = Buffer.alloc(1000000 * stride);
for (let i = 0; i < 1000000; i++) {
  const k = Math.floor((i * 6) / 1000000),
    first = Math.ceil((k * 1000000) / 6);
  const count = Math.ceil(((k + 1) * 1000000) / 6) - first;
  const p = start + stride * Math.floor(((i - first) * n) / count),
    q = i * stride;
  b.copy(out, q, p, p + stride);
  out.writeFloatLE(b.readFloatLE(p) + ((k % 3) - 1) * 2.12, q);
  out.writeFloatLE(
    b.readFloatLE(p + 4) + (Math.floor(k / 3) - 0.5) * 2.12,
    q + 4,
  );
}
fs.writeFileSync("million.ply", header);
fs.appendFileSync("million.ply", out);
