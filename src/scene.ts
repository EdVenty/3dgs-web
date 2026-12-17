export type Scene = {
  data: Float32Array;
  sh: Uint32Array;
  order: number;
  center: number[];
  radius: number;
};
export type Camera = {
  eye: number[];
  right: number[];
  up: number[];
  forward: number[];
  focal: number;
  baseline?: number;
  convergence?: number;
};
export function camera(
  s: Scene,
  w: number,
  h: number,
  yaw: number,
  pitch: number,
  zoom: number,
  stereo = false,
): Camera {
  const c = Math.cos(yaw),
    a = Math.sin(yaw),
    p = Math.sin(pitch),
    q = Math.cos(pitch);
  const forward = [-a * q, c * q, -p],
    right = [c, a, 0],
    up = [-a * p, c * p, q],
    d = s.radius * zoom;
  return {
    eye: s.center.map((v, i) => v - d * forward[i]),
    right,
    forward,
    up,
    focal: h * 0.95,
    baseline: stereo ? s.radius * 0.08 : 0,
    convergence: d,
  };
}
export function parsePLY(bytes: ArrayBuffer, degree = 3): Scene {
  const text = new TextDecoder().decode(
    new Uint8Array(bytes, 0, Math.min(65536, bytes.byteLength)),
  );
  const match = /end_header\r?\n/.exec(text);
  if (
    !match ||
    !text.startsWith("ply") ||
    !text.includes("format binary_little_endian")
  )
    throw Error("Expected binary little endian 3DGS PLY");
  const start = new TextEncoder().encode(
    text.slice(0, match.index + match[0].length),
  ).length;
  const block =
    text
      .slice(0, match.index)
      .split(/element vertex /)[1]
      ?.split(/element /)[0] || "";
  const n = parseInt(block),
    fields = [...block.matchAll(/property (\S+) (\S+)/g)];
  if (
    !n ||
    n < 0 ||
    fields.some((f) => !["float", "float32"].includes(f[1])) ||
    start + n * fields.length * 4 > bytes.byteLength
  )
    throw Error("Invalid vertex list. Use uncompressed float32 PLY");
  const field = (key: string) => {
    const i = fields.findIndex((f) => f[2] === key);
    if (i < 0) throw Error("Missing " + key);
    return i;
  };
  const names = [
    "x",
    "y",
    "z",
    "opacity",
    "scale_0",
    "scale_1",
    "scale_2",
    "rot_0",
    "rot_1",
    "rot_2",
    "rot_3",
    "f_dc_0",
    "f_dc_1",
    "f_dc_2",
  ].map(field);
  const k = fields.filter((f) => f[2].startsWith("f_rest_")).length / 3;
  const order = Math.min(degree, Math.floor(Math.sqrt(1 + k)) - 1),
    m = order * (order + 2);
  const rest = Array.from({ length: m * 3 }, (_, i) =>
    field("f_rest_" + (Math.floor(i / 3) + (i % 3) * k)),
  );
  const sh = new Uint32Array(Math.max(1, m * n)),
    data = new Float32Array(12 * n),
    dv = new DataView(bytes);
  const dataWords = new Uint32Array(data.buffer);
  const lo = [Infinity, Infinity, Infinity],
    hi = lo.map((x) => -x);
  const pack = (x: number) =>
    Math.max(-127, Math.min(127, Math.round(x * 64))) & 255;
  for (let i = 0, t = start; i < n; i++, t += fields.length * 4) {
    const j = 12 * i,
      read = (a: number) => dv.getFloat32(t + a * 4, true),
      v = (a: number) => read(names[a]);
    for (let l = 0; l < 3; l++) {
      const x = v(l);
      lo[l] = Math.min(lo[l], x);
      hi[l] = Math.max(hi[l], x);
      data[j + l] = x;
      data[j + 4 + l] = Math.exp(v(4 + l));
    }
    data[j + 3] = 1 / (1 + Math.exp(-v(3)));
    const rgb = (a: number) =>
      Math.max(0, Math.min(255, Math.round(127.5 + 71.934 * v(a))));
    dataWords[j + 7] = 0x3f000000 | rgb(11) | (rgb(12) << 8) | (rgb(13) << 16);
    const len = Math.hypot(v(7), v(8), v(9), v(10)) || 1;
    for (let l = 0; l < 4; l++) data[j + 8 + l] = v(7 + ((l + 1) % 4)) / len;
    if (
      !Number.isFinite(
        data[j] +
          data[j + 1] +
          data[j + 2] +
          data[j + 3] +
          data[j + 4] +
          data[j + 5] +
          data[j + 6] +
          len,
      )
    )
      throw Error("Nonfinite vertex");
    for (let l = 0; l < m; l++)
      sh[i * m + l] =
        pack(read(rest[3 * l])) |
        (pack(read(rest[3 * l + 1])) << 8) |
        (pack(read(rest[3 * l + 2])) << 16);
  }
  return {
    data,
    sh,
    order,
    center: lo.map((x, i) => (x + hi[i]) / 2),
    radius: Math.max(0.0001, ...hi.map((x, i) => (x - lo[i]) / 2)),
  };
}
