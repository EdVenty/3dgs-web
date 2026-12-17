import {
  camera,
  parsePLY,
  defaults,
  createGPU,
  createHybrid,
  createGL,
  type Scene,
  type Options,
  type Camera,
} from "./src/index";
import { tune } from "./src/tune";
const el = (id: string) => document.getElementById(id) as HTMLInputElement;
const set = (key: string, value: string) => (el(key).textContent = value);
const view = el("view"),
  engine = el("engine"),
  stereo = el("stereo"),
  profile = el("profile"),
  size = el("size");
const mobile = /Android|iPhone|iPad|Quest/.test(navigator.userAgent);
let opt = defaults(mobile),
  file: File,
  scene: Scene,
  canvas: HTMLCanvasElement;
let r:
  | {
      draw: (c: Camera, o: Options) => void;
      info: string;
      gpuMs?: number;
      pairs: number;
      finish: () => Promise<void>;
      destroy: () => void;
    }
  | undefined;
let yaw = -0.65,
  pitch = 0.65,
  zoom = 2.35,
  spin = false,
  scale = 1,
  busy = false,
  error = "",
  test = -1,
  last = 0,
  avg = 0,
  frames = 0,
  ms: number[] = [],
  rows: any[] = [],
  inflight = 0;
function controls() {
  profile.value = opt.profile;
  el("bits").value = "" + opt.dropBits;
  el("half").checked = opt.half;
  el("lod").value = "" + opt.minRadius;
  el("alpha").value = "" + Math.round(opt.alpha * 255);
  el("sh").value = "" + opt.degree;
}
controls();
profile.onchange = () => {
  opt = defaults(profile.value === "mobile");
  opt.profile = profile.value as Options["profile"];
  controls();
};
function fail(e: any) {
  error = String(e);
  set("message", error);
  set("api", "Ошибка");
  test = -1;
  el("run").disabled = false;
}
function resize() {
  const h = Math.max(2, Math.round((+size.value || view.clientHeight) * scale)),
    w =
      2 *
      Math.round(
        (h * (+size.value ? 16 / 9 : view.clientWidth / view.clientHeight)) / 2,
      );
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  set("res", w + " × " + h + (stereo.checked ? " · SBS" : ""));
}
function replicate(s: Scene, count: number) {
  if (count === 1) return s;
  const data = new Float32Array(s.data.length * count),
    sh = new Uint32Array(s.sh.length * count);
  const side = Math.ceil(Math.sqrt(count));
  for (let k = 0; k < count; k++) {
    const off = k * s.data.length;
    data.set(s.data, off);
    sh.set(s.sh, k * s.sh.length);
    for (let i = off; i < off + s.data.length; i += 12) {
      data[i] += ((k % side) - (side - 1) / 2) * s.radius * 2.15;
      data[i + 1] += (Math.floor(k / side) - (side - 1) / 2) * s.radius * 2.15;
    }
  }
  return { ...s, data, sh, radius: s.radius * side };
}
async function load() {
  if (busy) return;
  busy = true;
  test = -1;
  r?.destroy();
  r = undefined;
  error = "";
  scale = 1;
  set("message", "Подготовка сцены…");
  set("api", "Загрузка…");
  canvas = document.createElement("canvas");
  view.replaceChildren(canvas);
  const mode = engine.value,
    own = ["auto", "WebGPU", "WebGL2", "perTile", "micro", "hybrid"].includes(
      mode,
    );
  stereo.disabled = !own;
  el("copies").disabled = !own;
  if (!own) {
    stereo.checked = false;
    el("copies").value = "1";
  }
  resize();
  try {
    scene = replicate(
      parsePLY(await file.arrayBuffer(), +el("copies").value > 1 ? 1 : 3),
      +el("copies").value,
    );
    set("amount", (scene.data.length / 12).toLocaleString("ru") + " гауссиан");
    set("title", file.name.replace(/\.ply$/i, ""));
    if (!own)
      r = await (await import("./bench/engines")).external(mode, canvas, file);
    else if (mode === "WebGL2") r = await createGL(canvas, scene);
    else
      try {
        r =
          mode === "hybrid"
            ? await createHybrid(canvas, scene, opt, fail)
            : await createGPU(
                canvas,
                scene,
                opt,
                fail,
                mode === "WebGPU"
                  ? "shared"
                  : mode === "micro" || mode === "perTile"
                    ? mode
                    : "auto",
              );
      } catch (e) {
        if (mode !== "auto") throw e;
        console.warn(e);
        canvas = document.createElement("canvas");
        view.replaceChildren(canvas);
        resize();
        r = await createGL(canvas, scene);
      }
    el("gpu").disabled = !r.info.startsWith("WebGPU");
    el("sampling").style.display = mode === "hybrid" ? "flex" : "none";
    el("compensation").style.display = mode === "hybrid" ? "flex" : "none";
    for (const id of ["bits", "half", "tune"])
      el(id).disabled = mode === "hybrid";
    if (mode === "hybrid") el("half").checked = true;
    else el("half").checked = opt.half;
    set("api", r.info);
    set("message", "");
    last = 0;
    avg = 0;
    frames = 0;
    if (mode === "auto" && !el("gpu").disabled) {
      const preferred = localStorage.getItem("tone-profile-" + r.info);
      if (preferred && ["mobile", "desktop", "reference"].includes(preferred))
        opt.profile = profile.value = preferred as Options["profile"];
    }
  } catch (e) {
    fail(e);
  } finally {
    busy = false;
  }
}
function move(e: PointerEvent) {
  if (view.hasPointerCapture(e.pointerId) && test < 0) {
    yaw -= e.movementX * 0.007;
    pitch = Math.max(-1.55, Math.min(1.55, pitch + e.movementY * 0.007));
  }
}
view.onpointerdown = (e) => view.setPointerCapture(e.pointerId);
view.onpointermove = move;
view.onwheel = (e) => {
  e.preventDefault();
  zoom = Math.min(40, Math.max(0.15, zoom * Math.exp(e.deltaY * 0.001)));
};
el("rotate").onclick = () => {
  spin = !spin;
  set("rotate", spin ? "Ⅱ Пауза" : "▶ Орбита");
};
el("reset").onclick = () => {
  yaw = -0.65;
  pitch = 0.65;
  zoom = 2.35;
  scale = 1;
};
engine.onchange = el("copies").onchange = () => load();
size.onchange = () => {
  scale = 1;
  if (stereo.disabled) load();
};
function open(f?: File) {
  if (f) {
    file = f;
    load();
  }
}
el("file").onchange = () => open(el("file").files?.[0]);
window.ondragover = (e) => e.preventDefault();
window.ondrop = (e) => {
  e.preventDefault();
  open(e.dataTransfer?.files[0]);
};
el("run").onclick = () => {
  if (!r || error || busy) return;
  test = 0;
  ms = [];
  scale = 1;
  el("run").disabled = true;
};
el("tune").onclick = async () => {
  if (!r || test >= 0 || busy) return;
  busy = true;
  set("result", "Сравнение трёх профилей…");
  engine.disabled =
    el("copies").disabled =
    el("gpu").disabled =
    el("file").disabled =
      true;
  try {
    const scores = await tune(
      r,
      camera(
        scene,
        canvas.width,
        canvas.height,
        yaw,
        pitch,
        zoom,
        stereo.checked,
      ),
      opt,
    );
    opt.profile = profile.value = scores[0].profile;
    localStorage.setItem("tone-profile-" + r.info, opt.profile);
    set(
      "result",
      scores.map((s) => s.profile + " " + s.ms.toFixed(1) + " мс").join(" · "),
    );
  } catch (e) {
    fail(e);
  } finally {
    busy = false;
    last = 0;
    engine.disabled =
      el("copies").disabled =
      el("gpu").disabled =
      el("file").disabled =
        false;
  }
};
function finish() {
  const sorted = ms.slice().sort((a, b) => a - b),
    fps = (1000 * ms.length) / ms.reduce((a, b) => a + b, 0);
  const row = {
    engine: r!.info,
    scene: file.name,
    count: scene.data.length / 12,
    width: canvas.width,
    height: canvas.height,
    stereo: stereo.checked,
    fps: +fps.toFixed(2),
    median: sorted[60],
    p95: sorted[113],
    ...(el("gpu").disabled ? {} : opt),
    ...("sorts" in r!
      ? { sortUpdates: r.sorts, dropBits: null, half: true }
      : {}),
  };
  rows.push(row);
  localStorage.setItem("tone-results", JSON.stringify(rows));
  set(
    "result",
    row.engine + " · " + row.fps + " FPS · p95 " + row.p95.toFixed(1) + " мс",
  );
  test = -1;
  el("run").disabled = false;
}
rows = JSON.parse(localStorage.getItem("tone-results") || "[]");
for (const ext of ["csv", "json"])
  el(ext).onclick = () => {
    if (!rows.length) {
      set("result", "Сначала запустите тест");
      return;
    }
    const keys = Array.from(new Set(rows.flatMap((x) => Object.keys(x))));
    const data =
      ext === "json"
        ? JSON.stringify(rows, null, 2)
        : [
            keys.join(","),
            ...rows.map((row) =>
              keys
                .map(
                  (k) => '"' + String(row[k] ?? "").replaceAll('"', '""') + '"',
                )
                .join(","),
            ),
          ].join("\n");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([data]));
    a.download = "tone." + ext;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
const num = (id: string) =>
  Math.max(+el(id).min, Math.min(+el(id).max, +el(id).value));
function loop(t: number) {
  requestAnimationFrame(loop);
  if (!r || error || busy || inflight >= 2) return;
  const dt = last ? t - last : 16;
  last = t;
  avg += dt;
  if (++frames === 15) {
    if (r.gpuMs) set("api", r.info + " · GPU " + r.gpuMs.toFixed(2) + " ms");
    const fps = 15000 / avg;
    set("fps", fps.toFixed(1));
    set("ms", (avg / 15).toFixed(1));
    set("pairs", r.pairs ? Math.round(r.pairs / 1000) + "k" : "—");
    if (test < 0 && el("adaptive").checked && !el("gpu").disabled)
      scale = Math.max(
        0.5,
        Math.min(1, scale + (fps < 52 ? -0.1 : fps > 58 ? 0.05 : 0)),
      );
    avg = 0;
    frames = 0;
  }
  if (test >= 0) {
    if (test > 20) ms.push(dt);
    if (ms.length === 120) {
      finish();
      return;
    }
    yaw = ((test - 20) * Math.PI) / 60;
    pitch = 0.55;
    zoom = 2.7;
    set("result", "Кадр " + ++test + " / 140");
  } else if (spin) yaw += dt * 0.00035;
  if (!stereo.disabled) resize();
  opt = {
    ...opt,
    alpha: num("alpha") / 255,
    degree: +el("sh").value,
    stride: engine.value === "hybrid" ? +el("stride").value : 1,
    compensate: el("compensate").checked,
    dropBits: num("bits"),
    half: el("half").checked,
    minRadius: num("lod"),
  };
  try {
    r.draw(
      camera(
        scene,
        canvas.width,
        canvas.height,
        yaw,
        pitch,
        zoom,
        stereo.checked,
      ),
      opt,
    );
    inflight++;
    r.finish()
      .finally(() => inflight--)
      .catch(fail);
  } catch (e) {
    fail(e);
  }
}
requestAnimationFrame(loop);
fetch(`${import.meta.env.BASE_URL}shell.ply`)
  .then((res) => res.blob())
  .then((b) => {
    if (!file) open(new File([b], "Seashell.ply"));
  })
  .catch(fail);
