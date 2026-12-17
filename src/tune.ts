import type { Options } from "./gpu.js";
import type { Camera } from "./scene.js";
/** Compare scheduling strategies at identical precision. Call without competing draws. */
export async function tune(
  renderer: {
    draw: (c: Camera, o: Options) => void;
    finish: () => Promise<void>;
  },
  cam: Camera,
  options: Options,
) {
  const results = [] as { profile: Options["profile"]; ms: number }[];
  await renderer.finish();
  for (const profile of ["desktop", "mobile", "reference"] as const) {
    const settings = { ...options, profile };
    for (let j = 0; j < 2; j++) {
      renderer.draw(cam, settings);
      await renderer.finish();
    }
    const times: number[] = [];
    for (let j = 0; j < 5; j++) {
      const t = performance.now();
      renderer.draw(cam, settings);
      await renderer.finish();
      times.push(performance.now() - t);
    }
    results.push({ profile, ms: times.sort((a, b) => a - b)[2] });
  }
  return results.sort((a, b) => a.ms - b.ms);
}
