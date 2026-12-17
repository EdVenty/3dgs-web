import type { Camera } from "../src/scene";
export async function external(
  name: string,
  canvas: HTMLCanvasElement,
  file: File,
) {
  const w = canvas.width,
    h = canvas.height,
    fov = (Math.atan(0.5 / 0.95) * 360) / Math.PI;
  const url = URL.createObjectURL(file);
  let frame: (c: Camera) => void, dispose: () => void;
  if (name === "PlayCanvas" || name === "SuperSplat") {
    const pc = await import("playcanvas");
    let app: any, cam: any;
    if (name === "SuperSplat") {
      const { createViewer } =
        await import("@playcanvas/supersplat-viewer/viewer");
      const { defaultSettings } =
        await import("@playcanvas/supersplat-viewer/settings");
      await import("@playcanvas/supersplat-viewer/viewer.css");
      const div = document.createElement("div");
      div.style.cssText = "width:100%;height:100%;position:absolute";
      canvas.replaceWith(div);
      const viewer = await createViewer({
        container: div,
        settings: defaultSettings(),
        contentUrl: url,
        contentFilename: "scene.ply",
        ui: false,
      } as any);
      app = viewer.app;
      for (let t = 0; !viewer.state.loaded; t++) {
        if (t > 600) throw Error("Viewer timeout");
        await new Promise((r) => setTimeout(r, 50));
      }
      viewer.state.inputEnabled = false;
      cam = app.root.findComponent("camera").entity;
      dispose = () => viewer.destroy();
    } else {
      app = new pc.Application(canvas, {
        graphicsDeviceOptions: { antialias: false },
      });
      cam = new pc.Entity();
      cam.addComponent("camera", {
        clearColor: new pc.Color(0.033, 0.043, 0.063),
      });
      app.root.addChild(cam);
      const asset = new pc.Asset("scene", "gsplat", {
        url,
        filename: "scene.ply",
      });
      await new Promise<void>((ok, fail) => {
        asset.ready(() => ok());
        asset.on("error", fail);
        app.assets.add(asset);
        app.assets.load(asset);
      });
      const e = new pc.Entity();
      e.addComponent("gsplat", { asset });
      app.root.addChild(e);
      dispose = () => app.destroy();
    }
    app.autoRender = false;
    app.graphicsDevice.maxPixelRatio = 1;
    app.setCanvasResolution(pc.RESOLUTION_FIXED, w, h);
    frame = (c) => {
      const sign = name === "SuperSplat" ? [-1, -1, 1] : [1, 1, 1];
      const xyz = (v: number[]) =>
        new pc.Vec3(v[0] * sign[0], v[1] * sign[1], v[2] * sign[2]);
      cam.camera.fov = fov;
      cam.camera.horizontalFov = false;
      cam.camera.nearClip = 0.001;
      cam.camera.farClip = 10000;
      cam.setPosition(xyz(c.eye));
      cam.lookAt(xyz(c.eye.map((x, i) => x + c.forward[i])), xyz(c.up));
      app.root.syncHierarchy();
      app.render();
    };
  } else if (name === "gsplat.js") {
    const g = await import("gsplat"),
      scene = new g.Scene(),
      cam = new g.Camera(),
      r = new g.WebGLRenderer(canvas);
    r.setSize(w, h);
    cam.data.setSize(w, h);
    cam.data.fx = cam.data.fy = h * 0.95;
    await g.PLYLoader.LoadFromFileAsync(file, scene);
    frame = (c) => {
      cam.position = new g.Vector3(...c.eye);
      const [a, b, d] = c.right,
        [x, y, z] = c.up,
        [i, j, k] = c.forward;
      cam.rotation = g.Quaternion.FromMatrix3(
        new g.Matrix3(a, -x, i, b, -y, j, d, -z, k),
      );
      r.render(scene, cam);
    };
    dispose = () => r.dispose();
  } else {
    const T = await import("three");
    const r = new T.WebGLRenderer({ canvas, antialias: false }),
      scene = new T.Scene(),
      cam = new T.PerspectiveCamera(fov, w / h, 0.001, 10000);
    r.setSize(w, h, false);
    r.setClearColor(0x080b10);
    let update = () => {},
      clean = () => {};
    if (name === "Spark") {
      const { SplatMesh } = await import("@sparkjsdev/spark");
      const mesh = new SplatMesh({
        fileBytes: new Uint8Array(await file.arrayBuffer()),
        fileName: "scene.ply",
      });
      await mesh.initialized;
      scene.add(mesh);
      clean = () => mesh.dispose();
    } else {
      const GS: any = await import("@mkkellogg/gaussian-splats-3d");
      const viewer = new GS.Viewer({
        renderer: r,
        camera: cam,
        threeScene: scene,
        selfDrivenMode: false,
        useBuiltInControls: false,
        sharedMemoryForWorkers: false,
        gpuAcceleratedSort: false,
      });
      await viewer.addSplatScene(url, {
        format: GS.SceneFormat.Ply,
        showLoadingUI: false,
        splatAlphaRemovalThreshold: 1,
      });
      update = () => viewer.update();
      clean = () => viewer.dispose();
      frame = (c) => {
        orient(c);
        update();
        viewer.render();
      };
    }
    function orient(c: Camera) {
      cam.position.fromArray(c.eye);
      cam.up.fromArray(c.up);
      cam.lookAt(
        cam.position.clone().add(new T.Vector3().fromArray(c.forward)),
      );
      cam.updateMatrixWorld();
    }
    if (name === "Spark")
      frame = (c) => {
        orient(c);
        r.render(scene, cam);
      };
    dispose = () => {
      clean();
      r.dispose();
    };
  }
  return {
    info: name,
    pairs: 0,
    draw: frame!,
    finish: async () => {},
    destroy() {
      dispose();
      URL.revokeObjectURL(url);
    },
  };
}
