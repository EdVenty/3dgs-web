import type { Scene, Camera } from "./scene.js";
import { binary } from "./simd.js";
function workerMain() {
  let n = 0,
    size = 0,
    a: Float32Array,
    depth: Function | undefined;
  const count = new Uint32Array(65536);
  self.onmessage = ({ data }) => {
    if (data.xyz) {
      n = data.n;
      size = data.xyz.length / 3;
      a = new Float32Array(size * 4);
      try {
        const e = new WebAssembly.Instance(new WebAssembly.Module(data.binary))
          .exports;
        const mem = e.memory as WebAssembly.Memory;
        mem.grow(Math.ceil((size * 16) / 65536));
        a = new Float32Array(mem.buffer);
        depth = e.depth as Function;
      } catch {}
      a.set(data.xyz);
      return;
    }
    const [x, y, z] = data;
    if (depth) depth(size * 4, x, y, z);
    else
      for (let i = 0; i < n; i++)
        a[i + size * 3] = x * a[i] + y * a[i + size] + z * a[i + 2 * size];
    const d = a.subarray(size * 3),
      out = new Uint32Array(n);
    let min = Infinity,
      max = -Infinity;
    for (let i = 0; i < n; i++) {
      min = Math.min(d[i], min);
      max = Math.max(d[i], max);
    }
    const f = 65535 / (max - min || 1);
    count.fill(0);
    for (let i = 0; i < n; i++) {
      d[i] = ((max - d[i]) * f) | 0;
      count[d[i]]++;
    }
    for (let j = 0, k = 0; j < count.length; j++) {
      let v = count[j];
      count[j] = k;
      k += v;
    }
    for (let i = 0; i < n; i++) out[count[d[i]]++] = i;
    (self as any).postMessage(out, [out.buffer]);
  };
}
export async function createGL(canvas: HTMLCanvasElement, s: Scene) {
  const gl = canvas.getContext("webgl2", { antialias: false, alpha: false })!;
  if (!gl) throw Error("WebGL2 unavailable");
  const prog = gl.createProgram()!;
  function shader(type: number, source: string) {
    const sh = gl.createShader(type)!;
    gl.shaderSource(
      sh,
      "#version 300 es\nprecision highp float;precision highp int;\n" + source,
    );
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS))
      throw Error(gl.getShaderInfoLog(sh) || "GLSL error");
    gl.attachShader(prog, sh);
    gl.deleteShader(sh);
  }
  shader(
    gl.VERTEX_SHADER,
    `
layout(location=0) in uint id;
uniform highp sampler2D tex;
uniform vec3 eye,R,U,F;
uniform vec4 view;
out vec2 uv;out vec4 col;
vec3 rot(vec4 q,vec3 p){return p+2.*cross(q.xyz,cross(q.xyz,p)+q.w*p);}
void main(){
ivec2 slot=ivec2(int(id%1024u)*3,int(id/1024u));
vec4 p=texelFetch(tex,slot,0);vec3 d=p.xyz-eye;float z=dot(d,F);
if(z<0.0001){gl_Position=vec4(2.,2.,2.,1.);return;}
vec4 s=texelFetch(tex,slot+ivec2(1,0),0),q=texelFetch(tex,slot+ivec2(2,0),0);
mat3 m=mat3(rot(q,vec3(s.x,0,0)),rot(q,vec3(0,s.y,0)),rot(q,vec3(0,0,s.z)));
vec2 t=vec2(dot(d,R),dot(d,U))/z;
vec3 x=(R-t.x*F)*m*view.z/z,y=(U-t.y*F)*m*view.z/z;
float a=sqrt(dot(x,x)+.3),b=dot(x,y)/a,c=sqrt(max(.0,dot(y,y)+.3-b*b));
uv=(vec2(gl_VertexID&1,gl_VertexID>>1)*2.-1.)*3.32;
vec2 pos=(t+vec2(view.w,0))*view.z+mat2(a,b,0.,c)*uv;
gl_Position=vec4(2.*pos/view.xy,0.,1.);
col=vec4(vec3((uvec3(floatBitsToUint(s.w))>>uvec3(0,8,16))&255u)/255.,p.w);
}`,
  );
  shader(
    gl.FRAGMENT_SHADER,
    `
in vec2 uv;in vec4 col;out vec4 frag;
void main(){float a=col.a*exp(-.5*dot(uv,uv));if(a<.00392)discard;frag=vec4(col.rgb*a,a);}`,
  );
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
    throw Error(gl.getProgramInfoLog(prog) || "Link");
  gl.useProgram(prog);
  const n = s.data.length / 12,
    h = Math.ceil(n / 1024),
    size = Math.ceil(n / 4) * 4;
  if (h > gl.getParameter(gl.MAX_TEXTURE_SIZE))
    throw Error("WebGL texture limit");
  const tex = gl.createTexture();
  gl.bindTexture(gl.TEXTURE_2D, tex);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, 3072, h);
  if (n >= 1024)
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      3072,
      Math.floor(n / 1024),
      gl.RGBA,
      gl.FLOAT,
      s.data,
    );
  if (n % 1024)
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      h - 1,
      3 * (n % 1024),
      1,
      gl.RGBA,
      gl.FLOAT,
      s.data.subarray((n - (n % 1024)) * 12),
    );
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribIPointer(0, 1, gl.UNSIGNED_INT, 4, 0);
  gl.vertexAttribDivisor(0, 1);
  gl.enable(gl.BLEND);
  gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  const url = URL.createObjectURL(
    new Blob(["(" + workerMain.toString() + ")()"], {
      type: "text/javascript",
    }),
  );
  const worker = new Worker(url);
  URL.revokeObjectURL(url);
  const xyz = new Float32Array(size * 3);
  for (let i = 0; i < n; i++)
    for (let j = 0; j < 3; j++) xyz[j * size + i] = s.data[12 * i + j];
  worker.postMessage({ xyz, n, binary }, [xyz.buffer]);
  let busy = false,
    ready = false,
    dir = "";
  worker.onmessage = (e) => {
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, e.data, gl.DYNAMIC_DRAW);
    busy = false;
    ready = true;
  };
  const uni = (name: string) => gl.getUniformLocation(prog, name);
  function draw(c: Camera) {
    if (!busy && dir !== c.forward.join()) {
      dir = c.forward.join();
      busy = true;
      worker.postMessage(c.forward);
    }
    gl.clearColor(0.033, 0.043, 0.063, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (!ready) return;
    const eyes = c.baseline ? 2 : 1,
      w = canvas.width / eyes,
      h = canvas.height;
    gl.uniform3fv(uni("R"), c.right);
    gl.uniform3fv(uni("U"), c.up);
    gl.uniform3fv(uni("F"), c.forward);
    for (let e = 0; e < eyes; e++) {
      const b = (e - 0.5) * (c.baseline || 0);
      gl.uniform3fv(
        uni("eye"),
        c.eye.map((v, i) => v + b * c.right[i]),
      );
      gl.uniform4f(uni("view"), w, h, c.focal, b / (c.convergence || 1));
      gl.viewport(w * e, 0, w, h);
      gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n);
    }
  }
  return {
    draw,
    get ready() {
      return ready;
    },
    info: "WebGL 2 · DC",
    pairs: 0,
    finish: async () => gl.finish(),
    destroy() {
      worker.terminate();
      gl.deleteProgram(prog);
      gl.deleteTexture(tex);
      gl.deleteBuffer(buf);
    },
  };
}
