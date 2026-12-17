// The projection stage shares the HiGS camera, covariance, SH, contour
// and opacity definitions. Draw order is near to far, computed on the GPU.
struct Quad { center: vec2f, axis: vec2f, shear: f32, radius: f32, rg:u32, ba:u32 }
@group(0) @binding(11) var<storage,read> order:array<u32>;
@group(0) @binding(12) var<storage,read_write> projected:array<Quad>;
@group(0) @binding(13) var<storage,read> stream:array<Quad>;
@compute @workgroup_size(128)
fn prepare(@builtin(global_invocation_id) g:vec3u){
 let k=g.x+g.y*8388480u;
 if(k>=v.size.z){return;}
 let slot=k+g.z*v.size.z;
 // Coalesced access to geometry and SH. Only the compact vertex cache
 // is gathered in depth order.
 let i=k*v.size.w;var s=src[i];if(v.size.w>1u){s.pos.w=1.-pow(1.-s.pos.w,f32(v.size.w)/(v.params.z*v.params.z));}
 let d=s.pos.xyz-v.eye.xyz;
 let z=dot(d,v.f.xyz);
 projected[slot].radius=0.;if(v.opts.w==1u){ranks[k]=vec2u(65536u,0);}
 if(z<=v.eye.w||s.pos.w<=v.params.x){return;}
 let sign=select(1.,-1.,g.z==1u);
 let t=vec2f(dot(d,v.r.xyz)+sign*v.r.w,dot(d,v.u.xyz))/z;
 let mu=vec2f(v.size.xy)*.5+(t-vec2f(sign*v.u.w,0))*vec2f(v.f.w,-v.f.w);
 let R=mat3x3f(rot(s.q,vec3f(s.s.x,0,0)),rot(s.q,vec3f(0,s.s.y,0)),rot(s.q,vec3f(0,0,s.s.z)));
 let cut=-2.*log(v.params.x/s.pos.w);
 let raw=conic(R,t,v.f.w/z,cut);
 let q=vec4f(raw.xyz/(v.params.z*v.params.z),raw.w*v.params.z);
 if(q.w<v.params.y){return;}
 let r=extent(q);
 if(any(mu+r<vec2f(0))||any(mu-r>=vec2f(v.size.xy))){return;}
 // For partial views of large slanted ellipses, cull the empty corners.
 if(any(mu<vec2f(0))||any(mu>=vec2f(v.size.xy))){
  let band=strip(q,r,mu,0.,f32(v.size.y));
  if(band.x>f32(v.size.x)||band.y<0.){return;}
 }
 if(v.opts.w==1u){recordDepth(k,s.pos.xyz);}
 let col=color(i,normalize(d),bitcast<u32>(s.s.w));
 // A triangular square root of the projected covariance gives a tight
 // parallelogram even at grazing angles, avoiding a full eigen-decomposition.
 let shear=-q.y/q.x*r.y;
 projected[slot]=Quad(mu,vec2f(sqrt(cut/q.x),r.y),shear,sqrt(cut),
   pack2x16float(col.xy),pack2x16float(vec2f(col.z,s.pos.w)));
}
struct Vertex { @builtin(position) pos:vec4f, @location(0) uv:vec2f, @location(1) @interpolate(flat) rgba:vec4f }
@vertex fn vertex(@builtin(vertex_index) vid:u32,@builtin(instance_index) instance:u32)->Vertex{
 let id=vid&3u;
 let batches=(v.size.z+255u)/256u;
 let eye=select(0u,1u,instance>=batches);
 let key=(instance-eye*batches)*256u+(vid>>2u);
 if(key>=order[v.size.z]){return Vertex(vec4f(2,2,2,1),vec2f(0),vec4f(0));}
 let p=stream[eye*v.size.z+order[key]];
 if(p.radius<=0.){return Vertex(vec4f(2,2,2,1),vec2f(0),vec4f(0));}
 let uv=vec2f(f32(id&1u),f32(id>>1u))*2.-1.;
 let pixel=p.center+p.axis*uv+vec2f(p.shear*uv.y,0);
 let ndc=(pixel/vec2f(v.size.xy)*2.-1.)*vec2f(1,-1);
 return Vertex(vec4f(ndc,0,1),uv*p.radius,vec4f(unpack2x16float(p.rg),unpack2x16float(p.ba)));
}
@fragment fn fragment(p:Vertex)->@location(0) vec4f{
 let a=min(.99,p.rgba.w*exp2(-.72134752*dot(p.uv,p.uv)));
 if(a<v.params.x){discard;}
 return vec4f(a*p.rgba.xyz,a);
}
@group(0) @binding(14) var accum:texture_2d<f32>;
@vertex fn cover(@builtin(vertex_index)i:u32)->@builtin(position) vec4f{
 return vec4f(array<vec2f,3>(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3))[i],0,1);
}
@fragment fn background(@builtin(position)p:vec4f)->@location(0) vec4f{
 let s=textureLoad(accum,vec2i(p.xy),0);
 return vec4f(s.rgb+(1.-s.a)*vec3f(.033,.043,.063),1.);
}


// Local ranks and exclusive prefixes implement a 16-bit counting sort.
// Index n of the output holds the number of visible splats.
@group(0) @binding(15) var<storage,read_write> histogram:array<atomic<u32>>;
@group(0) @binding(16) var<storage,read_write> ranks:array<vec2u>;
@group(0) @binding(17) var<storage,read_write> offsets:array<u32>;
@group(0) @binding(18) var<storage,read_write> sorted:array<u32>;
@group(0) @binding(19) var<storage,read_write> args:array<u32>;
@group(0) @binding(20) var<uniform> depthRange:vec4f;

@compute @workgroup_size(256)
fn countDepth(@builtin(global_invocation_id) g:vec3u){
 let i=g.x+g.y*16776960u;
 if(i>=v.size.z){return;}
 if(stream[i].radius==0. && (v.opts.w==1u || stream[i+v.size.z].radius==0.)){
  ranks[i]=vec2u(65536u,0);return;
 }
 recordDepth(i,src[i*v.size.w].pos.xyz);
}
fn recordDepth(i:u32,point:vec3f){
 let t=dot(point-depthRange.xyz,v.f.xyz)*depthRange.w+.5;
 let bin=min(65535u,u32(t*65536.));
 ranks[i]=vec2u(bin,atomicAdd(&histogram[bin],1u));
}
var<workgroup> prefix:array<u32,256>;
fn inclusive(x:u32,l:u32)->u32{
 prefix[l]=x;workgroupBarrier();
 for(var step=1u;step<256u;step*=2u){
  let y=select(0u,prefix[(l-step)&255u],l>=step);
  workgroupBarrier();prefix[l]+=y;workgroupBarrier();
 }
 return prefix[l];
}
@compute @workgroup_size(256)
fn scanBins(@builtin(global_invocation_id) g:vec3u,@builtin(local_invocation_index) l:u32){
 let x=atomicLoad(&histogram[g.x]);
 let sum=inclusive(x,l);
 atomicStore(&histogram[g.x],sum-x);
 if(l==255u){offsets[g.x/256u]=sum;}
}
@compute @workgroup_size(256)
fn scanGroups(@builtin(local_invocation_index) l:u32){
 let x=offsets[l];let sum=inclusive(x,l);
 offsets[l]=sum-x;
 if(l==255u){
 sorted[v.size.z]=sum;
 args[0]=1536u;args[1]=(sum+255u)/256u;args[2]=0u;args[3]=0u;args[4]=0u;
 }
}
@compute @workgroup_size(256)
fn emitOrder(@builtin(global_invocation_id) g:vec3u){
 let i=g.x+g.y*16776960u;
 if(i>=v.size.z){return;}
 let r=ranks[i];
 if(r.x==65536u){return;}
 sorted[offsets[r.x/256u]+atomicLoad(&histogram[r.x])+r.y]=i;
}


