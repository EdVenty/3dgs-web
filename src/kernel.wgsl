
struct View {eye:vec4f,r:vec4f,u:vec4f,f:vec4f,size:vec4u,params:vec4f,opts:vec4u}
struct Source {pos:vec4f,s:vec4f,q:vec4f}
struct Screen {mu:vec4f, left:vec4f,right:vec4f,color:vec4f}
struct Tile {n:atomic<u32>,base:u32,cursor:atomic<u32>,start:u32,batches:u32}
struct Job {tile:u32,local:u32}
@group(0) @binding(0) var<uniform> v:View;
@group(0) @binding(1) var<storage,read> src:array<Source>;
@group(0) @binding(2) var<storage,read> sh:array<u32>;
@group(0) @binding(3) var<storage,read_write> screen:array<Screen>;
@group(0) @binding(4) var<storage,read_write> tiles:array<Tile>;
@group(0) @binding(5) var<storage,read_write> keys:array<vec2u>;
@group(0) @binding(6) var<storage,read_write> jobs:array<Job>;
@group(0) @binding(7) var<storage,read_write> stats:array<u32>;
@group(0) @binding(8) var<storage,read_write> layers:array<vec4f>;
@group(0) @binding(9) var image:texture_storage_2d<rgba8unorm,write>;
const M=32u;
const B=128u;
fn grid()->vec2u{return (v.size.xy+31u)/32u;}
fn rot(q:vec4f,x:vec3f)->vec3f{return x+2.*cross(q.xyz,cross(q.xyz,x)+q.w*x);}
fn color(i:u32,d:vec3f,dc:u32)->vec3f{
 var c=unpack4x8unorm(dc).xyz;
 if(v.opts.x==0u){return c;}
 let x=d.x;let y=d.y;let z=d.z;
 let xx=x*x;let yy=y*y;let zz=z*z;
 let a=array<f32,15>(-0.488603*y,0.488603*z,-0.488603*x,1.092548*x*y,-1.092548*y*z,0.315392*(2.*zz-xx-yy),-1.092548*x*z,0.546274*(xx-yy),-0.590044*y*(3.*xx-yy),2.890611*x*y*z,-0.457046*y*(4.*zz-xx-yy),0.373176*z*(2.*zz-3.*xx-3.*yy),-0.457046*x*(4.*zz-xx-yy),1.445306*z*(xx-yy),-0.590044*x*(xx-3.*yy));
 for(var j=0u;j<v.opts.x;j++){c+=a[j]*unpack4x8snorm(sh[i*v.opts.y+j]).xyz*(127./64.);}
 return max(c,vec3f(0));
}
fn conic(R:mat3x3f,t:vec2f,f:f32,cut:f32)->vec4f{
 let x=(v.r.xyz-v.f.xyz*t.x)*R*f;
 let y=(v.f.xyz*t.y-v.u.xyz)*R*f;
 let a=dot(x,x)+0.3;let b=dot(x,y);let c=dot(y,y)+0.3;
 return vec4f(vec3f(c,-b,a)/max(a*c-b*b,1e-10),sqrt(cut*max(a,c)));
}
// Recover opacity-aware AABB from the inverse covariance and maximum radius.
fn extent(q:vec4f)->vec2f{
 return q.w*sqrt(q.zx/max(q.x,q.z));
}
// Conditional x interval of the ellipse over a horizontal strip.
fn strip(q:vec4f,r:vec2f,mu:vec2f,y:f32,h:f32)->vec2f{
 let lo=y-mu.y;let hi=lo+h;
 if(hi < -r.y || lo>r.y){return vec2f(1e20,-1e20);}
 let slope=-q.y/q.x;
 let atX=slope*r.y*r.y/max(r.x,1e-10);
 let dy=clamp(vec2f(-atX,atX),vec2f(lo),vec2f(hi));
 let radius=sqrt(max(vec2f(0),(vec2f(r.y*r.y)-dy*dy)*(q.z/q.x-slope*slope)));
 return mu.x+slope*dy+radius*vec2f(-1,1)+vec2f(-.01,.01);
}
fn bin(i:u32,write:bool){
 let p=screen[i];
 if(p.left.w<=0.){return;}
 let r=extent(p.left);let rr=extent(p.right);
 let low=min(p.mu.xy-r,p.mu.zw-rr);let high=max(p.mu.xy+r,p.mu.zw+rr);
 if(any(high<vec2f(0))||any(low>=vec2f(v.size.xy))){return;}
 let end=min(vec2u(high)/M,grid()-1u);
 for(var y=u32(low.y)/M;y<=end.y;y++){
 var begin=u32(low.x)/M;var stop=end.x;
 if(begin<stop){
 let band=strip(p.left,r,p.mu.xy,f32(y*M),32.);
 var span=band;
 if(v.opts.w==2u){
 let b=strip(p.right,rr,p.mu.zw,f32(y*M),32.);
 span=vec2f(min(b.x,band.x),max(b.y,band.y));
 }
 if(span.x>span.y||span.y<0.){continue;}
 begin=max(begin,u32(span.x)/M);stop=min(stop,u32(span.y)/M);
 }
 for(var x=begin;x<=stop;x++){
 let id=y*grid().x+x;
 if(write){
 let j=tiles[id].base+atomicAdd(&tiles[id].cursor,1u);
 if(j<v.size.w){let z=dot(src[i].pos.xyz-v.eye.xyz,v.f.xyz);keys[j]=vec2u(bitcast<u32>(z)>>v.opts.z,i);}
 }else{atomicAdd(&tiles[id].n,1u);}
 }}
}
@compute @workgroup_size(128)
fn project(@builtin(global_invocation_id) g:vec3u){
 let i=g.x+g.y*8388480u;if(i>=v.size.z){return;}
 let s=src[i];let d=s.pos.xyz-v.eye.xyz;let z=dot(d,v.f.xyz);
 screen[i].left.w=0.;
 if(z<=v.eye.w||s.pos.w<v.params.x){return;}
 let t=vec2f(dot(d,v.r.xyz),dot(d,v.u.xyz))/z;
 let f=v.f.w/z;let h=v.r.w/z;
 let R=mat3x3f(rot(s.q,vec3f(s.s.x,0,0)),rot(s.q,vec3f(0,s.s.y,0)),rot(s.q,vec3f(0,0,s.s.z)));
 let cut=2.*log(s.pos.w/v.params.x);
 let l=conic(R,t+vec2f(h,0),f,cut);
 if(l.w<v.params.y){return;}
 var b=l;if(v.opts.w==2u){b=conic(R,t-vec2f(h,0),f,cut);}
 let m=vec2f(v.size.xy)*0.5+t*vec2f(v.f.w,-v.f.w);
 let off=vec2f((h-v.u.w)*v.f.w,0);
 var c=color(i,normalize(d),bitcast<u32>(s.s.w));
 if(v.params.w>0.){c=vec3f(quantizeToF16(c.xy),quantizeToF16(c.z));}
 screen[i]=Screen(vec4f(m+off,m-off),l,b,vec4f(c,s.pos.w));
 bin(i,false);
}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) g:vec3u){
 let i=g.x+g.y*8388480u;if(i<v.size.z){bin(i,true);}
}
// One workgroup performs a blocked exclusive scan over macro tiles.
var<workgroup> sums:array<vec3u,128>;
// Group jobs by required merge depth. Each level only sees an active prefix.
var<workgroup> hist:array<atomic<u32>,24>;
var<workgroup> cursors:array<atomic<u32>,24>;
fn depthOf(count:u32)->u32{return 32u-countLeadingZeros(max(count,1u)-1u);}
@compute @workgroup_size(128)
fn scan(@builtin(local_invocation_index) lane:u32){
 let total=grid().x*grid().y;let span=(total+127u)/128u;
 let a=lane*span;let b=min(total,a+span);
 var s=vec3u(0);
 for(var i=a;i<b;i++){
 let n=atomicLoad(&tiles[i].n);let count=(n+B-1u)/B;
 if(count>0u){atomicAdd(&hist[depthOf(count)],count);}
 s+=vec3u(n,count,select(0u,(n+511u)/512u,n>512u));
 }
 sums[lane]=s;workgroupBarrier();
 for(var step=1u;step<128u;step*=2u){
 var x=vec3u(0);if(lane>=step){x=sums[lane-step];}
 workgroupBarrier();sums[lane]+=x;workgroupBarrier();
 }
 var off=sums[lane]-s;
 if(lane<24u){
 var activeCount=0u;
 for(var k=lane+1u;k<24u;k++){activeCount+=atomicLoad(&hist[k]);}
 atomicStore(&cursors[lane],activeCount);
 let num=select(0u,activeCount,sums[127].x<=v.size.w);
 let index=9u+3u*lane;
 stats[index]=min(65535u,num);stats[index+1u]=(num+65534u)/65535u;stats[index+2u]=1u;
 }
 workgroupBarrier();
 for(var i=a;i<b;i++){
 let n=atomicLoad(&tiles[i].n);let count=(n+B-1u)/B;
 tiles[i].base=off.x;
 let parts=select(0u,(n+511u)/512u,n>512u);
 tiles[i].start=off.z;tiles[i].batches=select(0u,parts,off.z+parts<=u32(v.params.z));
 if(count>0u&&sums[127].x<=v.size.w){
 let first=atomicAdd(&cursors[depthOf(count)],count);
 for(var j=0u;j<count;j++){jobs[first+j]=Job(i,j*B);}
 }
 off+=vec3u(n,count,parts);
 }
 if(lane==0u){
 stats[0]=sums[127].x;stats[1]=select(0u,sums[127].y,sums[127].x<=v.size.w);
 stats[2]=min(sums[127].z,u32(v.params.z));
 stats[3]=min(65535u,stats[1]);stats[4]=(stats[1]+65534u)/65535u;stats[5]=1u;
 let groups=total+stats[2];
 stats[6]=min(65535u,groups);stats[7]=(groups+65534u)/65535u;stats[8]=v.opts.w;
 }
}
fn less(a:vec2u,b:vec2u)->bool{return a.x<b.x||(a.x==b.x&&a.y<b.y);}
var<workgroup> block:array<vec2u,128>;
@compute @workgroup_size(64)
fn sortLocal(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) l:u32){
 let id=w.x+w.y*65535u;

 if(id>=arrayLength(&jobs)){return;}
 let j=jobs[id];let k=tiles[j.tile].base+j.local+l;
 let n=select(0u,atomicLoad(&tiles[j.tile].n),id<stats[1]);
 let ok=j.local+l<n;let second=j.local+l+64u<n;
 block[l]=vec2u(0xffffffffu);block[l+64u]=vec2u(0xffffffffu);
 if(ok){block[l]=keys[k];}if(second){block[l+64u]=keys[k+64u];}
 workgroupBarrier();
 for(var width=2u;width<=B;width*=2u){
 for(var stride=width/2u;stride>0u;stride/=2u){
 let a=l+(l&(~(stride-1u)));let b=a+stride;
 let x=block[a];let y=block[b];
 let swap=less(y,x)==((a&width)==0u);
 block[a]=select(x,y,swap);block[b]=select(y,x,swap);workgroupBarrier();
 }}
 if(ok){keys[k]=block[l];}
 if(second){keys[k+64u]=block[l+64u];}
}
@group(0) @binding(10) var<uniform> passInfo:vec4u;
@compute @workgroup_size(128)
fn merge(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) l:u32){
 let id=w.x+w.y*65535u;if(id>=stats[1]){return;}
 let j=jobs[id];let n=atomicLoad(&tiles[j.tile].n);let x=j.local+l;
 if(x>=n){return;}
 let width=passInfo.x;let base=tiles[j.tile].base;
 if(n<=width){return;}
 let input=base+passInfo.y;let output=base+passInfo.z;
 let key=keys[input+x];
 let other=((x/width)^1u)*width;
 var low=min(other,n);var high=min(other+width,n);
 while(low<high){let m=(low+high)/2u;if(less(keys[input+m],key)){low=m+1u;}else{high=m;}}
 keys[output+(x/(width*2u))*width*2u+x%width+low-min(other,n)]=key;
}
