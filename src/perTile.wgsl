

struct Item {q:vec4f,mu:vec2f,rgba:vec4f}
var<workgroup> cache:array<Item,64>;
var<workgroup> stopped:atomic<u32>;
var<workgroup> mask:array<atomic<u32>,2>;
var<workgroup> doneCount:u32;
var<workgroup> range:vec3u;
fn outputPixel(xy:vec2u,eye:u32,sum:vec4f){
 if(all(xy<v.size.xy)){
 textureStore(image,xy+vec2u(eye*v.size.x,0),vec4f(sum.xyz+sum.w*vec3f(.033,.043,.063),1));
 }
}
fn layerIndex(k:u32,e:u32,p:vec2u)->u32{return (k*v.opts.w+e)*1024u+(p.y%M)*M+p.x%M;}
@compute @workgroup_size(8,8)
fn render(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) lane:u32,@builtin(local_invocation_id) l:vec3u){
 let eyes=v.opts.w;
 let total=grid().x*grid().y;
 let id=w.x+w.y*65535u;
 let segment=id/16u;let fine=vec2u(id%4u,(id/4u)%4u);
 var tile=segment;
 let split=segment>=total;
 let layer=segment-total;
 if(split){
 var a=0u;var b=total;
 while(a<b){let m=(a+b)/2u;if(tiles[m].start<=layer){a=m+1u;}else{b=m;}}
 tile=a-1u;
 }
 let e=w.z;
 let origin=vec2u(tile%grid().x,tile/grid().x)*M+fine*8u;
 let xy=origin+l.xy;
 let n=atomicLoad(&tiles[tile].n);
 let pieces=tiles[tile].batches;
 if(lane==0u){
 let begin=select(0u,(layer-tiles[tile].start)*512u,split);
 let skip=(split!=(pieces>0u))||stats[0]>v.size.w||any(origin>=v.size.xy)||segment>=total+stats[2];
 range=vec3u(begin,select(n,min(n,begin+512u),split),u32(skip));
 }
 let bounds=workgroupUniformLoad(&range);
 if(bounds.z!=0u){return;}
 let first=bounds.x;let last=bounds.y;
 let runs=(max(n,1u)-1u)/B;
 let offset=tiles[tile].base+((32u-countLeadingZeros(runs))%2u)*v.size.w;
 var sum=vec4f(0,0,0,1);
 let pos=vec2f(xy)+0.5;
 for(var j=first;j<last;j+=64u){
 if(lane==0u){atomicStore(&stopped,0u);}
 if(lane<2u){atomicStore(&mask[lane],0u);}
 workgroupBarrier();
 let k=j+lane;
 var item:Item;
 if(k<last){
 let p=screen[keys[offset+k].y];
 let mu=select(p.mu.xy,p.mu.zw,e==1u);let q=select(p.left,p.right,e==1u);
 if(all(abs(mu-vec2f(origin)-4.)<=vec2f(q.w+3.5))){
 item=Item(q,mu,p.color);
 atomicOr(&mask[lane/32u],1u<<(lane%32u));
 }
 }
 cache[lane]=item;
 workgroupBarrier();
 for(var word=0u;word<2u&&sum.w>0.0001;word++){
 var bits=atomicLoad(&mask[word]);
 while(bits!=0u){
 let i=word*32u+countTrailingZeros(bits);
 bits=bits&(bits-1u);
 let r=cache[i];
 let d=pos-r.mu;
 let power=dot(d*d,r.q.xz)+2.*d.x*d.y*r.q.y;
 let alpha=min(.99,r.rgba.w*exp(-.5*power));
 if(alpha>=v.params.x){sum=vec4f(sum.xyz+sum.w*alpha*r.rgba.xyz,sum.w*(1.-alpha));if(sum.w<=.0001){break;}}
 }}
 if(sum.w<=.0001){atomicAdd(&stopped,1u);}
 workgroupBarrier();
 if(lane==0u){doneCount=atomicLoad(&stopped);}
 if(workgroupUniformLoad(&doneCount)==64u){break;}
 }
 if(split){layers[layerIndex(layer,e,xy)]=sum;}else{outputPixel(xy,e,sum);}
}
@compute @workgroup_size(8,8)
fn compose(@builtin(global_invocation_id) g:vec3u){
 if(any(g.xy>=v.size.xy)){return;}
 let tile=g.x/M+grid().x*(g.y/M);
 let n=tiles[tile].batches;
 if(stats[0]>v.size.w){textureStore(image,g.xy+vec2u(g.z*v.size.x,0),vec4f(0.5,0.05,0.1,1));return;}
 if(n==0u){return;}
 var s=vec4f(0,0,0,1);
 for(var i=0u;i<n;i++){let p=layers[layerIndex(tiles[tile].start+i,g.z,g.xy)];s=vec4f(s.xyz+s.w*p.xyz,s.w*p.w);if(s.w<=.0001){break;}}
 outputPixel(g.xy,g.z,s);
}
