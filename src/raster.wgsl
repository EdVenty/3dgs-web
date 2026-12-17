

struct Item {q:vec4f,mu:vec2f,rgba:vec4f}
var<workgroup> cache:array<Item,128>;
var<workgroup> stopped:atomic<u32>;
var<workgroup> mask:array<atomic<u32>,128>;
var<workgroup> doneCount:u32;
var<workgroup> range:vec3u;
fn outputPixel(xy:vec2u,eye:u32,sum:vec4f){
 if(all(xy<v.size.xy)){
 textureStore(image,xy+vec2u(eye*v.size.x,0),vec4f(sum.xyz+sum.w*vec3f(.033,.043,.063),1));
 }
}
fn layerIndex(k:u32,e:u32,p:vec2u)->u32{return (k*v.opts.w+e)*1024u+(p.y%M)*M+p.x%M;}
// One cooperative group per macro tile or depth slice. Sixteen lanes
// process an 8x8 tile, four adjacent pixels per lane.
@compute @workgroup_size(256)
fn render(@builtin(workgroup_id) w:vec3u,@builtin(local_invocation_index) lane:u32){
 let total=grid().x*grid().y;
 let segment=w.x+w.y*65535u;
 var tile=segment;
 let split=segment>=total;
 let layer=segment-total;
 if(split){
  var a=0u;var b=total;
  while(a<b){let m=(a+b)/2u;if(tiles[m].start<=layer){a=m+1u;}else{b=m;}}
  tile=a-1u;
 }
 let e=w.z;
 let origin=vec2u(tile%grid().x,tile/grid().x)*M;
 let fine=lane/16u;
 let xy=origin+vec2u((fine%4u)*8u+(lane%2u)*4u,(fine/4u)*8u+(lane%16u)/2u);
 let n=atomicLoad(&tiles[tile].n);
 if(lane==0u){
  let begin=select(0u,(layer-tiles[tile].start)*512u,split);
  let skip=(split!=(tiles[tile].batches>0u))||stats[0]>v.size.w||segment>=total+stats[2];
  range=vec3u(begin,select(n,min(n,begin+512u),split),u32(skip));
 }
 let bounds=workgroupUniformLoad(&range);
 if(bounds.z!=0u){return;}
 let runs=(max(n,1u)-1u)/B;
 let offset=tiles[tile].base+((32u-countLeadingZeros(runs))%2u)*v.size.w;
 let pos=vec2f(xy)+0.5;
 var red=vec4f(0);var green=red;var blue=red;var trans=vec4f(1);
 for(var j=bounds.x;j<bounds.y;j+=128u){
  // Both banks start zeroed. Clear the idle bank before the existing barrier.
  let bank=((j/128u)&1u)*64u;
  if(lane<64u){atomicStore(&mask[(64u-bank)+lane],0u);}
  if(lane<128u&&j+lane<bounds.y){
   let p=screen[keys[offset+j+lane].y];
   let mu=select(p.mu.xy,p.mu.zw,e==1u);let q=select(p.left,p.right,e==1u);
   cache[lane]=Item(q,mu,p.color);
   let r=extent(q);
   let local=mu-vec2f(origin);
   let lo=vec2u(max(vec2f(0),local-r+0.499))/8u;
   let hi=min(vec2u(3),vec2u(max(vec2f(0),local+r-0.499))/8u);
   for(var y=lo.y;y<=hi.y;y++){
    var start=lo.x;var end=hi.x;
    if(hi.x>lo.x){
     let span=strip(q,r,local,f32(y*8u),8.);
     start=max(start,u32(span.x)/8u);end=min(end,u32(span.y)/8u);
    }
    for(var x=start;x<=end;x++){
     atomicOr(&mask[bank+16u*y+4u*x+lane/32u],1u<<(lane%32u));
    }
   }
  }
  workgroupBarrier();
  for(var word=0u;word<4u;word++){
   var bits=atomicLoad(&mask[bank+fine*4u+word]);
   while(bits!=0u&&any(trans>vec4f(.0001))){
    let i=word*32u+countTrailingZeros(bits);
    bits=bits&(bits-1u);
    let r=cache[i];
    let dx=pos.x-r.mu.x+vec4f(0,1,2,3);
    let dy=pos.y-r.mu.y;
    let power=dx*(dx*r.q.x+2.*dy*r.q.y)+dy*dy*r.q.z;
    let alpha=min(vec4f(.99),r.rgba.w*exp2(-.72134752*power));
    let weight=select(vec4f(0),trans*alpha,(alpha>=vec4f(v.params.x))&(trans>vec4f(.0001)));
    red+=weight*r.rgba.r;green+=weight*r.rgba.g;blue+=weight*r.rgba.b;
    trans-=weight;
   }
  }
  workgroupBarrier();
 }
 for(var i=0u;i<4u;i++){
  let pixel=xy+vec2u(i,0);
  let sum=vec4f(red[i],green[i],blue[i],trans[i]);
  if(split){layers[layerIndex(layer,e,pixel)]=sum;}else{outputPixel(pixel,e,sum);}
 }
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



