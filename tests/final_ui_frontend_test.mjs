import './event_viewer_frontend_test.mjs';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const source=fs.readFileSync(new URL('../floorplan_change/ui/final_roi.py',import.meta.url),'utf8');
const js=source.match(/JS="""\r?\n([\s\S]*?)\r?\n"""/)[1].replace('export default function','function component');
function mount(id){
 const calls=[],nodes={};const ctx=new Proxy({},{get:(o,k)=>o[k]??(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
 nodes['.roi-canvas']={style:{},getContext:()=>ctx,focus(){},setPointerCapture(){},getBoundingClientRect(){return {left:0,top:0,width:parseFloat(this.style.width),height:parseFloat(this.style.height)}}};
 nodes['.roi-viewport']={clientWidth:1002};nodes['.roi-zoom']={value:'1'};nodes['.roi-status']={};nodes['.roi-clear']={};
 const sandbox={Image:class{constructor(){this.naturalWidth=1000;this.naturalHeight=500}set src(v){this.onload()}},ResizeObserver:class{observe(){}disconnect(){}},globalThis:{devicePixelRatio:2}};
 vm.runInNewContext(js,sandbox);sandbox.component({data:{image_id:id,image:'pdf-preview',points:null},parentElement:{querySelector:q=>nodes[q]},setStateValue:(k,v)=>calls.push(JSON.parse(JSON.stringify(v)))});
 return {canvas:nodes['.roi-canvas'],nodes,calls};
}
const a=mount('first'),b=mount('second');
const ev=(x,y)=>({button:0,clientX:x,clientY:y,pointerId:1,preventDefault(){}});
a.canvas.onpointerdown(ev(100,50));a.canvas.onpointermove(ev(900,450));a.canvas.onpointerup();
assert.deepEqual(a.calls.at(-1).points,[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]);
assert.equal(a.calls.at(-1).image_id,'first');assert.equal(b.calls.length,0);
a.canvas.onpointerdown(ev(500,250));a.canvas.onpointermove(ev(700,350));a.canvas.onpointerup();
assert.deepEqual(a.calls.at(-1).points,[[.19999999999999998,.19999999999999998],[1,.19999999999999998],[1,1],[.19999999999999998,1]]);
a.canvas.onpointerdown(ev(200,100));a.canvas.onpointermove(ev(0,0));a.canvas.onpointerup();
assert.deepEqual(a.calls.at(-1).points,[[0,0],[1,0],[1,1],[0,1]]);
a.nodes['.roi-clear'].onclick();assert.equal(a.calls.at(-1).state,'cleared');assert.equal(a.calls.at(-1).points,null);
console.log('Final ROI: normalized drawing, move clamp, corner resize, clear, DPR and isolated instances passed.');

// Exercise the shared viewer's paired numbering, selection, zoom and pan.
const viewerSource=fs.readFileSync(new URL('../floorplan_change/ui/event_component.py',import.meta.url),'utf8');
const viewerJS=viewerSource.match(/JS = """\r?\n([\s\S]*?)\r?\n"""/)[1].replace('export default function','function component');
const nodes={},labels={reference:[],target:[]},clicked=[];
for(const role of ['reference','target']){
 const ctx=new Proxy({fillText:(number,x,y)=>labels[role].push({number,x,y})},{get:(o,k)=>o[k]??(()=>{}),set:(o,k,v)=>(o[k]=v,true)});
 nodes['.'+role]={parentElement:{clientWidth:400,clientHeight:300,scrollWidth:1200,scrollHeight:900,scrollLeft:0,scrollTop:0},getContext:()=>ctx,
  getBoundingClientRect(){return {left:0,top:0,width:this.width,height:this.height}}};
 nodes['.crop-'+role]={style:{},getContext:()=>new Proxy({},{get:()=>()=>{}}),getBoundingClientRect:()=>({width:300})};
 nodes['.state-'+role]={};
}
nodes['.message']={};nodes['.zoom']={value:'1'};nodes['.sync-pan']={checked:true};
const viewerVM={Image:class{constructor(){this.naturalWidth=2382;this.naturalHeight=1684;this.complete=false}set src(v){this.complete=true;this.onload()}},ResizeObserver:class{observe(){}disconnect(){}},requestAnimationFrame:f=>f()};
vm.runInNewContext(viewerJS,viewerVM);
const geometry=bbox=>[{bbox,status:'OBSERVED'}];
const cleanup=viewerVM.component({parentElement:{querySelector:q=>nodes[q]},setTriggerValue:(name,n)=>clicked.push([name,n]),data:{reference:'r',target:'t',selected:1,items:[
 {number:1,reference:geometry([200,200,220,220]),target:geometry([210,200,230,220])},
 {number:2,reference:geometry([500,400,530,430]),target:geometry([510,400,540,430])}
]}});
for(const role of ['reference','target'])assert.deepEqual(labels[role].slice(-2).map(m=>m.number),['1','2']);
const chosen=labels.target.at(-1);nodes['.target'].onclick({clientX:chosen.x,clientY:chosen.y});
assert.deepEqual(clicked,[['clicked',2]]);assert.match(nodes['.message'].textContent,/변경 2/);
nodes['.zoom'].value='3';nodes['.zoom'].onchange();
assert.equal(nodes['.reference'].width,1194);assert.equal(nodes['.target'].width,1194);
const l=nodes['.reference'].parentElement,r=nodes['.target'].parentElement;
r.scrollWidth=1400;r.scrollHeight=1200;l.scrollLeft=400;l.scrollTop=300;l.onscroll();
assert.equal(r.scrollLeft,500);assert.equal(r.scrollTop,450);
nodes['.sync-pan'].checked=false;l.scrollLeft=800;l.onscroll();assert.equal(r.scrollLeft,500);
cleanup();assert.equal(l.onscroll,null);assert.equal(r.onscroll,null);
console.log('Paired viewer: same numbers, canvas selection, shared 300% zoom, proportional pan and cleanup passed.');
