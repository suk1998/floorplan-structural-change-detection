// Run with Node.js: node tests/roi_frontend_test.mjs
// Tests the component's real event handlers against a small DOM harness.
import fs from "node:fs";
import vm from "node:vm";
import assert from "node:assert/strict";
import crypto from "node:crypto";

const html = fs.readFileSync(new URL("../floorplan_change/ui/roi_frontend/index.html", import.meta.url), "utf8");
const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const messages = [], listeners = {}, elements = {};
const context2d = new Proxy({}, {get: (obj, name) => obj[name] ?? (() => {}), set:(obj,name,value)=>(obj[name]=value,true)});
for (const id of ["drawing","viewport","status","clear","zoom"]) {
  elements[id] = {style:{},clientWidth:1000,value:"1",handlers:{},attributes:{},
    addEventListener(name, fn){this.handlers[name]=fn;},
    getContext(){return context2d;},
    getBoundingClientRect(){return {left:0,top:0,width:parseFloat(this.style.width),height:parseFloat(this.style.height)};},
    setAttribute(name,value){this.attributes[name]=value;},
    focus(){},setPointerCapture(){}};
}
const parent = {postMessage(message){messages.push(JSON.parse(JSON.stringify(message)));}};
const sandbox = {
  document:{getElementById:id=>elements[id],body:{scrollHeight:800},
            documentElement:{style:{setProperty(){}}}},
  window:{parent,devicePixelRatio:1,addEventListener:(name,fn)=>listeners[name]=fn},
  Image:class {constructor(){this.naturalWidth=1000;this.naturalHeight=700;}set src(value){this.onload?.();}},
  ResizeObserver:class {observe(){}},
  crypto, console
};
vm.runInNewContext(script, sandbox, {filename:"roi_frontend.js"});
const render = (id="page1", points=null) => listeners.message({source:parent,
  data:{type:"streamlit:render",args:{image:"local-test-image",image_id:id,points}}});
const pointer = (event,x,y) => {
  const rect=elements.drawing.getBoundingClientRect();
  elements.drawing.handlers[event]({button:0,pointerId:1,clientX:x*rect.width,clientY:y*rect.height,preventDefault(){}});
};
const last = () => messages.filter(m=>m.type==="streamlit:setComponentValue").at(-1).value;
const roundedPoints = () => last().points.map(point=>point.map(v=>Math.round(v*1e8)/1e8));

render();
assert.equal(messages.filter(m=>m.type==="streamlit:setComponentValue").length,0);
pointer("pointerdown",.1,.1);
assert.equal(last().state,"editing");
render();
pointer("pointermove",.8,.8);
pointer("pointerup",.8,.8);
assert.equal(last().state,"complete");
assert.deepEqual(roundedPoints(),[[.1,.1],[.8,.1],[.8,.8],[.1,.8]]);
render("page1",last().points);
pointer("pointerdown",.4,.4);
assert.equal(last().state,"editing");
render("page1",null);
pointer("pointermove",.5,.5);
pointer("pointerup",.5,.5);
assert.deepEqual(roundedPoints(),[[.2,.2],[.9,.2],[.9,.9],[.2,.9]]);
pointer("pointerdown",.2,.2);
pointer("pointermove",.3,.3);
pointer("pointerup",.3,.3);
assert.equal(last().state,"complete");
assert.deepEqual(roundedPoints(),[[.3,.3],[.9,.3],[.9,.9],[.3,.9]]);
elements.clear.onclick();
assert.equal(last().state,"cleared");
assert.equal(last().points,null);
render("page2");
elements.zoom.value="2";
elements.zoom.onchange();
pointer("pointerdown",.1,.1);
pointer("pointermove",.4,.4);
pointer("pointerup",.4,.4);
assert.equal(last().image_id,"page2");
assert.deepEqual(roundedPoints(),[[.1,.1],[.4,.1],[.4,.4],[.1,.4]]);
elements.drawing.handlers.keydown({key:"Escape"});
assert.equal(last().state,"cleared");
console.log("ROI frontend: rectangle, move, resize, rerun, clear, page reset and zoom passed.");
