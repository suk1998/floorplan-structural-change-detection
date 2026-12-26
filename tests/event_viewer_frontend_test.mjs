// Run with Node.js: node tests/event_viewer_frontend_test.mjs
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const source = fs.readFileSync(new URL("../floorplan_change/ui/event_component.py", import.meta.url), "utf8");
const script = source.match(/JS = """\r?\n([\s\S]*?)\r?\n"""/)[1]
  .replace("export default function", "function component");

function render(bbox, width = 2382, height = 1684, status = "OBSERVED") {
  const draws = {reference: [], target: []};
  const marks = {reference: [], target: []};
  const nodes = {};
  for (const role of ["reference", "target"]) {
    const ctx = new Proxy({}, {get: (obj, key) => obj[key] ?? (() => {}), set: (obj, key, value) => (obj[key] = value, true)});
    const cropCtx = {drawImage: (...args) => draws[role].push(args.slice(1)),
      strokeRect: (...args) => marks[role].push({kind: "box", args}),
      fillText: (...args) => marks[role].push({kind: "label", args})};
    nodes["." + role] = {width: 0, height: 0, parentElement: {clientWidth: 400},
      getContext: () => ctx};
    nodes[".crop-" + role] = {style: {}, getContext: () => cropCtx,
      getBoundingClientRect() { return {width: Math.min(this.width, 300)}; }};
    nodes[".state-" + role] = {textContent: ""};
  }
  nodes[".message"] = {textContent: ""};
  nodes[".zoom"] = {value: "1"};
  const root = {querySelector: selector => nodes[selector]};
  const sandbox = {Image: class {
    constructor() { this.naturalWidth = width; this.naturalHeight = height; this.complete = false; }
    set src(value) { this.complete = true; this.onload(); }
  }, ResizeObserver: class { observe() {} disconnect() {} }};
  vm.runInNewContext(script, sandbox);
  const geometry = [{bbox, status}];
  sandbox.component({parentElement: root, setTriggerValue() {}, data: {
    reference: "ref", target: "target", selected: 1,
    items: [{number: 1, description: "차이", reference: geometry, target: geometry}]
  }});
  return {draws, marks, nodes};
}

for (const role of ["reference", "target"]) {
  const center = render([1200, 800, 1212, 812]);
  assert.deepEqual(center.draws[role].at(-1), [1015, 671, 382, 270, 0, 0, 382, 270]);
  const box = center.marks[role].filter(mark => mark.kind === "box").at(-1).args;
  assert.ok(box[0] < 185 && box[1] < 129 && box[0] + box[2] > 197 && box[1] + box[3] > 141);
  assert.equal(center.marks[role].filter(mark => mark.kind === "label").at(-1).args[0], "1");

  const edge = render([2370, 1672, 2382, 1684]);
  assert.deepEqual(edge.draws[role].at(-1), [2000, 1414, 382, 270, 0, 0, 382, 270]);
  const edgeBox = edge.marks[role].filter(mark => mark.kind === "box").at(-1).args;
  assert.ok(edgeBox[0] >= 0 && edgeBox[1] >= 0 && edgeBox[0] + edgeBox[2] <= 382 && edgeBox[1] + edgeBox[3] <= 270);

  const large = render([200, 200, 900, 600]);
  assert.deepEqual(large.draws[role].at(-1), [180, 180, 740, 440, 0, 0, 740, 440]);

  const smallImage = render([5, 5, 15, 15], 100, 80);
  assert.deepEqual(smallImage.draws[role].at(-1), [0, 0, 100, 80, 0, 0, 100, 80]);

  const unavailable = render(null, 2382, 1684, "UNAVAILABLE");
  assert.equal(unavailable.nodes[".crop-" + role].style.display, "none");
  assert.equal(unavailable.nodes[".state-" + role].textContent, "· 위치 없음");
  assert.equal(unavailable.marks[role].length, 0);
}
console.log("Event viewer: numbered context boxes, image edges, large regions and missing locations passed.");
