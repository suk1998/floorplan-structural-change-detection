"""Interactive paired native-image viewer with local hover crops."""
import base64

import cv2
HTML = """
<div class="controls"><label>화면 확대 <select class="zoom"><option value="1">100%</option><option value="1.5">150%</option><option value="2">200%</option><option value="3">300%</option></select></label><label><input type="checkbox" class="sync-pan" checked> 좌우 이동 연동</label></div>
<div class="panes"><div><b>Reference</b><div class="viewport"><canvas class="reference"></canvas></div></div><div><b>Target</b><div class="viewport"><canvas class="target"></canvas></div></div></div>
<div class="message" aria-live="polite"></div><div class="panes"><div>Reference 선택 부분과 주변 도면 <span class="state-reference"></span><canvas class="crop-reference"></canvas></div><div>Target 선택 부분과 주변 도면 <span class="state-target"></span><canvas class="crop-target"></canvas></div></div>
"""
CSS = """
.panes {display:grid;grid-template-columns:1fr 1fr;gap:12px}
.panes > div {min-width:0}
.viewport {overflow:auto;max-height:560px;border:1px solid #999}
.viewport canvas {display:block;cursor:pointer;max-width:none}
.controls,.message {padding:8px 0;display:flex;gap:20px;align-items:center;flex-wrap:wrap}
.crop-reference,.crop-target {display:block;width:100%;max-height:340px;object-fit:contain;object-position:left top;image-rendering:auto}
"""
JS = """
export default function({data,parentElement,setTriggerValue}) {
  const root=parentElement, images={}, canvases={}, crops={}, markers={}, visible=data.items;
  const message=root.querySelector(".message"), zoom=root.querySelector(".zoom");
  let selected=data.selected, hovered=null;
  for (const role of ["reference","target"]) {
    images[role]=new Image();
    canvases[role]=root.querySelector("."+role);
    crops[role]=root.querySelector(".crop-"+role);
  }
  function draw() {
    for (const role of ["reference","target"]) {
      const image=images[role], canvas=canvases[role], ctx=canvas.getContext("2d");
      if (!image.complete || !image.naturalWidth) continue;
      const entries=visible.map(item=>({item,geo:item[role].find(g=>g.bbox && g.status!=="UNAVAILABLE")}))
        .filter(entry=>entry.geo);
      const digits=Math.max(2,...entries.map(entry=>String(entry.item.number).length));
      const step=Math.max(24,Math.ceil(digits*7+12)), radius=(step-4)/2;
      const ratio=image.naturalHeight/image.naturalWidth;
      let width=Math.max(100,canvas.parentElement.clientWidth-2)*Number(zoom.value);
      while (Math.floor(width/step)*Math.floor(width*ratio/step)<entries.length) width+=step;
      canvas.width=Math.round(width); canvas.height=Math.round(width*ratio);
      const sx=canvas.width/image.naturalWidth, sy=canvas.height/image.naturalHeight;
      ctx.drawImage(image,0,0,canvas.width,canvas.height);
      const slots=[];
      for (let y=step/2;y<=canvas.height-step/2;y+=step)
        for (let x=step/2;x<=canvas.width-step/2;x+=step) slots.push({x,y});
      markers[role]=entries.map(({item,geo})=>{
        const [x1,y1,x2,y2]=geo.bbox, ax=(x1+x2)*sx/2, ay=(y1+y2)*sy/2;
        let best=0, distance=Infinity;
        for (let i=0;i<slots.length;i++) {
          const d=(slots[i].x-ax)**2+(slots[i].y-ay)**2;
          if (d<distance) {best=i;distance=d;}
        }
        return {item,geo,ax,ay,...slots.splice(best,1)[0],radius};
      });
      const color=role==="reference"?"#245aa2":"#b12d2d";
      for (const mark of markers[role]) {
        const active=mark.item.number===selected;
        if (Math.hypot(mark.x-mark.ax,mark.y-mark.ay)>10) {
          ctx.beginPath();ctx.moveTo(mark.ax,mark.ay);ctx.lineTo(mark.x,mark.y);
          ctx.strokeStyle=active?color:"#aeb6c0";ctx.lineWidth=active?1.5:.5;ctx.stroke();
        }
        if(active){const [a,b,c,d]=mark.geo.bbox;ctx.strokeStyle=color;ctx.lineWidth=2;ctx.strokeRect(a*sx,b*sy,(c-a)*sx,(d-b)*sy);}
        ctx.fillStyle=color;ctx.font="12px sans-serif";
        ctx.textAlign="center";ctx.textBaseline="middle";
        ctx.strokeStyle="white";ctx.lineWidth=2;
        ctx.strokeText(String(mark.item.number),mark.x,mark.y);
        ctx.fillText(String(mark.item.number),mark.x,mark.y);
      }
    }
  }
  function show(item) {
    message.textContent=item ? `선택한 변경 ${item.number} · 양쪽 원본의 대응 부분` : "목록에서 변경 항목을 선택하세요.";
    for (const role of ["reference","target"]) {
      const canvas=crops[role], ctx=canvas.getContext("2d"), image=images[role];
      const geo=item && item[role].find(g=>g.bbox && g.status!=="UNAVAILABLE");
      root.querySelector(".state-"+role).textContent=geo ? "" : "· 위치 없음";
      if (!geo || !image.naturalWidth) {canvas.width=1;canvas.height=1;canvas.style.display="none";continue;}
      const [x1,y1,x2,y2]=geo.bbox;
      const left=Math.max(0,Math.floor(x1)), top=Math.max(0,Math.floor(y1));
      const right=Math.min(image.naturalWidth,Math.ceil(x2)), bottom=Math.min(image.naturalHeight,Math.ceil(y2));
      if (left>=right || top>=bottom) {canvas.width=1;canvas.height=1;canvas.style.display="none";continue;}
      const w=Math.min(image.naturalWidth,Math.max(right-left+40,Math.ceil(image.naturalWidth*.16),200));
      const h=Math.min(image.naturalHeight,Math.max(bottom-top+40,Math.ceil(image.naturalHeight*.16),160));
      const x=Math.max(0,Math.min(image.naturalWidth-w,Math.floor((left+right-w)/2)));
      const y=Math.max(0,Math.min(image.naturalHeight-h,Math.floor((top+bottom-h)/2)));
      canvas.style.display="block";
      canvas.width=w;canvas.height=h;ctx.drawImage(image,x,y,w,h,0,0,w,h);
      const scale=w/(canvas.getBoundingClientRect().width || w);
      const pad=3*scale, lineWidth=2*scale;
      const bx=Math.max(lineWidth/2,left-x-pad), by=Math.max(lineWidth/2,top-y-pad);
      const br=Math.min(w-lineWidth/2,right-x+pad), bb=Math.min(h-lineWidth/2,bottom-y+pad);
      const color=role==="reference"?"#245aa2":"#b12d2d";
      ctx.strokeStyle=color;ctx.lineWidth=lineWidth;ctx.strokeRect(bx,by,br-bx,bb-by);
      ctx.fillStyle=color;ctx.font=`bold ${12*scale}px sans-serif`;
      ctx.textAlign="center";ctx.textBaseline="alphabetic";
      const labelY=by>=14*scale?by-2*scale:Math.min(h-2*scale,by+12*scale);
      ctx.fillText(String(item.number),(bx+br)/2,labelY);
    }
  }
  function hit(role,event) {
    const canvas=canvases[role], rect=canvas.getBoundingClientRect();
    const x=(event.clientX-rect.left)*canvas.width/rect.width, y=(event.clientY-rect.top)*canvas.height/rect.height;
    return (markers[role] || []).find(mark=>(x-mark.x)**2+(y-mark.y)**2<=mark.radius**2)?.item;
  }
  for (const role of ["reference","target"]) {
    canvases[role].onmousemove=event=>{const item=hit(role,event); const next=item?.number ?? null;
      if (hovered!==next) {hovered=next;show(item || visible.find(v=>v.number===selected));draw();}};
    canvases[role].onmouseleave=()=>{hovered=null;show(visible.find(v=>v.number===selected));draw();};
    canvases[role].onclick=event=>{const item=hit(role,event);if(item){selected=item.number;show(item);draw();setTriggerValue("clicked",item.number);}};
    images[role].onload=()=>{draw();show(visible.find(v=>v.number===selected));};
    images[role].src=data[role];
  }
  zoom.onchange=draw;
  let synchronizing=false;
  for(const role of ["reference","target"]) {
    const source=canvases[role].parentElement, other=canvases[role==="reference"?"target":"reference"].parentElement;
    source.onscroll=()=>{
      if(synchronizing || root.querySelector('.sync-pan')?.checked===false)return;
      synchronizing=true;
      const fraction=(value,total,size)=>total>size?value/(total-size):0;
      other.scrollLeft=fraction(source.scrollLeft,source.scrollWidth,source.clientWidth)*Math.max(0,other.scrollWidth-other.clientWidth);
      other.scrollTop=fraction(source.scrollTop,source.scrollHeight,source.clientHeight)*Math.max(0,other.scrollHeight-other.clientHeight);
      if(typeof requestAnimationFrame==='function')requestAnimationFrame(()=>{synchronizing=false;});else synchronizing=false;
    };
  }
  const observer=new ResizeObserver(draw);observer.observe(canvases.reference.parentElement);observer.observe(canvases.target.parentElement);
  show(visible.find(v=>v.number===selected));
  return ()=>{observer.disconnect();for(const role of ["reference","target"])canvases[role].parentElement.onscroll=null;};
}
"""


def _encoded(image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("원본 도면 표시 이미지를 생성하지 못했습니다.")
    return "data:image/png;base64," + base64.b64encode(encoded).decode("ascii")


def event_viewer(viewer, reference, target, events, rows, selected, *, key, on_clicked_change, encoded=None):
    by_id = {event["event_id"]: event for event in events}
    items = [{"number": row["번호"], "status": row["검증 상태"], "description": row["설명"],
              "reference": by_id[row["Event ID"]]["reference_geometry"],
              "target": by_id[row["Event ID"]]["target_geometry"]} for row in rows]
    return viewer(data={"reference": encoded["reference"] if encoded else _encoded(reference), "target": encoded["target"] if encoded else _encoded(target),
                        "items": items, "selected": selected},
                  key=key, on_clicked_change=on_clicked_change)
