"""The existing rectangle draw/move/resize interaction on the CCv2 bridge."""
from floorplan_change.ui.event_component import _encoded

HTML="""
<div class="roi-toolbar"><b>Target 비교 범위</b><label>확대 <select class="roi-zoom" aria-label="ROI 도면 확대"><option value="1">100%</option><option value="1.5">150%</option><option value="2">200%</option></select></label><button type="button" class="roi-clear">선택 지우기</button></div>
<div class="roi-viewport"><canvas class="roi-canvas" aria-label="Target 비교 범위 선택" tabindex="0"></canvas></div>
<p class="roi-status" role="status" aria-live="polite"></p>
"""
CSS="""
.roi-toolbar{display:flex;align-items:center;gap:18px;flex-wrap:wrap;margin-bottom:8px}
.roi-toolbar button,.roi-toolbar select{background:var(--st-secondary-background-color,#f3f5f7);color:var(--st-text-color,#222);border:1px solid #aeb7c2;border-radius:5px;padding:5px 9px}
.roi-viewport{overflow:auto;max-height:580px;border:1px solid #b7c2cd;border-radius:6px}
.roi-canvas{display:block;cursor:crosshair;touch-action:none}
.roi-status{margin:8px 0;line-height:1.5;font-size:14px}
"""
JS="""
export default function({data,parentElement,setStateValue}) {
 const root=parentElement, canvas=root.querySelector('.roi-canvas'),ctx=canvas.getContext('2d');
 const viewport=root.querySelector('.roi-viewport'),zoom=root.querySelector('.roi-zoom'),status=root.querySelector('.roi-status');
 const image=new Image();let points=(data.points||[]).map(p=>p.slice()),start=null,drag=null,width=1,height=1;
 function publish(state){setStateValue('selection',{image_id:data.image_id,state,points:state==='complete'?points:null,event_id:Date.now()+'-'+Math.random().toString(36).slice(2)});}
 function position(event){const r=canvas.getBoundingClientRect();return [Math.min(1,Math.max(0,(event.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(event.clientY-r.top)/r.height))];}
 function draw(){
  if(!image.naturalWidth)return;ctx.clearRect(0,0,width,height);ctx.drawImage(image,0,0,width,height);
  if(points.length===4){
   ctx.beginPath();ctx.rect(0,0,width,height);ctx.moveTo(points[0][0]*width,points[0][1]*height);
   for(const [x,y] of points.slice(1))ctx.lineTo(x*width,y*height);ctx.closePath();ctx.fillStyle='rgba(30,40,55,.48)';ctx.fill('evenodd');
   ctx.beginPath();ctx.moveTo(points[0][0]*width,points[0][1]*height);for(const [x,y] of points.slice(1))ctx.lineTo(x*width,y*height);ctx.closePath();ctx.strokeStyle='#008d69';ctx.lineWidth=2;ctx.stroke();
   for(const [x,y] of points){ctx.beginPath();ctx.arc(x*width,y*height,5,0,Math.PI*2);ctx.fillStyle='white';ctx.fill();ctx.stroke();}
  }
  status.textContent=points.length===4?'밝게 보이는 영역을 비교합니다. 아래 ROI 확인 버튼을 눌러 확정하세요.':'도면 위를 드래그해 비교할 영역을 지정하세요.';
 }
 function resize(){if(!image.naturalWidth)return;const dpr=globalThis.devicePixelRatio||1;width=Math.max(100,viewport.clientWidth-2)*Number(zoom.value);height=width*image.naturalHeight/image.naturalWidth;canvas.width=Math.round(width*dpr);canvas.height=Math.round(height*dpr);canvas.style.width=width+'px';canvas.style.height=height+'px';ctx.setTransform(dpr,0,0,dpr,0,0);draw();}
 canvas.onpointerdown=event=>{
  if(event.button!==0)return;event.preventDefault();canvas.focus();start=position(event);drag=null;
  if(points.length===4){const corner=points.findIndex(p=>Math.hypot((p[0]-start[0])*width,(p[1]-start[1])*height)<12);
   if(corner>=0)drag={kind:'resize',anchor:points[(corner+2)%4]};
   else if(start[0]>=points[0][0]&&start[0]<=points[2][0]&&start[1]>=points[0][1]&&start[1]<=points[2][1])drag={kind:'move',original:points.map(p=>p.slice())};}
  if(!drag)points=[start.slice(),start.slice(),start.slice(),start.slice()];canvas.setPointerCapture(event.pointerId);draw();
 };
 canvas.onpointermove=event=>{if(!start)return;const p=position(event);
  if(drag?.kind==='move'){const a=drag.original,dx=Math.max(-a[0][0],Math.min(1-a[2][0],p[0]-start[0])),dy=Math.max(-a[0][1],Math.min(1-a[2][1],p[1]-start[1]));points=a.map(q=>[q[0]+dx,q[1]+dy]);}
  else{const a=drag?.anchor||start,x=Math.min(a[0],p[0]),y=Math.min(a[1],p[1]),b=Math.max(a[0],p[0]),c=Math.max(a[1],p[1]);points=[[x,y],[b,y],[b,c],[x,c]];}draw();
 };
 canvas.onpointerup=()=>{if(!start)return;start=null;drag=null;if((points[2][0]-points[0][0])*(points[2][1]-points[0][1])>0)publish('complete');else{points=[];publish('cleared');}draw();};
 canvas.onpointercancel=()=>{start=null;drag=null;points=(data.points||[]).map(p=>p.slice());draw();};
 const clear=()=>{points=[];start=null;drag=null;draw();publish('cleared');};
 root.querySelector('.roi-clear').onclick=clear;canvas.onkeydown=event=>{if(event.key==='Escape')clear();};zoom.onchange=resize;
 image.onload=resize;image.src=data.image;const observer=new ResizeObserver(resize);observer.observe(viewport);
 return ()=>{observer.disconnect();canvas.onpointerdown=canvas.onpointermove=canvas.onpointerup=canvas.onpointercancel=canvas.onkeydown=null;};
}
"""


def roi_picker(component,image,scope,bounds,on_selection_change,encoded=None):
    points=None
    if bounds:
        x,y,a,b=bounds;points=[[x,y],[a,y],[a,b],[x,b]]
    return component(data=dict(image=encoded if encoded is not None else _encoded(image),image_id=scope,points=points),
        key='roi_picker_'+scope,on_selection_change=on_selection_change)
