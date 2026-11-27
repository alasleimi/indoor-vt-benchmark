import './site-runtime.js';
const $=id=>document.getElementById(id),esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt=x=>Number.isFinite(x)?x.toFixed(4):'—';
let overview,receipts=[],field,serial=0;
const params=new URLSearchParams(location.search);
async function api(url,post=false){const r=await fetch(url,{method:post?'POST':'GET'}),v=await r.json();if(!r.ok)throw Error(v.error||r.statusText);return v;}
function choices(id,items,wanted){$(id).innerHTML=items.map(([v,t])=>`<option value="${esc(v)}">${esc(t)}</option>`).join('');if(items.some(([v])=>String(v)===String(wanted)))$(id).value=wanted;}
function receipt(){return receipts.find(r=>r.label===$('method').value&&String(r.level)===$('noise').value);}
function noiseChoices(wanted){const levels=[...new Set(receipts.filter(r=>r.label===$('method').value).map(r=>r.level))].sort((a,b)=>a-b);choices('noise',levels.map(x=>[x,`σ ${x} m`]),wanted);}
function render(){
 if(!field)return;const d=field,poly=d.scene.polygon_xy,xs=poly.map(p=>p[0]),ys=poly.map(p=>p[1]);
 const [x0,y0,x1,y1]=d.bounds_xy||[Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)],W=900,H=600,pad=42,s=Math.min((W-2*pad)/(x1-x0),(H-2*pad)/(y1-y0));
 const ox=(W-(x1-x0)*s)/2,oy=(H-(y1-y0)*s)/2;
 const X=x=>ox+(x-x0)*s,Y=y=>H-oy-(y-y0)*s,pt=p=>`${X(p[0])},${Y(p[1])}`;
 const cell=Math.max(x1-x0,y1-y0)/(Number($('resolution').value)-1),cap=.85*cell;
 let html=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="SMART-LEA refinement vector field"><defs><marker id="blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#2455a4"/></marker><marker id="red" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#bc332e"/></marker><clipPath id="roomclip"><polygon points="${poly.map(pt).join(' ')}"/></clipPath></defs><polygon points="${poly.map(pt).join(' ')}" fill="#fafcfd" stroke="#586d78" stroke-width="2"/>`;
 for(const box of d.scene.obstacles||[])html+=`<polygon points="${box.footprint_xy.map(pt).join(' ')}" fill="#c99e62" fill-opacity="${d.height <= box.height_m ? .32 : .12}" stroke="#ae8251"><title>Obstacle height ${box.height_m} m</title></polygon>`;
 html+='<g clip-path="url(#roomclip)">';
 d.vectors.forEach((v,i)=>{
  const a=v[$('kind').value],len=Math.hypot(a[0],a[1]),scale=len?($('equal-arrows').checked?cap/len:Math.min(1,cap/len)):0;
  const end=[v.point[0]+a[0]*scale,v.point[1]+a[1]*scale],change=v.position_error_after-v.position_error_before;
  const neutral=Math.abs(change)<=1e-9,good=change<0,col=neutral?'#888':good?'#2455a4':'#bc332e';
  const arrow=len>1e-12?`<line x1="${X(v.point[0])}" y1="${Y(v.point[1])}" x2="${X(end[0])}" y2="${Y(end[1])}" stroke="${col}" stroke-width="1.5" ${neutral?'':`marker-end="url(#${good?'blue':'red'})"`}/>`:'';
  html+=`<g data-vector="${i}"><circle cx="${X(v.point[0])}" cy="${Y(v.point[1])}" r="3" fill="${v.status==='ok'?col:'#888'}"/>${arrow}<circle cx="${X(v.point[0])}" cy="${Y(v.point[1])}" r="9" fill="transparent"/></g>`;
 });
 html+=`<polyline points="${d.trajectory.map(pt).join(' ')}" fill="none" stroke="#161e25" stroke-width="3" stroke-dasharray="5 3"/>`;
 const t=d.truth,init=d.initial,end=d.trajectory.at(-1);html+=`<path d="M${X(t[0])} ${Y(t[1])-9}l9 9-9 9-9-9z" fill="white" stroke="#101f28" stroke-width="2"><title>True receiver ${t.map(fmt).join(', ')}</title></path><circle cx="${X(init[0])}" cy="${Y(init[1])}" r="6" fill="#101f28"><title>Saved initializer</title></circle><rect x="${X(end[0])-5}" y="${Y(end[1])-5}" width="10" height="10" fill="#101f28"><title>Refined endpoint</title></rect></g><text x="${W/2}" y="${H-5}" text-anchor="middle" fill="#566b75">Receiver x (m) · [${fmt(x0)}, ${fmt(x1)}]</text><text x="14" y="${H/2}" transform="rotate(-90 14 ${H/2})" text-anchor="middle" fill="#566b75">Receiver y (m) · [${fmt(y0)}, ${fmt(y1)}]</text></svg>`;
 $('plot').innerHTML=html;
 $('plot').onpointermove=e=>{const g=e.target.closest('[data-vector]');if(!g)return;const v=d.vectors[Number(g.dataset.vector)];$('hover').textContent=`Start (${v.point.map(fmt).join(', ')}) m → (${v.updated.map(fmt).join(', ')}) m. Δxyz = (${v.displacement.map(fmt).join(', ')}) m. ${v.matches} matches; ${v.status}. Position error ${fmt(v.position_error_before)} → ${fmt(v.position_error_after)} m. Fixed-assignment range RMSE ${fmt(v.range_rmse_before)} → ${fmt(v.range_rmse_after)} m.`;};
}
async function load(){
 const n=++serial,r=receipt();if(!r)return;$('status').className='';$('status').textContent='Computing the actual SMART-LEA updates…';$('refresh').disabled=true;$('result').hidden=true;
 const q=new URLSearchParams({trial:r.id,case:$('case').value||'0',query:$('query').value||'0',ap:$('ap').value,height:$('height').value,resolution:$('resolution').value,focus:$('focus').value,radius:$('radius').value});
 try{const d=await api('/api/lea-field?'+q,true);if(n!==serial)return;field=d;
 choices('case',d.cases.map(c=>[c.index,`${c.obstacles} obstacles · ${c.layout} · realization ${c.realization}`]),d.case);
 choices('query',d.query_ids.map((id,i)=>[i,`Query ${id}`]),d.query);
 $('height').max=d.scene.ceiling_m;$('height').placeholder=d.truth[2].toFixed(3);$('result').hidden=false;
 const err=p=>Math.hypot(...p.map((x,i)=>x-d.truth[i]));const improved=d.vectors.filter(v=>v.position_error_after<v.position_error_before-1e-9).length;
 $('summary').innerHTML=`<strong>${esc(d.source_label)} · AP ${esc(d.ap)} · σ ${d.sigma} m</strong><br>Initializer error ${fmt(err(d.initial))} m → refined error ${fmt(err(d.trajectory.at(-1)))} m. ${d.parameters.iterations} selected iterations. ${improved}/${d.vectors.length} grid starts improve after one update.<br>Source counts: ${esc(Object.entries(d.source_counts).map(([a,n])=>`${a}: ${n}`).join(' · '))}. Query height ${fmt(d.truth[2])} m; field slice ${fmt(d.height)} m.`;
 $('definition').textContent=d.definition;$('parameters').textContent=JSON.stringify({parameters:d.parameters,peak_unification:d.unify,receipt:d.trial,saved_endpoint_difference_m:d.saved_endpoint_difference_m,trace:d.trace.map(t=>({status:t.status,matches:t.matches,range_rmse_before:t.range_rmse_before,range_rmse_after:t.range_rmse_after,updated:t.updated}))},null,2);
 $('status').textContent='Field ready. Hover arrows for measurements.';history.replaceState(null,'','?'+q);render();
 }catch(e){if(n===serial){$('status').className='error';$('status').textContent=e.message;}}finally{if(n===serial)$('refresh').disabled=false;}
}
async function start(){try{
 if(globalThis.VT_STATIC){$('status').textContent='Interactive numerical updates run in the local Python viewer at http://127.0.0.1:8771/smart-lea.html.';return;}
 overview=await api('/api/overview');receipts=overview.evaluation.filter(r=>(r.method==='joint'||r.method.startsWith('smart_lea')||/_(lea|joint)$/.test(r.method))&&r.outcome);
 const selected=receipts.find(r=>r.id===params.get('trial'))||receipts.find(r=>r.label==='smart_lea_ununified'&&r.level===.1)||receipts[0];
 choices('method',[...new Set(receipts.map(r=>r.label))].map(label=>[label,overview.methods.find(m=>m.label===label&&m.group==='pipeline')?.title||label]),selected?.label);
 noiseChoices(selected?.level);for(const id of ['ap','height','resolution','focus','radius'])if(params.has(id))$(id).value=params.get(id);
 if(params.has('case'))choices('case',[[params.get('case'),'Loading saved case…']],params.get('case'));if(params.has('query'))choices('query',[[params.get('query'),'Loading query…']],params.get('query'));
 $('method').onchange=()=>{noiseChoices($('noise').value);choices('case',[[0,'Loading…']],0);choices('query',[[0,'Loading…']],0);load();};
 for(const id of ['noise','case','query','ap','height','resolution','focus','radius'])$(id).onchange=()=>{if(id==='noise')choices('case',[[0,'Loading…']],0);if(id==='case'||id==='noise')choices('query',[[0,'Loading…']],0);load();};
 $('kind').onchange=render;$('equal-arrows').onchange=render;$('refresh').onclick=load;await load();
 }catch(e){$('status').className='error';$('status').textContent=e.message;}}
start();
