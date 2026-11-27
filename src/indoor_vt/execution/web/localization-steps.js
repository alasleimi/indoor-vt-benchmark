import './site-runtime.js';

const $ = id => document.getElementById(id);
const esc = x => String(x ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (x, n=5) => Number.isFinite(x) ? x.toFixed(n) : '—';
const xyz = p => p.map(x => fmt(x, 4)).join(', ');
const distance = (a, b) => Math.hypot(...a.map((x, i) => x-b[i]));
const url = new URLSearchParams(location.search);
let overview, receipts=[], data, steps=[], cursor=0, epoch=0, busy=false, custom=false, picking=false, projection;
let camera=null, drag=null, suppressMapClick=false;

async function api(path, query) {
  const response = await fetch(path + (query ? '?' + new URLSearchParams(query) : ''), {method:query ? 'POST' : 'GET'});
  const value = await response.json();
  if (!response.ok) throw Error(value.error || response.statusText);
  return value;
}
function choices(id, values, wanted) {
  $(id).innerHTML = values.map(([v,t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('');
  if (values.some(([v]) => String(v) === String(wanted))) $(id).value = wanted;
}
function receipt() { return receipts.find(r => r.label === $('method').value && String(r.level) === $('noise').value); }
function noiseChoices(wanted) {
  const levels = [...new Set(receipts.filter(r => r.label === $('method').value).map(r => r.level))].sort((a,b)=>a-b);
  choices('noise', levels.map(x => [x, x]), wanted);
}
function caseChoices(wanted) {
  choices('layout', [...new Map(data.cases.map(c => [c.layout, [c.layout, `${c.obstacles} obstacles · ${c.layout}`]])).values()], wanted.layout);
  const cases = data.cases.filter(c => c.layout === $('layout').value);
  choices('realization', cases.map(c => [c.index, `Realization ${c.realization}`]), wanted.index);
}
function controls() {
  const stopped=Boolean(data && cursor===steps.length-1 && steps[cursor]?.terminal);
  $('workspace').setAttribute('aria-busy', String(busy));
  $('next').disabled = busy || !data || stopped;
  $('previous').disabled = busy || !data || cursor === 0;
  for (const id of ['reset','set-start','pick-start','history-go']) $(id).disabled = busy || !data;
  $('next').textContent = busy ? 'Calculating…' : cursor < steps.length-1 ? 'Forward →' : stopped ? 'Stopped' : 'Next step →';
  $('next').title = stopped ? 'Refinement failed. Reset or choose another query or pipeline to start again.' : 'Compute the next SMART-LEA update';
}
function status(text, error=false) { $('status').textContent=text; $('status').className=error?'error':''; }
function failureReason(step) {
  if(step.status==='fallback_no_matches') return 'No query peaks were matched to the reconstructed VTs.';
  if(step.fit?.status==='insufficient_3d_geometry') return step.matches<4
    ? `Only ${step.matches} peaks were matched to VTs. This 3D solver requires at least four matched VTs with non-coplanar coordinates.`
    : `${step.matches} peaks were matched, but their VT coordinates do not span three dimensions. This solver requires non-coplanar VTs.`;
  return `The range solver failed (${step.fit?.status || step.status}).`;
}
function stoppedMessage(step) {
  return `${failureReason(step)} Returned to ${custom?'the alternate starting estimate':'the MPUrge-MAP initializer'}. Further clicks cannot continue a failed run.`;
}
function initialize(point=data.initial, alternate=false) {
  custom=alternate; picking=false;
  steps=[{updated:[...point], status:'ok', matches:null, associations:[], displacement:[0,0,0], position_error_m:distance(point,data.truth)}];
  cursor=0; $('pick-start').setAttribute('aria-pressed','false');
  ['x','y','z'].forEach((axis,i) => $('start-'+axis).value=point[i]);
  render();
}
async function load(ci=0, qi=0) {
  const r=receipt(); if (!r) return;
  const generation=++epoch;
  // Keep the existing map in the document while replacing a query. Hiding it
  // collapses the page height and forces the browser to scroll back to the top.
  busy=true; controls(); $('workspace').hidden=!data;
  status('Loading the saved VT map and inspecting the query’s MPUrge-MAP neighbors…');
  try {
    const value=await api('/api/lea-stepper', {trial:r.id,case:ci,query:qi,ap:$('ap').value});
    if (generation!==epoch) return;
    data=value; caseChoices(data.cases[data.case]);
    choices('query', data.query_ids.map((id,i)=>[i,`Query ${id} · (${xyz(data.query_xyz[i])}) m`]),data.query);
    $('workspace').hidden=false; busy=false; initialize();
    const params=new URLSearchParams({trial:r.id,case:data.case,query:data.query,ap:data.ap});
    history.replaceState(null,'','?'+params);
    $('parameters').textContent=JSON.stringify({parameters:data.parameters,peak_unification:data.unify,receipt:data.trial},null,2);
    $('verification').textContent=`Recomputed MPUrge-MAP initializer differs from saved initializer by ${data.initializer.saved_difference_m.toExponential(3)} m. The replay starts from the saved coordinate. Saved SMART-LEA budget: ${data.saved_iterations} iterations; saved status: ${data.saved_status}.`;
    status(data.initializer.saved_difference_m>1e-7 ? 'Initializer replay differs from the saved result; see the verification details.' : 'Ready. Click a query circle, or press Next step →.', data.initializer.saved_difference_m>1e-7);
  } catch(error) {
    if(generation===epoch) { data=null; status(error.message,true); }
  } finally { if(generation===epoch) { busy=false; controls(); } }
}
async function forward() {
  if(busy || !data) return;
  if(cursor<steps.length-1) { cursor++; render(); return; }
  const generation=epoch, current=steps[cursor];
  if(current.terminal) return;
  busy=true; controls(); status(`Computing SMART-LEA iteration ${cursor+1}…`);
  try {
    const next=await api('/api/lea-stepper', {action:'step',trial:data.trial,case:data.case,query:data.query,ap:data.ap,
      point:current.updated.join(','),initial:steps[0].updated.join(','),previous_status:current.status});
    if(generation!==epoch) return;
    steps.push(next); cursor++; busy=false; render();
    status(next.terminal ? `Refinement stopped at iteration ${cursor}. Returned to the starting estimate; the reason is shown below the controls.` :
      distance(next.updated,current.updated)<1e-10 ? 'No measurable movement in this iteration. You can keep stepping.' : 'Step complete. Press → to recompute associations and move again.');
  } catch(error) { if(generation===epoch) status(error.message,true); }
  finally { if(generation===epoch) { busy=false; controls(); } }
}
function table(headers, rows) {
  return `<table><thead><tr>${headers.map(h=>`<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.length?rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join(''):`<tr><td colspan="${headers.length}">No matches available.</td></tr>`}</tbody></table>`;
}
function render() {
  if(!data) return;
  const current=steps[cursor], delta=cursor ? distance(current.updated,steps[cursor-1].updated) : 0;
  const sourceCount=Object.values(data.sources).reduce((sum,points)=>sum+points.length,0);
  $('source-summary').textContent=Object.entries(data.sources).map(([ap,v])=>`${ap}: ${v.length} VTs`).join(' · ')+' · fixed saved map';
  $('map-summary').textContent=`${data.initializer.neighbors.length} references · initial error ${fmt(distance(data.initial,data.truth),4)} m`;
  $('lea-summary').textContent=current.terminal ? `Stopped at iteration ${cursor} · ${current.matches} matched peaks` : `${cursor} iterations displayed · saved budget ${data.saved_iterations} · continue without a cap`;
  $('step-title').textContent=cursor ? current.terminal ? `Stopped at iteration ${cursor}` : `SMART-LEA iteration ${cursor}` : custom ? 'Alternate starting estimate' : 'MPUrge-MAP initialization';
  $('step-subtitle').textContent=`${steps.length-1} iteration${steps.length===2?'':'s'} attempted${custom?' · alternate start':cursor>data.saved_iterations?' · beyond saved budget':''}`;
  const notice=$('trajectory-notice');
  notice.classList.toggle('stopped',Boolean(current.terminal || sourceCount<4));
  notice.textContent=current.terminal ? stoppedMessage(current) : !cursor && sourceCount<4
    ? `This saved map has only ${sourceCount} VTs across the selected APs. The current 3D solver needs at least four non-coplanar matched VTs, so it cannot refine this position.`
    : cursor && delta<1e-10 ? `No measurable 3D movement in iteration ${cursor}; the estimates overlap. The update succeeded, so you can continue stepping.`
    : 'Arrows show actual changes in the estimate. Zero movement produces no arrow; small movements can require zooming.';
  $('metrics').innerHTML=[['3D position error',`${fmt(current.position_error_m)} m`],['Movement this step',`${fmt(delta)} m`],['Assigned peaks',current.matches ?? '—'],['Range RMSE after',current.range_rmse_after==null?'—':`${fmt(current.range_rmse_after)} m`]].map(([k,v])=>`<div><span>${k}</span><strong>${v}</strong></div>`).join('');
  let note=`Estimate (x, y, z) = (${xyz(current.updated)}) m. `;
  if(!cursor) note+=custom ? 'The query fingerprint is unchanged; refinement will begin at this alternate coordinate.' : 'MPUrge-MAP has initialized the position from weighted reference coordinates. Next runs the first SMART-LEA update.';
  else if(current.terminal) note+=stoppedMessage(current);
  else note+=`Recomputed ${current.matches} peak-to-VT assignments, then minimized their squared range residuals over x, y and z. Range RMSE ${fmt(current.range_rmse_before)} → ${fmt(current.range_rmse_after)} m. Solver: ${current.fit?.status || 'ok'} (${current.fit?.evaluations ?? '—'} evaluations).`;
  if(!custom && data.ap==='A+B' && cursor===data.saved_iterations) note+=` Difference from saved endpoint: ${distance(current.updated,data.saved_final).toExponential(3)} m.`;
  $('step-note').textContent=note;
  $('evidence-title').textContent=cursor ? `Assignments used by iteration ${cursor}` : 'MPUrge-MAP’s selected reference positions';
  $('evidence-note').textContent=cursor ? 'Pairs are chosen at the preceding estimate and held fixed for this coordinate update. Residual = predicted range − measured range. APs are matched separately.' : 'These are the references used by the A+B initializer. D is the mean of the AP-specific, coverage-adjusted dissimilarities. The normalized weights sum to one.';
  $('evidence').innerHTML=cursor ? table(['AP','Query peak','VT','Measured (m)','Predicted before (m)','Residual before (m)','Residual after (m)','Pair dissimilarity'],(current.associations||[]).map(a=>[esc(a.ap),a.peak,a.vt,fmt(a.measured),fmt(a.predicted_before),fmt(a.residual_before),fmt(a.residual_after),fmt(a.cost)])) : table(['Reference ID','Position (x, y, z) m','D (A+B)','D (A)','D (B)','Weight'],data.initializer.neighbors.map(n=>[n.id,xyz(n.xyz),fmt(n.dissimilarity),fmt(n.per_ap.A),fmt(n.per_ap.B),fmt(n.weight)]));
  $('history-step').max=steps.length-1; $('history-step').value=cursor;
  $('history').innerHTML=table(['Step','Position (x, y, z) m','Error (m)','Movement (m)','Matches','Status'],steps.slice(-30).map((s,i)=>{const k=Math.max(0,steps.length-30)+i;return [`<button data-step="${k}">${k}</button>`,xyz(s.updated),fmt(s.position_error_m),fmt(k?distance(s.updated,steps[k-1].updated):0),s.matches??'—',esc(s.status)];}));
  renderMap(); controls();
}

function renderMap() {
  const axes={xy:[0,1],xz:[0,2],yz:[1,2]}[$('projection').value], [a,b]=axes;
  const allVT=Object.entries(data.sources).flatMap(([ap,v])=>v.map((p,k)=>({ap,k,p})));
  const poly=data.scene.polygon_xy;
  const room=$('projection').value==='xy' ? poly.map(p=>[...p,0]) : (()=>{
    const low=Math.min(...poly.map(p=>p[a])), high=Math.max(...poly.map(p=>p[a]));
    return [[low,0],[high,0],[high,data.scene.ceiling_m],[low,data.scene.ceiling_m]].map(([x,z])=>a===0?[x,0,z]:[0,x,z]);
  })();
  let points=steps.slice(0,cursor+1).map(s=>s.updated).concat([data.truth,data.initial]);
  if($('zoom').value!=='path') points.push(...room);
  if($('zoom').value==='all') points.push(...allVT.map(v=>v.p));
  let minx=Math.min(...points.map(p=>p[a])),maxx=Math.max(...points.map(p=>p[a]));
  let miny=Math.min(...points.map(p=>p[b])),maxy=Math.max(...points.map(p=>p[b]));
  const margin=Math.max(.12,Math.max(maxx-minx,maxy-miny)*.07);
  minx-=margin;maxx+=margin;miny-=margin;maxy+=margin;
  const W=980,H=590,pad=45,fitScale=Math.min((W-2*pad)/(maxx-minx),(H-2*pad)/(maxy-miny));
  const view=camera || {x:(minx+maxx)/2,y:(miny+maxy)/2,scale:fitScale};
  const {scale}=view;
  minx=view.x-(W/2-pad)/scale; maxx=view.x+(W/2-pad)/scale;
  miny=view.y-(H/2-pad)/scale; maxy=view.y+(H/2-pad)/scale;
  const X=x=>W/2+(x-view.x)*scale,Y=y=>H/2-(y-view.y)*scale;
  const pt=p=>`${X(p[a])},${Y(p[b])}`;
  projection={axes,...view,fitScale,W,H,inverse:(x,y)=>[view.x+(x-W/2)/scale,view.y-(y-H/2)/scale]};
  $('zoom-level').textContent=`${fmt(scale/fitScale,scale/fitScale<10?1:0)}×`;
  let svg=`<svg viewBox="0 0 ${W} ${H}" aria-label="Pick a query and inspect its 3D localization trajectory in projection"><defs><marker id="step-arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L10 5L0 10z" fill="#a82439"/></marker><clipPath id="plot-clip"><rect x="${pad}" y="12" width="${W-2*pad}" height="${H-pad}"/></clipPath></defs>`;
  for(let i=0;i<=5;i++) {
    const x=minx+(maxx-minx)*i/5,y=miny+(maxy-miny)*i/5;
    svg+=`<line x1="${X(x)}" y1="${Y(miny)}" x2="${X(x)}" y2="${Y(maxy)}" stroke="#edf0f2"/><text x="${X(x)}" y="${H-18}" text-anchor="middle" font-size="11" fill="#65757e">${fmt(x,2)}</text><text x="${pad-7}" y="${Y(y)+4}" text-anchor="end" font-size="11" fill="#65757e">${fmt(y,2)}</text>`;
  }
  svg+=`<g clip-path="url(#plot-clip)"><polygon points="${room.map(pt).join(' ')}" fill="#f5f8fa" stroke="#82959f"/>`;
  for(const box of data.scene.obstacles) {
    const outline=$('projection').value==='xy' ? box.footprint_xy.map(p=>[...p,0]) : (()=>{
      const low=Math.min(...box.footprint_xy.map(p=>p[a])),high=Math.max(...box.footprint_xy.map(p=>p[a]));
      return [[low,0],[high,0],[high,box.height_m],[low,box.height_m]].map(([x,z])=>a===0?[x,0,z]:[0,x,z]);
    })();
    svg+=`<polygon points="${outline.map(pt).join(' ')}" fill="#caa36555" stroke="#b5935c"><title>Obstacle height ${box.height_m} m</title></polygon>`;
  }
  if($('zoom').value!=='path') for(const p of data.scene.survey_xyz) svg+=`<circle cx="${X(p[a])}" cy="${Y(p[b])}" r="1.2" fill="#b8c8cf"/>`;
  if($('show-sources').checked) for(const v of allVT) svg+=`<path d="M${X(v.p[a])} ${Y(v.p[b])-4}l4 7h-8z" fill="${v.ap==='A'?'#a0650d':'#6d4ba1'}"><title>AP ${v.ap} VT ${v.k}: (${xyz(v.p)}) m</title></path>`;
  if(!cursor) for(const n of data.initializer.neighbors) svg+=`<line x1="${X(n.xyz[a])}" y1="${Y(n.xyz[b])}" x2="${X(data.initial[a])}" y2="${Y(data.initial[b])}" stroke="#007d8a" stroke-opacity=".4"/><circle cx="${X(n.xyz[a])}" cy="${Y(n.xyz[b])}" r="5" fill="#007d8a"><title>Reference ${n.id}, weight ${fmt(n.weight)}</title></circle>`;
  if(cursor && $('show-links').checked) for(const v of steps[cursor].associations||[]) svg+=`<line x1="${X(v.anchor[a])}" y1="${Y(v.anchor[b])}" x2="${X(steps[cursor].updated[a])}" y2="${Y(steps[cursor].updated[b])}" stroke="${v.ap==='A'?'#a0650d':'#6d4ba1'}" stroke-opacity=".3" stroke-dasharray="3 4"/>`;
  if($('show-queries').checked) data.query_xyz.forEach((p,i)=>{
    svg+=`<g data-query="${i}" role="button" tabindex="0" aria-label="Select query ${data.query_ids[i]}"><circle cx="${X(p[a])}" cy="${Y(p[b])}" r="5" fill="white" stroke="#6d8794"/><circle cx="${X(p[a])}" cy="${Y(p[b])}" r="10" fill="transparent"/><title>Query ${data.query_ids[i]}: (${xyz(p)}) m</title></g>`;
  });
  for(let i=1;i<=cursor;i++) {
    const from=steps[i-1].updated,to=steps[i].updated;
    // A zero-length segment must not leave a spurious arrowhead on the estimate.
    if(from[a]===to[a] && from[b]===to[b]) continue;
    svg+=`<line x1="${X(from[a])}" y1="${Y(from[b])}" x2="${X(to[a])}" y2="${Y(to[b])}" stroke="#a82439" stroke-width="2.2" marker-end="url(#step-arrow)"/>`;
  }
  const p=steps[cursor].updated,t=data.truth,m=data.initial;
  svg+=`<circle cx="${X(m[a])}" cy="${Y(m[b])}" r="6" fill="#007d8a"><title>MPUrge-MAP initializer (${xyz(m)})</title></circle><path d="M${X(t[a])} ${Y(t[b])-9}l9 9-9 9-9-9z" fill="white" stroke="#111d28" stroke-width="2" pointer-events="none"/><circle cx="${X(p[a])}" cy="${Y(p[b])}" r="6" fill="#a82439" stroke="white" stroke-width="1.5" pointer-events="none"/></g><text x="${W/2}" y="${H-2}" text-anchor="middle" font-size="11">${'XYZ'[a]} (m)</text><text x="12" y="${H/2}" font-size="11">${'XYZ'[b]} (m)</text></svg>`;
  $('plot').innerHTML=svg; $('plot').classList.toggle('picking',picking);
  $('map-hint').textContent=(picking ? `Click to choose an alternate ${'XYZ'[a]}–${'XYZ'[b]} starting coordinate. The other coordinate stays at its input value; query ranges stay fixed.` : 'Click a query circle to load its measured fingerprint. All updates and errors use X, Y and Z.')+' Scroll over the map to zoom at the pointer; drag to pan. Fit view restores the selected preset.';
}
function mapPoint(event) {
  return new DOMPoint(event.clientX,event.clientY).matrixTransform($('plot').querySelector('svg').getScreenCTM().inverse());
}
function zoomMap(factor, point) {
  if(!data || !projection) return;
  const p=point || {x:projection.W/2,y:projection.H/2};
  const [x,y]=projection.inverse(p.x,p.y);
  const scale=Math.max(projection.fitScale/100,Math.min(projection.fitScale*1e6,projection.scale*factor));
  // Keep the world coordinate under the pointer fixed while changing scale.
  camera={x:x-(p.x-projection.W/2)/scale,y:y+(p.y-projection.H/2)/scale,scale};
  renderMap();
}
function fitMap() { camera=null; if(data) renderMap(); }
function mapGestures() {
  const plot=$('plot');
  plot.addEventListener('wheel',event=>{
    if(!data) return;
    event.preventDefault();
    const delta=event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?projection.H:1);
    zoomMap(Math.exp(Math.max(-1.4,Math.min(1.4,-delta*.0015))),mapPoint(event));
  },{passive:false});
  plot.onpointerdown=event=>{
    if(!data || event.button!==0 || !event.isPrimary) return;
    suppressMapClick=false;
    drag={id:event.pointerId,start:mapPoint(event),clientX:event.clientX,clientY:event.clientY,
      x:projection.x,y:projection.y,scale:projection.scale,moved:false};
  };
  plot.onpointermove=event=>{
    if(!drag || drag.id!==event.pointerId) return;
    if(!drag.moved && Math.hypot(event.clientX-drag.clientX,event.clientY-drag.clientY)<4) return;
    event.preventDefault();
    drag.moved=true; suppressMapClick=true;
    // Capture on the stable wrapper: rendering replaces the SVG during a pan.
    if(!plot.hasPointerCapture(event.pointerId)) plot.setPointerCapture(event.pointerId);
    plot.classList.add('panning');
    const p=mapPoint(event);
    camera={x:drag.x-(p.x-drag.start.x)/drag.scale,y:drag.y+(p.y-drag.start.y)/drag.scale,scale:drag.scale};
    renderMap();
  };
  const endDrag=()=>{drag=null;plot.classList.remove('panning');};
  plot.onpointerup=endDrag; plot.onpointercancel=endDrag; plot.onlostpointercapture=endDrag;
  plot.onpointerleave=event=>{if(!plot.hasPointerCapture(event.pointerId)) endDrag();};
}
function useStart(point) {
  if(!point.every(Number.isFinite)) { status('Enter three finite starting coordinates.',true); return; }
  initialize(point,true); status('Alternate start selected. Press → to refine the same measured query from here.');
}
function back() { if(!busy && cursor>0) { cursor--;render(); } }

async function start() {
  if(globalThis.VT_STATIC) { status('Interactive numerical steps run in the local Python viewer at http://127.0.0.1:8771/localization-steps.html.',true);return; }
  try {
    overview=await api('/api/lea-stepper', {action:'catalog'});
    receipts=overview.evaluation.filter(r=>['smart_lea','joint'].includes(r.method)&&r.outcome);
    const selected=receipts.find(r=>r.id===url.get('trial')) || receipts.find(r=>r.label==='smart_lea_ununified'&&r.level===.1) || receipts[0];
    if(!selected) throw Error('No saved standard MPUrge + MPUrge-MAP + SMART-LEA results are available.');
    choices('method',[...new Set(receipts.map(r=>r.label))].map(label=>[label,overview.methods.find(m=>m.label===label&&m.group==='pipeline')?.title||label]),selected.label);
    noiseChoices(selected.level); if(['A','B','A+B'].includes(url.get('ap'))) $('ap').value=url.get('ap');
    $('method').onchange=()=>{noiseChoices($('noise').value);load();};
    $('noise').onchange=()=>load();
    $('layout').onchange=()=>{const c=data.cases.find(c=>c.layout===$('layout').value);load(c.index,0);};
    $('realization').onchange=()=>load(Number($('realization').value),0);
    $('query').onchange=()=>load(data.case,Number($('query').value));
    $('ap').onchange=()=>load(data?.case||0,data?.query||0);
    $('next').onclick=forward; $('previous').onclick=back;
    $('reset').onclick=()=>{initialize();status('Reset to the saved MPUrge-MAP initializer.');};
    for(const id of ['projection','zoom']) $(id).onchange=fitMap;
    for(const id of ['show-queries','show-sources','show-links']) $(id).onchange=()=>{if(data)renderMap();};
    $('zoom-in').onclick=()=>zoomMap(1.5); $('zoom-out').onclick=()=>zoomMap(1/1.5); $('fit-view').onclick=fitMap;
    mapGestures();
    $('pick-start').onclick=()=>{picking=!picking;$('pick-start').setAttribute('aria-pressed',String(picking));renderMap();};
    $('set-start').onclick=()=>useStart(['x','y','z'].map(a=>$('start-'+a).value.trim()===''?NaN:Number($('start-'+a).value)));
    $('plot').onclick=e=>{
      if(suppressMapClick) { suppressMapClick=false; return; }
      if(busy || !data) return;
      if(picking) {
        const p=mapPoint(e);
        const values=projection.inverse(p.x,p.y),point=['x','y','z'].map(a=>Number($('start-'+a).value));
        projection.axes.forEach((a,i)=>point[a]=values[i]);useStart(point);return;
      }
      const target=e.target.closest('[data-query]');if(target) load(data.case,Number(target.dataset.query));
    };
    $('plot').onkeydown=e=>{
      if(['+','=','-','0'].includes(e.key)){e.preventDefault();e.key==='0'?fitMap():zoomMap(e.key==='-'?1/1.5:1.5);}
      else if(['Enter',' '].includes(e.key) && e.target.matches('[data-query]') && !busy){e.preventDefault();load(data.case,Number(e.target.dataset.query));}
    };
    $('history').onclick=e=>{const t=e.target.closest('[data-step]');if(t&&!busy){cursor=Number(t.dataset.step);render();}};
    $('history-go').onclick=()=>{const n=Number($('history-step').value);if(Number.isInteger(n)&&n>=0&&n<steps.length){cursor=n;render();}};
    document.addEventListener('keydown',e=>{
      if(e.altKey||e.ctrlKey||e.metaKey||e.target.closest('input,select,textarea,a,[contenteditable="true"]')) return;
      if(e.key==='ArrowRight'){e.preventDefault();forward();}else if(e.key==='ArrowLeft'){e.preventDefault();back();}
    });
    await load(url.get('case')||0,url.get('query')||0);
  } catch(error) {status(error.message,true);}
}
start();
