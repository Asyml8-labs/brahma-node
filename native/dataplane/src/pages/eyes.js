// SPDX-License-Identifier: AGPL-3.0-only
/* Brahma eyes: camera chip for <div id="eyes-slot"></div> (docs/vision.md).
   The camera is off until you turn it on (the choice is remembered), and runs only while this
   page is open. While it is on, every message goes with a report of what the camera sees, so
   Brahma can answer from it. With "Let Brahma watch" on, gestures and people coming or going are
   sent as messages of their own. When another node of the mesh uses this camera, the chip says which node and when.
   A slot with data-compact (the chat's top-bar pill) gets one camera icon button: on/off, a dot
   while the camera is on, a slash while it is off, the notices below it, and no Look button,
   thumbnail or options menu (the chat's Settings has those options). While its camera is on, a
   tiny live view stands left of the button: the picture, mirrored as in a mirror, with the faces,
   eyes, hands, gestures, bodies and objects the models track drawn on it. A click makes it larger. */
(()=>{if(window.brahmaEyes)return;
const BEAT_MS=5000,PREVIEW_MS=1000,LS='brahma.eyes.';
const store={get:k=>{try{return localStorage.getItem(LS+k)}catch(e){return null}},set:(k,v)=>{try{localStorage.setItem(LS+k,v)}catch(e){}}};
const LOOK_RE=/\b(what (do|can) you see(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$))|what('?s| is) (in front of|behind|next to) (me|you|the camera)|(can|can'?t|cannot|could|do|don'?t|did) (you|u) (even |still |actually |really |not )?see (me|us)\b(?! (as|being|becoming|getting|having))|you (can|can'?t|cannot|can not|should|could|do|don'?t) (be able to |still |actually |really |not )?see (me|us)\b(?! (as|being|becoming|getting|having))|(are|aren'?t) you (still |not )?(able to see|seeing|looking at|watching) (me|us)\b|(can|can'?t|do|don'?t|are you able to) (you )?(even |still |actually |really )?see (this|that|it|anything|anyone|someone|my (hands?|fingers?|face|eyes|hair|desk|room|screen|shirt|hat|glasses|cat|dog|phone|mug|cup|bottle|book|whiteboard|drawing|sketch|notebook|paper|sign|label|keyboard|setup|plant|outfit))(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$))|can you see(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$))|(take a )?look at (me|this|that|my (hands?|fingers?|face|eyes|hair|desk|room|screen|shirt|hat|glasses|cat|dog|phone|mug|cup|bottle|book|whiteboard|drawing|sketch|notebook|paper|sign|label|keyboard|setup|plant|outfit))(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$))|(how|what) do i look( like)?(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$))|am i (visible|in (the )?(frame|view|shot|picture))|what am i (holding( up)?|showing you|wearing|doing|pointing at)(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$))|how many fingers( up)?(?=\s*([?.!,]|$)|\s+(am i|are we|do you see|can you see|do i have up|is (this|that)))|what does (this|that|it) say(?=\s*([?.!,]|$))|(read|what does) (this|that) (sign|label|note|page|paper|card|screen)|use (the|your) (camera|eyes)|(through|on) (the|my|your) (camera|webcam)|(is|are) (the|my|your) (camera|webcam|video|eyes) (even )?(on|off|working|live|open|enabled)(?=\s*([?.!,]|$))|(the|my|your) (camera|webcam|video)( is|'s) (on|enabled|live)(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$))|(turned|switched|have) (on )?(the|my) (camera|webcam|video)( on)?(\s+(now|right now|here|there|yet|ok|okay|clearly|well|at all|today|again|too|then|in front of you|(through|on|in|with) (the|my|your) (camera|webcam|video)( on)?))*(?=\s*([?.!,]|$)))/i;
/* Styled with the page's own tokens (--panel, --fg, --mut, --line, --soft and the status
   colours), so the chip matches the chat's other top-bar pills and its text keeps at least 4.5:1
   in light and dark. The fallbacks are for pages without those tokens (light values). */
const css=`.be{--be-ok:var(--ok,#2c7a5a);--be-warn:var(--warn,#b4532a);--be-bad:var(--bad,#b3261e);display:inline-flex;align-items:center;gap:6px;font:13px/1.2 ui-sans-serif,-apple-system,system-ui,sans-serif;color:var(--fg,#28261f);background:var(--panel,#fff);border:1px solid var(--line,#e7e4da);border-radius:999px;min-height:34px;padding:2px 4px 2px 10px;position:relative}
.be.float{position:fixed;right:14px;bottom:14px;z-index:50}
.be-pv{width:40px;height:26px;border-radius:999px;object-fit:cover;background:var(--soft,#f0eee6);display:none;margin-left:-6px}.be.live .be-pv{display:block}
.be-dot{width:9px;height:9px;border-radius:50%;background:var(--mut,#6f6c62);flex:none}.be.live .be-dot{background:var(--ok,#2c7a5a);box-shadow:0 0 0 3px color-mix(in srgb,var(--ok,#2c7a5a) 25%,transparent)}.be.err .be-dot{background:var(--be-bad)}.be.start .be-dot{background:var(--warn,#b4532a)}
.be-lbl{white-space:nowrap;color:var(--mut,#6f6c62)}.be.live .be-lbl{color:var(--fg,#28261f)}.be.err .be-lbl{color:var(--be-bad)}
.be.remote{border-color:var(--warn,#b4532a)}.be-rm{display:none;color:var(--be-warn)}.be.remote .be-rm{display:inline}
.be-cam{width:15px;height:15px;flex:none;color:var(--mut,#6f6c62)}.be.live .be-cam{color:var(--be-ok)}
.be button{font:inherit;border:none;background:none;color:var(--fg,#28261f);border-radius:999px;padding:5px 10px;min-height:28px;cursor:pointer;white-space:nowrap}
.be button:hover:not(:disabled){background:var(--soft,#f0eee6)}.be button:focus-visible,.be summary:focus-visible{outline:3px solid var(--focus,#2c6482);outline-offset:3px}
.be button:disabled{color:var(--mut,#6f6c62);cursor:default}
.be button.on{background:color-mix(in srgb,var(--ok,#2c7a5a) 18%,transparent);color:var(--be-ok);font-weight:600}
.be-sep{width:1px;height:18px;background:var(--line,#e7e4da);flex:none}
.be-ev{position:absolute;top:calc(100% + 6px);right:0;max-width:320px;background:var(--panel,#fff);color:var(--fg,#28261f);border:1px solid var(--line,#e7e4da);border-radius:10px;padding:7px 10px;display:none;z-index:60}
.be-ev.show{display:block}.be details{position:relative}.be summary{list-style:none;cursor:pointer;padding:5px 9px;border-radius:999px;color:var(--mut,#6f6c62)}.be summary:hover{background:var(--soft,#f0eee6);color:var(--fg,#28261f)}.be summary::-webkit-details-marker{display:none}
.be-menu{position:absolute;right:0;top:calc(100% + 6px);background:var(--panel,#fff);color:var(--fg,#28261f);border:1px solid var(--line,#e7e4da);border-radius:10px;padding:8px 10px;white-space:nowrap;z-index:60}
.be-menu label{display:block;margin:4px 0}.be-sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0)}
.be.be-c{padding:0;border:none;background:none;min-height:0;gap:0}.be-c .be-pv,.be-c .be-look,.be-c details{display:none!important}
.be-c .be-lbl,.be-c .be-rm{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}
.be-c .be-pause{position:relative;width:32px;padding:0;justify-content:center;display:inline-flex;align-items:center;color:var(--mut,#6f6c62)}
.be-c.live .be-pause,.be-c.start .be-pause{color:var(--fg,#28261f)}.be-c.err .be-pause{color:var(--be-bad)}.be-c.remote .be-pause{box-shadow:inset 0 0 0 1.5px var(--warn,#b4532a)}
.be-c .be-cam{color:inherit;width:16px;height:16px}.be-c .be-slash{display:none}.be-c.off .be-slash{display:inline}
.be-c .be-dot{position:absolute;top:5px;right:5px;width:7px;height:7px;display:none}.be-c.live .be-dot,.be-c.start .be-dot,.be-c.err .be-dot{display:block}
.be-c .be-tv{display:none;padding:0;min-height:0;width:58px;height:32px;margin-right:4px;border-radius:7px;overflow:hidden;background:var(--soft,#f0eee6);box-shadow:inset 0 0 0 1px var(--line,#e7e4da)}
.be-c.track .be-tv{display:block}.be-tv canvas{display:block;width:100%;height:100%}
.be-big{display:none;position:absolute;right:0;bottom:calc(100% + 8px);width:min(384px,100%);box-sizing:border-box;background:var(--panel,#fff);color:var(--fg,#28261f);border:1px solid var(--line,#e7e4da);border-radius:12px;padding:8px;z-index:60;box-shadow:0 8px 28px rgba(0,0,0,.18);white-space:normal}
/* measured from the message box, so it never covers what is typed */.be-c.track.wide{position:static}.be-c.track.wide .be-big{display:block}.be-big canvas{display:block;width:100%;border-radius:7px;background:#000}.be-big p{margin:7px 2px 1px;min-height:1.2em}
@media (max-width:600px){.be-rm{display:none!important}.be-c .be-tv{width:44px}}`;
const st=document.createElement('style');st.textContent=css;document.head.appendChild(st);
let slot=document.getElementById('eyes-slot'),floating=false;
if(!slot){slot=document.createElement('div');floating=true;document.body.appendChild(slot)}
const compact=!floating&&slot.hasAttribute('data-compact');
const CAM='<svg class="be-cam" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/><path class="be-slash" d="M2 2l20 20"/></svg>';
slot.innerHTML=compact?`<span class="be be-c off"><img class="be-pv" alt="" hidden><button type="button" class="be-tv" aria-expanded="false" title="What Brahma sees. Click to enlarge" aria-label="What Brahma sees. Show it larger"><canvas width="174" height="96" aria-hidden="true"></canvas></button><span class="be-big"><canvas width="736" height="414" aria-hidden="true"></canvas><p></p></span><button type="button" class="be-pause" aria-pressed="false">${CAM}<span class="be-dot" aria-hidden="true"></span></button>
<span class="be-lbl" role="status" aria-live="polite">Camera…</span><span class="be-rm"></span><button type="button" class="be-look" hidden>Look</button>
<details hidden><summary>⋯</summary><input type="checkbox" class="be-watch"><input type="checkbox" class="be-frame"></details>
<div class="be-ev" role="log"></div></span>`:`<div class="be${floating?' float':''}" role="status" aria-live="polite">
<img class="be-pv" alt="Live camera preview">
<svg class="be-cam" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
<span class="be-dot" aria-hidden="true"></span><span class="be-lbl">Camera…</span><span class="be-rm"></span>
<span class="be-sep" aria-hidden="true"></span><button type="button" class="be-look" title="Look now and send what the camera sees with your message">Look</button>
<button type="button" class="be-pause">Turn on</button>
<details><summary aria-label="Camera options">⋯</summary><div class="be-menu">
<label><input type="checkbox" class="be-watch"> Let Brahma watch (send gestures and people coming or going as messages)</label>
<label><input type="checkbox" class="be-frame"> Also caption the frame (SmolVLM, slower)</label></div></details>
<div class="be-ev" role="log"></div></div>`;
const el=slot.querySelector('.be'),pv=el.querySelector('.be-pv'),lbl=el.querySelector('.be-lbl'),bPause=el.querySelector('.be-pause'),
bLook=el.querySelector('.be-look'),rm=el.querySelector('.be-rm'),cWatch=el.querySelector('.be-watch'),cFrame=el.querySelector('.be-frame'),evBox=el.querySelector('.be-ev');
const E={active:false,busy:false,paused:store.get('paused')!=='0',remoteSeen:0,remoteUntil:0,mode:'starting',letWatch:store.get('watch')==='1',includeFrame:store.get('frame')==='1',
  wantGestures:false,armed:false,lastEvent:null,onEvent:null,onWatchEvent:null,onLookButton:null,onChange:null,error:null};
cWatch.checked=E.letWatch;cFrame.checked=E.includeFrame;
let video=null,stream=null,pvTimer=null,es=null,evTimer=null;
function render(){el.classList.toggle('live',E.active);el.classList.toggle('off',E.paused);el.classList.toggle('err',!E.paused&&(E.mode==='error'||E.mode==='nohost'));el.classList.toggle('start',E.mode==='starting'&&!E.paused);
  const rem=Date.now()<E.remoteUntil;el.classList.toggle('remote',rem);if(!rem)rm.textContent='';
  lbl.textContent=E.paused?'Camera off':E.active?(E.mode==='browser'?'Camera on (browser)':'Camera on'):E.mode==='nohost'?'Eyes unavailable':E.mode==='error'?'Camera error':'Starting camera…';
  el.title=E.error||(E.paused?'The camera is off. Turn it on to let Brahma see.':E.active?'The camera is on while this page is open. Turn off stops it.':'');
  bPause.setAttribute('aria-pressed',E.paused?'false':'true');
  if(compact){const t=lbl.textContent+(rm.textContent?rm.textContent:'')+(E.paused?'. Turn the camera on':'. Turn the camera off');bPause.setAttribute('aria-label',t);bPause.title=E.error||t;el.title=''}
  else bPause.textContent=E.paused?'Turn on':'Turn off';
  bLook.disabled=!E.active&&!E.paused;bLook.classList.toggle('on',E.armed)}
/* every request has a deadline (a look can take a minute), so none can hold a connection to the node */
async function post(path,body,ms){const ac=new AbortController(),t=setTimeout(()=>ac.abort(),ms||75000);let r;
  try{r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{}),signal:ac.signal})}finally{clearTimeout(t)}
  let j={};try{j=await r.json()}catch(e){}if(!r.ok&&!j.error)j={error:'http_'+r.status,message:'HTTP '+r.status};return j}
/* the heartbeat: one at a time (the next is scheduled when the last is done, never on a fixed interval),
   every BEAT_MS, backing off to a minute while the senses host is unavailable (503, retry_after_s) */
let beating=false,beatAgain=false,beatTimer=0,beatFails=0;
async function beat(){if(beating){beatAgain=true;return}beating=true;clearTimeout(beatTimer);let wait=BEAT_MS;   /* asked again meanwhile (on/off, page shown): right after */
  try{wait=await beatOnce()}finally{beating=false;beatTimer=setTimeout(beat,beatAgain?0:wait);beatAgain=false}}
async function beatOnce(){let j;try{j=await post('api/senses/heartbeat',{want:!E.paused},8000)}catch(e){j={eyes:{error:'offline',message:e.name==='AbortError'?'the node did not answer in time':String(e)}}}
  const s=j.eyes||{};noteRemote(s.remote_last);
  const down=j.error==='unavailable'||s.error==='host_down'||s.error==='offline';beatFails=down?beatFails+1:0;
  const wait=down?Math.max((j.retry_after_s||0)*1000,Math.min(60000,BEAT_MS*2**beatFails)):BEAT_MS;
  if(s.error){E.mode=s.error==='host_down'?'nohost':'error';E.error=s.message;E.active=false;stopBrowser()}
  else if(E.paused){stopBrowser();E.active=false;E.mode='native'}
  else if(s.camera_live){stopBrowser();E.mode='native';E.active=true;E.error=null}
  else if(s.camera_error){E.error='Native camera: '+s.camera_error;await startBrowser()}
  else if(E.mode==='browser'&&stream){E.active=true}
  else{E.mode='starting';E.active=false}
  syncWatch();render();previewLoop();trackLoop();return wait}
async function startBrowser(){if(stream){E.mode='browser';E.active=true;return}
  try{stream=await navigator.mediaDevices.getUserMedia({video:{width:{ideal:1280},height:{ideal:720}},audio:false});
    video=document.createElement('video');video.muted=true;video.playsInline=true;video.srcObject=stream;await video.play();
    E.mode='browser';E.active=true;E.error=null}
  catch(e){E.mode='error';E.active=false;E.error=(E.error?E.error+'. ':'')+'Browser camera: '+e.message}}
function stopBrowser(){if(stream){stream.getTracks().forEach(t=>t.stop());stream=null;video=null}if(E.mode==='browser')E.mode='starting';E.active=false}
function previewLoop(){clearTimeout(pvTimer);if(compact||!E.active||document.visibilityState==='hidden')return;
  if(E.mode==='browser'&&video){const c=document.createElement('canvas');c.width=88;c.height=66;c.getContext('2d').drawImage(video,0,0,88,66);pv.src=c.toDataURL('image/jpeg',.6)}
  else pv.src='api/senses/eyes/preview?t='+Date.now();
  pvTimer=setTimeout(previewLoop,PREVIEW_MS)}
/* the live view: one request at a time. The models get a third of the time, and a sixth while a
   reply is being written, so watching never holds up the chat */
const tv=el.querySelector('.be-tv'),big=el.querySelector('.be-big');let tvOn=false,last=null;
const HAND=[[0,1,2,3,4],[0,5,6,7,8],[5,9,10,11,12],[9,13,14,15,16],[13,17,18,19,20],[0,17]],BODY=[[11,12,24,23,11],[11,13,15],[12,14,16],[23,25,27],[24,26,28]];
const seen=()=>compact&&E.active&&!E.paused&&document.visibilityState!=='hidden';
function trackLoop(){if(tvOn||!seen())return;tvOn=true;trackOnce()}
async function trackOnce(){let r=null,pic=null,wait=2000;
  if(seen())try{const own=E.mode==='browser'&&video,body={};if(own)body.image_jpeg_b64=frameB64(480);
    r=await post('api/senses/eyes/track',body);const b=body.image_jpeg_b64||r.image_jpeg_b64;
    if(b){pic=new Image();pic.src='data:image/jpeg;base64,'+b;await pic.decode();wait=Math.min(3000,Math.max(60,(r.ms||400)*(E.busy?5:2)))}}catch(e){pic=null}
  if(!seen()){tvOn=false;last=null;el.classList.remove('track');return}
  if(pic){last={pic,r};el.classList.add('track');paint(tv.firstElementChild,pic,r,false);paintBig()}
  else el.classList.remove('track');
  setTimeout(trackOnce,wait)}
function paintBig(){if(last&&el.classList.contains('wide')){paint(big.firstElementChild,last.pic,last.r,true);big.lastElementChild.textContent=caption(last.r)}}
const plain=s=>String(s).replace(/_/g,' ');
function caption(r){if(r.error)return r.message||r.error;
  if(Object.keys(r.model_errors||{}).length>2)return 'The camera works, but its models are not ready. Add them in Settings, under Camera.';
  const n=(k,one,many)=>r[k].length?(r[k].length>1?r[k].length+' '+many:'1 '+one):'',things={};for(const o of r.objects)things[o.label]=(things[o.label]||0)+1;
  const hands=r.hands.map(h=>h.hand+' hand'+(h.gesture?': '+plain(h.gesture):''));if(r.motion)hands.unshift(r.motion.hand+' hand: '+plain(r.motion.gesture));
  const t=[n('faces','face','faces')||n('people','person','people'),...hands,...Object.entries(things).map(([k,c])=>c>1?c+' × '+k:k)].filter(Boolean).join(', ');
  return t?t[0].toUpperCase()+t.slice(1):'Nothing it knows is in view.'}
/* mirrored like a mirror; the words are drawn the right way round. Each mark has a dark edge, so it shows on any picture */
function paint(c,pic,r,words){const W=c.width,H=c.height,g=c.getContext('2d'),k=Math.max(W/pic.width,H/pic.height),w=pic.width*k,h=pic.height*k,x0=(W-w)/2,y0=(H-h)/2,u=words?2:2.4;
  const X=x=>W-(x0+x*w),Y=y=>y0+y*h;g.setTransform(-1,0,0,1,W,0);g.drawImage(pic,x0,y0,w,h);g.setTransform(1,0,0,1,0,0);if(!r||r.error)return;g.lineJoin=g.lineCap='round';
  const ink=(col,f)=>{g.beginPath();f();g.strokeStyle='rgba(0,0,0,.55)';g.lineWidth=u*2;g.stroke();g.strokeStyle=col;g.lineWidth=u;g.stroke()};
  const box=(b,col)=>ink(col,()=>g.rect(X(b[2]),Y(b[1]),X(b[0])-X(b[2]),Y(b[3])-Y(b[1])));
  const line=(p,ids)=>{let on=false;for(const i of ids){const q=p[i];if(!q){on=false;continue}if(on)g.lineTo(X(q[0]),Y(q[1]));else g.moveTo(X(q[0]),Y(q[1]));on=true}};
  const say=(t,b,col)=>{if(!words)return;g.font='600 19px ui-sans-serif,-apple-system,system-ui,sans-serif';const m=g.measureText(t).width+12,x=Math.max(0,Math.min(W-m,X(b[2]))),y=Math.max(0,Math.min(H-26,Y(b[1])-28));g.fillStyle='rgba(0,0,0,.72)';g.fillRect(x,y,m,26);g.fillStyle=col;g.fillText(t,x+6,y+19)};
  const OBJ='#c9b8ff',MAN='#ffc861',FACE='#6fd6ff',HND='#7df0a0';
  for(const o of r.objects)box(o.box,OBJ);
  for(const p of r.people)ink(MAN,()=>{for(const b of BODY)line(p.landmarks||{},b)});
  for(const f of r.faces){box(f.box,FACE);for(const e of f.eyes||[])ink(FACE,()=>g.arc(X(e[0]),Y(e[1]),words?6:3.4,0,7))}
  for(const d of r.hands)ink(HND,()=>{for(const b of HAND)line(d.landmarks||[],b)});
  for(const o of r.objects)say(o.label,o.box,OBJ);for(const f of r.faces)say('face',f.box,FACE);
  for(const d of r.hands)say(r.motion&&r.motion.hand===d.hand?plain(r.motion.gesture):d.gesture?plain(d.gesture):d.hand+' hand',d.box,HND)}
if(tv)tv.onclick=()=>{const on=el.classList.toggle('wide');tv.setAttribute('aria-expanded',on);tv.setAttribute('aria-label',on?'What Brahma sees. Show it smaller':'What Brahma sees. Show it larger');paintBig()};
pv.onerror=()=>{pv.removeAttribute('src')};
function frameB64(side){const w=video.videoWidth||1280,h=video.videoHeight||720,s=Math.min(1,(side||1280)/Math.max(w,h)),c=document.createElement('canvas');
  c.width=Math.round(w*s);c.height=Math.round(h*s);c.getContext('2d').drawImage(video,0,0,c.width,c.height);return c.toDataURL('image/jpeg',.85).split(',')[1]}
async function look(opts){if(!E.active)throw new Error(E.paused?'The camera is paused.':'The camera is off.');
  const body=Object.assign({},opts||{});if(E.mode==='browser'&&video)body.image_jpeg_b64=frameB64();
  const r=await post('api/senses/eyes/look',body);if(r.error)throw new Error(r.message||r.error);
  return {report:r.report,text:r.text,summary:r.summary,image_b64:r.image_b64,look_id:r.look_id,ms:r.ms}}
/* what goes with a message: a look while the camera is on, or why there is none, so the model can say so.
   `why` tells the model if the message asks about the camera, only goes along with it, or is an event the
   watcher sent. o.had: Brahma could see earlier in this chat. A camera that is still starting gets a few
   seconds when it is asked about */
const SEES=/\b(see|seeing|camera|webcam|video|looking at (me|us)|visible|in (the )?(frame|view|shot|picture))\b/i,sleep=ms=>new Promise(r=>setTimeout(r,ms));
async function started(){for(const end=Date.now()+8000;!E.active&&!E.paused&&E.mode==='starting'&&Date.now()<end;){await Promise.race([beat(),sleep(1000)]);if(!E.active)await sleep(300)}}
async function forPrompt(text,o){o=o||{};const asked=E.armed||(!o.event&&LOOK_RE.test(text||'')),none=state=>asked||SEES.test(text||'')?{state}:null;E.armed=false;render();
  if(!asked&&!E.active)return o.had?{state:E.paused?'gone':'missed'}:null;
  if(asked)await started();
  if(E.paused){toast('The camera is off. Turn it on to let Brahma see.');return none('off')}
  if(!E.active){toast(E.mode==='starting'?'The camera is still starting.':E.error||'The camera could not be opened.');return none(E.mode==='starting'?'starting':'error')}
  try{const r=await look();E.lastLook=r;return {look_id:r.look_id,include_frame:E.includeFrame&&(asked||E.letWatch),why:o.event?'event':asked?'asked':'along'}}
  catch(e){if(asked)toast('Look failed: '+e.message);return none('error')||{state:'missed'}}}
function noteRemote(u){if(!u||!(u.at>E.remoteSeen))return;const first=!E.remoteSeen;E.remoteSeen=u.at;
  if(first&&Date.now()/1000-u.at>120)return;
  const when=new Date(u.at*1000).toLocaleTimeString([],{hour:'2-digit',minute:'2-digit'});
  const what=u.op==='read_text'?'read text through':u.op==='find'?'searched through':u.op==='events'?'watched through':'looked through';
  rm.textContent=' · node '+u.caller+' '+what+' it at '+when;E.remoteUntil=Date.now()+120000;
  toast('Node '+u.caller+' of your mesh '+what+' this camera at '+when+'.')}
function toast(t){evBox.textContent=t;evBox.classList.add('show');clearTimeout(evTimer);evTimer=setTimeout(()=>evBox.classList.remove('show'),5000)}
function syncWatch(){const want=E.active&&E.mode!=='browser'&&(E.letWatch||E.wantGestures);
  if(want&&!es){post('api/senses/eyes/watch_start',{}).then(r=>{if(r.error){toast(r.message);return}
    es=new EventSource('api/senses/eyes/events');es.onmessage=m=>{let ev;try{ev=JSON.parse(m.data)}catch(e){return}
      if(ev.type!=='event')return;E.lastEvent=ev;toast(ev.text);window.dispatchEvent(new CustomEvent('brahma-eyes',{detail:ev}));
      if(typeof E.onEvent==='function')E.onEvent(ev);if(E.letWatch&&typeof E.onWatchEvent==='function'&&ev.kind!=='start')E.onWatchEvent(ev)}})}
  else if(!want&&es){es.close();es=null;post('api/senses/eyes/watch_stop',{})}}
async function turnOff(){E.paused=true;store.set('paused','1');E.active=false;stopBrowser();await post('api/senses/eyes/pause',{});render();changed();beat()}
bPause.onclick=()=>E.paused?turnOn():turnOff();
async function turnOn(){E.paused=false;store.set('paused','0');await post('api/senses/eyes/resume',{});render();changed();await beat()}
function changed(){if(typeof E.onChange==='function')try{E.onChange()}catch(e){}}
bLook.onclick=async()=>{if(E.paused){await turnOn();if(!E.active){toast('The camera is starting; press Look again in a moment.');return}}if(!E.active)return;if(typeof E.onLookButton==='function'){E.armed=true;E.onLookButton()}else{E.armed=!E.armed;render();if(E.armed)toast('The camera will look when you send your next message.')}};
function setWatch(on){E.letWatch=!!on;cWatch.checked=E.letWatch;store.set('watch',E.letWatch?'1':'0');syncWatch();changed()}
function setIncludeFrame(on){E.includeFrame=!!on;cFrame.checked=E.includeFrame;store.set('frame',E.includeFrame?'1':'0');changed()}
cWatch.onchange=()=>setWatch(cWatch.checked);cFrame.onchange=()=>setIncludeFrame(cFrame.checked);
document.addEventListener('visibilitychange',()=>{if(document.visibilityState==='visible')beat();else clearTimeout(pvTimer)});
window.addEventListener('pagehide',()=>{try{fetch('api/senses/heartbeat',{method:'POST',headers:{'Content-Type':'application/json'},body:'{"want":false}',keepalive:true})}catch(e){}stopBrowser()});
window.brahmaEyes=Object.defineProperties({look,forPrompt,wantsLook:t=>LOOK_RE.test(t||''),
  find:q=>post('api/senses/eyes/find',{query:q}),readText:()=>post('api/senses/eyes/read_text',{}),
  watchGestures:on=>{E.wantGestures=!!on;syncWatch()},
  setOn:on=>on?turnOn():turnOff(),setWatch,setIncludeFrame},{
  active:{get:()=>E.active},paused:{get:()=>E.paused},mode:{get:()=>E.mode},letWatch:{get:()=>E.letWatch},
  includeFrame:{get:()=>E.includeFrame},busy:{get:()=>E.busy,set:b=>{E.busy=!!b}},lastEvent:{get:()=>E.lastEvent},
  onEvent:{get:()=>E.onEvent,set:f=>{E.onEvent=f}},onWatchEvent:{get:()=>E.onWatchEvent,set:f=>{E.onWatchEvent=f}},
  onLookButton:{get:()=>E.onLookButton,set:f=>{E.onLookButton=f}},onChange:{get:()=>E.onChange,set:f=>{E.onChange=f}}});
render();beat()})();
