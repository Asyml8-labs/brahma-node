// SPDX-License-Identifier: AGPL-3.0-only
/* wifi(s, since): the devices found on this Wi-Fi and the open requests, from GET /api/lan, as HTML
   (Settings and the activation screen). `since` is when this search began (ms). wifiClick(e, post, say)
   answers its buttons: true when the click was one of them. Finding links nothing: a request opens on
   both devices with one code, and each owner approves on their own. */
const WIFI_WAIT=20000;
function wifi(s,since){const E=t=>String(t??'').replace(/[&<>"']/g,c=>'&#'+c.charCodeAt(0)+';'),h=s.hellos||{},rs=s.requests||[],
  note=t=>`<p class="st" role="status">${t}</p>`,part=(a,b)=>`<div class="part"><div class="grow">${a}</div>${b?`<div class="acts">${b}</div>`:''}</div>`;
  if(!s.on)return note(`This device can't search your Wi-Fi: ${E(s.why)}.`);
  if(s.joined)return note('Linked. Mybrahma is restarting, which takes about half a minute.');
  const req=r=>{const n=E(r.title),mine=r.state!=='waiting';
    return part(`<h3>${r.link==='give'?`Add ${n} to your Mybrahma account?`:r.link==='take'?`Add this device to the Mybrahma account ${n} is on?`:`Share work with ${n}?`}</h3>
  <p>Code <b style="font-size:1.35em;letter-spacing:.08em;color:var(--fg)">${E(r.code)}</b></p>
  <p>${mine?(r.approved_there?'Linking…':`Approved here. Now approve it on ${n}.`):`Approve only if ${n} shows the same code. ${r.approved_there?`It is already approved there.`:'It needs a yes on both devices.'}`}</p>
  ${r.models_note?`<div class="st"><b>${E(r.models_note)}</b></div>`:''}<div class="st">${E(r.host)}</div>`,
    mine?'':`<button data-ok="1" data-id="${E(r.id)}">Approve</button><button class="ghost" data-ok="0" data-id="${E(r.id)}">Refuse</button>`)};
  const asked=k=>rs.some(r=>k.startsWith(r.key)),found=(s.found||[]).filter(f=>!asked(f.key));
  let out=rs.map(req).join('')+found.map(f=>part(`<h3>${E(f.title)}${f.linked?' <span class="b">linked</span>':''}</h3><div class="st">${E(f.host)}</div>`,
    f.linked?'':`<button data-link="${E(f.key)}">Link</button>`)).join('');
  if(h.failing&&h.hint)out+=note(`<b>${E(h.hint)}.</b>`);
  else if(!out)out=note(Date.now()-since<WIFI_WAIT?'Searching your Wi-Fi…':
    'No other device found. Open Mybrahma on the other device, on this same Wi-Fi, and check that it isn\'t hidden in its Settings. '+
    'If it still doesn\'t show, a firewall, your router or the Local Network switch in macOS\'s Privacy &amp; Security settings may be blocking the search. '+
    'A link from Settings, Add a device, works without it.');
  return out+(s.recent||[]).slice(-3).reverse().map(r=>note(`${E(r.title)}: ${E(r.why)}.`)).join('')}
async function wifiClick(e,post,say){const b=e.target.closest('button[data-id],button[data-link]');if(!b)return false;b.disabled=true;
  try{await (b.dataset.link?post('api/lan/link',{key:b.dataset.link}):post('api/lan/decide',{id:b.dataset.id,ok:b.dataset.ok==='1'}));say('')}
  catch(x){say(String(x.message||x))}return true}
