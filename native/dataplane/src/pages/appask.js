// SPDX-License-Identifier: AGPL-3.0-only
/* ask(text, {ok, no, input}): a question in the page. The Mac app's window shows no confirm(), prompt()
   or alert() (they answer "no" at once), so the pages ask here. Answers true or false, or with `input`
   the text typed (null when cancelled). `no: ''` leaves only the one button. */
function ask(text,{ok='OK',no='Cancel',input=false}={}){return new Promise(done=>{const d=document.createElement('dialog'),el=(t,x)=>{const e=document.createElement(t);if(x)e.textContent=x;return e};
d.className='ask';d.setAttribute('aria-label',text);d.style.cssText='border:1px solid var(--line);border-radius:14px;padding:18px;background:var(--panel,var(--bg));color:var(--fg);width:min(400px,calc(100vw - 32px));font:14px/1.5 system-ui,sans-serif';
const f=el('form'),p=el('p',text),row=el('div'),box=el('input'),yes=el('button',ok),not=el('button',no);p.style.margin='0 0 14px';
box.style.cssText='width:100%;box-sizing:border-box;margin:0 0 14px;padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg);font:inherit';box.setAttribute('aria-label',text);
row.style.cssText='display:flex;justify-content:flex-end;gap:8px';not.type='button';
for(const b of [not,yes])b.style.cssText='padding:7px 14px;border-radius:9px;border:1px solid var(--line);cursor:pointer;font:inherit;'+(b===yes?'background:var(--fg);color:var(--bg)':'background:none;color:var(--fg)');
if(no)row.append(not);row.append(yes);f.append(p);if(input)f.append(box);f.append(row);d.append(f);document.body.append(d);
let v=input?null:false;f.onsubmit=e=>{e.preventDefault();v=input?box.value:true;d.close()};not.onclick=()=>d.close();
d.onclose=()=>{d.remove();done(v)};d.showModal();(input?box:yes).focus()})}
