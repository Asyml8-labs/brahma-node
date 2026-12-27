// SPDX-License-Identifier: AGPL-3.0-only
//! The page shell for sign-in, account and team pages, and for any page a sign-in method shows
//! (a wallet's QR code, a SAML hand-off).
//!
//! Pages carry a Content-Security-Policy with a per-page nonce: only the page's own script runs,
//! nothing loads from elsewhere, and no other site may frame it. Colours meet 4.5:1 in both
//! themes; nothing moves when the system asks for reduced motion.

use super::methods::Response;

pub const CSS: &str = r#"
:root{--bg:#f7f7f5;--fg:#1d1d1b;--mut:#5f5f5a;--card:#fff;--line:#d9d8d2;--acc:#2a62c4;--acc-fg:#fff;
--err-bg:#fbeaea;--err-fg:#8a1c1c;--ok-fg:#1f6b47;--focus:#2a62c4}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe6;--mut:#a3a29c;--card:#1f1f1d;--line:#3a3a36;
--acc:#6d9cf0;--acc-fg:#0d1626;--err-bg:#3a1717;--err-fg:#f3b7b7;--ok-fg:#8fd6b0;--focus:#8db4f5}}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--fg)}
body{font:15px/1.5 -apple-system,system-ui,"Segoe UI",sans-serif;min-height:100vh;display:flex;justify-content:center}
main{width:100%;max-width:560px;padding:40px 16px}
main.wide{max-width:920px}
h1{font-size:22px;margin:0 0 6px}h2{font-size:16px;margin:28px 0 10px}
p{margin:0 0 12px}.mut{color:var(--mut)}.small{font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin:16px 0}
.btn{display:flex;align-items:center;justify-content:center;gap:10px;width:100%;min-height:44px;padding:10px 14px;
margin:8px 0;border-radius:10px;border:1px solid var(--line);background:var(--card);color:var(--fg);
font:inherit;font-weight:600;text-decoration:none;cursor:pointer}
.btn.primary{background:var(--acc);border-color:var(--acc);color:var(--acc-fg)}
.btn.inline{display:inline-flex;width:auto;min-height:36px;padding:6px 12px;margin:0}
.btn:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
.btn[disabled]{opacity:.6;cursor:default}
a{color:var(--acc)}
.err{background:var(--err-bg);color:var(--err-fg);border-radius:10px;padding:10px 12px;margin:12px 0}
.ok{color:var(--ok-fg)}
.or{display:flex;align-items:center;gap:10px;color:var(--mut);font-size:13px;margin:14px 0}
.or:before,.or:after{content:"";flex:1;border-top:1px solid var(--line)}
table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:8px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--mut);font-weight:600;font-size:13px}
input,select{font:inherit;color:var(--fg);background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px 10px;min-height:40px}
code,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;word-break:break-all}
.tag{display:inline-block;border:1px solid var(--line);border-radius:999px;padding:0 8px;font-size:12px;color:var(--mut)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
.full{display:block;width:100%;margin:4px 0 8px}label.block{display:block}h2.first{margin-top:0}.mt{margin-top:12px}
.qr{display:flex;justify-content:center;margin:12px 0}.qr svg{width:240px;height:240px;background:#fff;padding:8px;border-radius:8px}
@media (prefers-reduced-motion:no-preference){.btn{transition:background-color .15s,border-color .15s}}
"#;

/// The passkey button's script (sign in, register, add).
pub const PASSKEY_JS: &str = r#"
const $=s=>document.querySelector(s);
const b64={dec:s=>Uint8Array.from(atob(s.replace(/-/g,'+').replace(/_/g,'/')+'==='.slice((s.length+3)%4)),c=>c.charCodeAt(0)),
enc:b=>btoa(String.fromCharCode(...new Uint8Array(b))).replace(/\+/g,'-').replace(/\//g,'_').replace(/=+$/,'')};
function say(t,ok){const m=$('#msg');if(!m)return;m.className=t?(ok?'ok':'err'):'';m.textContent=t||''}
async function post(u,b){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b),credentials:'same-origin'});
const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||('HTTP '+r.status));return j}
function getOpts(p){if(window.PublicKeyCredential&&PublicKeyCredential.parseRequestOptionsFromJSON)return PublicKeyCredential.parseRequestOptionsFromJSON(p);
p.challenge=b64.dec(p.challenge);(p.allowCredentials||[]).forEach(c=>c.id=b64.dec(c.id));return p}
function createOpts(p){if(window.PublicKeyCredential&&PublicKeyCredential.parseCreationOptionsFromJSON)return PublicKeyCredential.parseCreationOptionsFromJSON(p);
p.challenge=b64.dec(p.challenge);p.user.id=b64.dec(p.user.id);(p.excludeCredentials||[]).forEach(c=>c.id=b64.dec(c.id));return p}
function credJSON(c){try{if(c.toJSON)return c.toJSON()}catch(e){}const r=c.response,o={id:c.id,rawId:b64.enc(c.rawId),type:c.type,
clientExtensionResults:c.getClientExtensionResults(),authenticatorAttachment:c.authenticatorAttachment,response:{clientDataJSON:b64.enc(r.clientDataJSON)}};
if(r.attestationObject){o.response.attestationObject=b64.enc(r.attestationObject);o.response.transports=r.getTransports?r.getTransports():[]}
else{o.response.authenticatorData=b64.enc(r.authenticatorData);o.response.signature=b64.enc(r.signature);o.response.userHandle=r.userHandle?b64.enc(r.userHandle):null}return o}
function wire(next){const b=$('#pk');if(!b)return;
if(!window.PublicKeyCredential){b.disabled=true;b.textContent='This browser has no passkey support';return}
b.onclick=async()=>{b.disabled=true;say('');try{const mode=b.dataset.mode;
if(mode==='signin'){const o=await post('/auth/passkey/options',{purpose:'signin',next});
const c=await navigator.credentials.get({publicKey:getOpts(o.publicKey)});const r=await post('/auth/passkey/signin',{flow:o.flow,credential:credJSON(c)});location.href=r.next}
else{const nm=($('#pkname')||{}).value||'';const o=await post('/auth/passkey/options',{purpose:'register',next,label:nm});
const c=await navigator.credentials.create({publicKey:createOpts(o.publicKey)});
const r=await post('/auth/passkey/register',{flow:o.flow,credential:credJSON(c),display_name:nm,name:navigator.platform||'Passkey'});
if(r.next)location.href=r.next;else{say('Passkey added.',true);setTimeout(()=>location.reload(),600)}}}
catch(e){say(e.name==='NotAllowedError'?'The passkey prompt was closed or timed out.':e.message)}finally{b.disabled=false}}}
"#;

/// The account page's buttons.
pub const ACCOUNT_JS: &str = r#"
document.addEventListener('click',async e=>{const t=e.target.closest('[data-op]');if(!t)return;const op=t.dataset.op;
if(op==='unlink'&&!confirm('Remove this way of signing in?'))return;
try{await post('/auth/account',{op,key:t.dataset.key,ref:t.dataset.ref,name:op==='rename'?$('#name').value:undefined});
if(op==='rename')say('Saved.',true);else location.reload()}catch(err){say(err.message)}});
"#;

/// The team page's buttons.
pub const TEAM_JS: &str = r#"
const $=s=>document.querySelector(s);
function say(t,ok){const m=$('#msg');m.className=t?(ok?'ok':'err'):'';m.textContent=t||''}
async function post(b){const r=await fetch('/auth/team',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(b),credentials:'same-origin'});
const j=await r.json().catch(()=>({}));if(!r.ok)throw new Error(j.error||('HTTP '+r.status));return j}
document.addEventListener('click',async e=>{const t=e.target.closest('button[data-op]');if(!t)return;const op=t.dataset.op;say('');
try{if(op==='invite'){const j=await post({op,role:$('#irole').value,days:+$('#idays').value,note:$('#inote').value});
const p=$('#ilink');p.textContent=j.link;const c=document.createElement('button');c.className='btn inline';c.textContent='Copy';
c.onclick=()=>navigator.clipboard.writeText(j.link).then(()=>c.textContent='Copied');p.append(' ',c);return}
if(op==='remove'&&!confirm('Remove this account? Its sessions end and its saved chats stay on the node.'))return;
await post({op,uid:t.dataset.uid,ref:t.dataset.ref});location.reload()}catch(err){say(err.message)}});
document.addEventListener('change',async e=>{const t=e.target;if(t.dataset.op!=='role')return;
try{await post({op:'role',uid:t.dataset.uid,role:t.value});say('Role changed.',true)}catch(err){say(err.message);setTimeout(()=>location.reload(),1200)}});
"#;

/// HTML-escape text (html.escape with quote=True).
pub fn esc(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c => out.push(c),
        }
    }
    out
}

/// `value` as a JavaScript literal that is safe inside a <script> element: JSON with <, > and &
/// and the two JS line separators escaped, so no string can close the element (</script>), open
/// a comment (<!--) or end the statement early.
pub fn js_literal(value: &serde_json::Value) -> String {
    let mut out = String::new();
    for c in value.to_string().chars() {
        match c {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c => out.push(c),
        }
    }
    out
}

/// A full page. `body_html` must already be escaped where it holds outside text (use esc).
pub fn page(title: &str, body_html: &str, script: &str, status: u16, wide: bool) -> Response {
    let nonce = super::token_urlsafe(16);
    let js = if script.is_empty() {
        String::new()
    } else {
        format!(r#"<script nonce="{nonce}">{script}</script>"#)
    };
    let doc = format!(
        r#"<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="referrer" content="same-origin"><title>{}</title><style nonce="{nonce}">{CSS}</style></head><body><main{}>{body_html}</main>{js}</body></html>"#,
        esc(title),
        if wide { " class=wide" } else { "" },
    );
    let csp = format!(
        "default-src 'none'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; img-src 'self' data:; connect-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    );
    let mut r = Response::html(doc, status);
    r.headers = vec![
        ("Content-Security-Policy".into(), csp),
        ("Cache-Control".into(), "no-store".into()),
        ("X-Content-Type-Options".into(), "nosniff".into()),
        ("Referrer-Policy".into(), "same-origin".into()),
    ];
    r
}

pub fn error_page(msg: &str, status: u16, back: &str) -> Response {
    page(
        "Sign-in problem",
        &format!(
            r#"<h1>That didn't work</h1><div class="err" role="alert">{}</div><p><a href="{}">Back to sign-in</a></p>"#,
            esc(msg),
            esc(back)
        ),
        "",
        status,
        false,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_and_script_values_cannot_break_out() {
        assert_eq!(
            esc(r#"<a href="x">'&"#),
            "&lt;a href=&quot;x&quot;&gt;&#x27;&amp;"
        );
        let lit = js_literal(&serde_json::json!("</script><!--\u{2028}"));
        assert!(!lit.contains('<') && !lit.contains('\u{2028}'));
        let p = page("T <x>", "<p>hi</p>", "go()", 200, false);
        let csp = p.header("Content-Security-Policy").unwrap().to_string();
        let nonce = csp
            .split("'nonce-")
            .nth(1)
            .unwrap()
            .split('\'')
            .next()
            .unwrap();
        let body = String::from_utf8(p.body).unwrap();
        assert!(body.contains(&format!(r#"<script nonce="{nonce}">go()</script>"#)));
        assert!(
            body.contains("<title>T &lt;x&gt;</title>") && csp.contains("frame-ancestors 'none'")
        );
    }
}
