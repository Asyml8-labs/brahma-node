// SPDX-License-Identifier: AGPL-3.0-only
function live(fn,own){let es=null,busy=false,again=false;
const go=async()=>{if(document.hidden)return;if(busy){again=true;return}busy=true;try{await fn()}catch(e){}busy=false;if(again){again=false;go()}};
const open=()=>{if(own||es||document.hidden)return;es=new EventSource('api/activity?only=state');es.onopen=es.onmessage=go;
es.onerror=()=>{if(es&&es.readyState===2)es=null;go()}};
document.addEventListener('visibilitychange',()=>{if(document.hidden){if(es)es.close();es=null}else{open();go()}});
setInterval(()=>{open();go()},15000);open();go();return go}
