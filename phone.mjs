async function request(send,path,options) {
  const controller = new AbortController();
  const timer = setTimeout(()=>controller.abort(),15000);
  let response;
  try {
    response=await send("https://ntfy.sh/"+path,{
      ...options,credentials:"omit",referrerPolicy:"no-referrer",signal:controller.signal
    });
  } catch(error) {
    if(controller.signal.aborted) throw Error("Timeout after 15 s. Check the phone before retrying.");
    if(globalThis.navigator?.onLine===false) throw Error("Browser offline. Reconnect and try again.");
    throw Error("No readable response. Check Chrome DevTools → Network → ntfy.sh for the error code.");
  } finally {clearTimeout(timer);}
  if(!response.ok) {
    const hint=response.status===429?"Rate limit. Wait before retrying.":
      [401,403].includes(response.status)?"Access denied. Check server permissions.":
      response.status>=500?"Server error. Retry later.":"Request rejected.";
    throw Error("HTTP "+response.status+" · "+hint);
  }
  return response;
}
export async function health(send) {
  const response=await request(send,"v1/health",{method:"GET",cache:"no-store"});
  const info=await response.json().catch(()=>null);
  if(!info?.healthy) throw Error("Unexpected health response. Check your network sign-in.");
}
export async function publish(send,topic,body) {
  if(!/^[0-9a-f]{32}$/.test(topic)) throw Error("Invalid topic");
  const channel="pn-"+topic;
  const response=await request(send,"",{method:"POST",body:JSON.stringify({topic:channel,message:body})});
  const ack=await response.json().catch(()=>null);
  if(!ack?.id || ack.event!=="message" || ack.topic!==channel)
    throw Error("No matching confirmation. Check the phone before retrying.");
}
// Only live device events, never historical records.
export function alerts(send) {
  const seen=new Set();
  return async (ev,topic)=>{
    if(!topic || ev.event_type!=="WASTED_TIME_STARTED" || !ev.event_id ||
       ev.detail==="Unplanned absence" || seen.has(ev.event_id)) return false;
    seen.add(ev.event_id);
    if(seen.size>128) seen.delete(seen.values().next().value);
    await publish(send,topic,"Your study break has ended. Return to your desk and press B1.");
    return true;
  };
}
