// Only fresh USB events enter this function. Never replay cloud history.
export async function publish(send,topic,body) {
  if(!/^[0-9a-f]{32}$/.test(topic)) throw Error("Invalid topic");
  const response=await send("https://ntfy.sh/pn-"+topic,{
    method:"POST",body,credentials:"omit",referrerPolicy:"no-referrer",
    signal:AbortSignal.timeout(8000)
  });
  if(!response.ok) throw Error("Notification service unavailable");
}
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
