// The Pico expects one ASCII command per line and emits newline-framed JSON.
export async function openUSB(port, onLine, onEnd) {
  await port.open({baudRate:115200});
  const reader=port.readable.getReader(), writer=port.writable.getWriter();
  const decoder=new TextDecoder(), encoder=new TextEncoder();
  let closing=false;
  const done=(async()=>{
    let rest='', error;
    try {
      while (!closing) {
        const chunk=await reader.read();
        if (chunk.done) break;
        const rows=(rest+decoder.decode(chunk.value,{stream:true})).split('\n');
        rest=rows.pop();
        if(rest.length>8192) rest='';
        for(const row of rows) onLine(row.trim());
      }
    } catch(e) { error=e; }
    finally {
      closing=true;
      reader.releaseLock();
      writer.releaseLock();
      try {await port.close();} catch(e) {error ||= e;}
      onEnd(error);
    }
  })();
  return {
    usb:true,
    async send({payload:{line}}) {
      if(closing || /[\r\n]/.test(line)) throw Error('USB unavailable');
      await writer.write(encoder.encode(line+'\n'));
      return 'ok';
    },
    async close() {
      if(!closing) {closing=true; await reader.cancel().catch(()=>{});}
      await done;
    }
  };
}
