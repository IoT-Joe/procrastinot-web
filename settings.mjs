export function commands(subjects, durations, fusion) {
  const names = subjects.split('|').map(s=>s.trim());
  const mins = durations.split('|').map(s=>s.trim());
  if (names.length > 12 || new Set(names).size !== names.length ||
      names.some(s=>!/^[ -~]{1,20}$/.test(s))) throw Error('Enter 1–12 distinct printable ASCII names, 1–20 characters each.');
  if (mins.length !== 4 || mins.some(s=>!/^([1-9]|[1-9][0-9])$/.test(s)))
    throw Error('Enter a whole number from 1 to 99 in each break field.');
  const result = [
    ['SUBJECTS:'+names.join('|'),'SUBJECTS_UPDATED',String(names.length)],
    ['LEAVE_MINUTES:'+mins.join('|'),'LEAVE_MINUTES_UPDATED']
  ];
  if (fusion) {
    if (!['STRICT','LIGHT'].includes(fusion)) throw Error('Unknown fusion mode');
    result.push(['FUSION:'+fusion,'FUSION_UPDATED',fusion]);
  }
  return result;
}

export function exchange(send, report, timeout=6000) {
  let queue=[], timer;
  function stop(message) {
    clearTimeout(timer);
    queue=[];
    report(message,false);
  }
  function next() {
    if (!queue.length) return stop('Pico confirmed all requested settings.');
    const item=queue[0];
    const name=item[0].split(':')[0];
    report('Waiting for Pico · '+name,true);
    timer=setTimeout(()=>stop('No reply for '+name+'. Check the device connection and firmware. Earlier changes may have applied.'),timeout);
    Promise.resolve(send(item[0])).catch(()=>{
      if (queue[0]===item) stop('Could not send '+name+'. Check the connection.');
    });
  }
  return {
    start(items) { if (!queue.length) {queue=items.slice(); next();} },
    cancel() { if (queue.length) stop('Disconnected. Check the settings on the Pico.'); },
    ack(kind,detail) {
      if (!queue.length) return;
      const [,expected,value]=queue[0];
      if (kind==='FUSION_BUSY' && expected==='FUSION_UPDATED')
        return stop('Break settings applied. Change fusion while idle.');
      if (kind!==expected || (value!==undefined && String(detail)!==value)) return;
      clearTimeout(timer);
      queue.shift();
      next();
    }
  };
}
