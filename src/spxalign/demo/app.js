'use strict'
const $=k=>document.getElementById(k)
let subtitleText='',info=null,wav=null,pcm=null,playing=null,url=null,ctx=null,data=null,active=0,job=0,busy=false
function update(msg,bad=false){$('status').textContent=msg;$('status').classList.toggle('bad',bad);$('run').disabled=busy||!pcm||!$('text').value.trim()}
function reset(){stop();$('results').hidden=true;data=null}
async function openAudio(file,label,example=null){
 const handle=++job;reset();wav=pcm=null;$('audio').hidden=true
 if(url){URL.revokeObjectURL(url);url=null;$('audio').removeAttribute('src')}
 update('正在读取录音…')
 try{
  if(!info)throw Error('模型信息尚未载入，请重试。')
  if(file.size>300*1024*1024)throw Error('所选文件太大，请先截取一段试听。')
  if(!ctx)ctx=new AudioContext()
  const decoded=await ctx.decodeAudioData(await file.arrayBuffer())
  if(decoded.duration<.08||decoded.duration>info.limit)throw Error('音频应为 80 毫秒至 1 小时。')
  const offline=new OfflineAudioContext(1,Math.round(decoded.duration*16000),16000)
  const src=offline.createBufferSource();src.buffer=decoded;src.connect(offline.destination);src.start()
  const buf=await offline.startRendering()
  if(handle!==job)return
  pcm=buf.getChannelData(0);wav=decoded
  if(url)URL.revokeObjectURL(url)
  url=URL.createObjectURL(file);$('audio').src=url;$('audio').hidden=false
  $('filelabel').textContent=label;$('filetip').textContent=wav.duration.toFixed(2)+' 秒　·　点击切换录音'
  $('text').value=example?.text||'';$('lang').value=example?.language||'auto'
  update(example?'例句已载入，点击「开始对齐」后可逐词试听。':'请填入和录音对应的文字。')
 }catch(e){if(handle===job)update('无法读取音频。'+e.message,true)}
}
$('file').onchange=e=>{if(e.target.files[0])openAudio(e.target.files[0],e.target.files[0].name)}
$('drop').ondragover=e=>{e.preventDefault();$('drop').classList.add('active')}
$('drop').ondragleave=()=>$('drop').classList.remove('active')
$('drop').ondrop=e=>{e.preventDefault();$('drop').classList.remove('active');const f=e.dataTransfer.files[0];if(f)openAudio(f,f.name)}
function edited(){reset();++job;update(pcm?'请核对读音和转写，然后开始。':'请先选择音频。')}
function changedMode(){
 const automatic=$('quality').value!=='fast'||$('profile').value!=='general'
 $('details').disabled=automatic
 $('details').checked=automatic||reviewRequested
 edited()
}
let reviewRequested=false
$('details').onchange=()=>{reviewRequested=$('details').checked;edited()}
$('text').oninput=edited;$('lang').onchange=edited;$('quality').onchange=changedMode;$('precision').onchange=edited;$('profile').onchange=changedMode
function stop(){if(playing){try{playing.stop()}catch{}playing.disconnect();playing=null}$('audio').pause()}
$('audio').onplay=()=>{if(playing){try{playing.stop()}catch{}playing=null}}
$('stop').onclick=stop
$('run').onclick=async()=>{
 if(!pcm||busy)return
 const serial=++job;busy=true;reset();$('run').textContent='计算中…';update('正在本机推理。首次使用会校验权重并加载模型。')
 const t0=performance.now()
 try{
  const meta=new TextEncoder().encode(JSON.stringify({text:$('text').value,language:$('lang').value,quality:$('quality').value,precision:$('precision').value,profile:$('profile').value,review:reviewRequested}))
  const size=new DataView(new ArrayBuffer(4));size.setUint32(0,meta.length,true)
  const req=new Blob([size.buffer,meta,pcm],{type:'application/octet-stream'})
  const res=await fetch('/align',{method:'POST',body:req})
  const out=await res.json()
  if(serial!==job)return
  if(!res.ok)throw Error(out.error||'请重新尝试')
  subtitleText=out.srt;delete out.srt
  data=out;active=0;$('results').hidden=false
  const lx={en:'英文',zh:'中文',mixed:'中英混读'}
  $('summary').textContent=lx[data.language]+'　·　'+data.words.length.toLocaleString('zh-CN')+' 个字词　·　'+data.details.windows+' 个窗口　·　'+data.device.toUpperCase()+' '+data.precision.toUpperCase()+' 推理 '+data.elapsed.toFixed(2)+' 秒'
  update('对齐完成，共用时 '+((performance.now()-t0)/1000).toFixed(2)+' 秒。点击下方的字词就能试听。')
  renderRisk();choose(0,false);$('results').scrollIntoView({behavior:'smooth'})
 }catch(e){if(serial===job)update(e.message,true)}
 finally{busy=false;$('run').textContent='开始对齐 →';$('run').disabled=!pcm||!$('text').value.trim()}
}
function wave(t){
 const c=$('wave'),k=devicePixelRatio||1,w=c.width=Math.round(c.clientWidth*k),h=c.height=Math.round(115*k)
 const g=c.getContext('2d'),l=Math.max(0,t.start-.95),r=Math.min(wav.duration,t.end+.95)
 const x=n=>w*(n-l)/(r-l)
 g.fillStyle='#f2f5f4';g.fillRect(0,0,w,h);g.fillStyle='#beebda';g.fillRect(x(t.start),0,x(t.end)-x(t.start),h)
 const peaks=new Float32Array(w);let max=.000001
 for(let i=0;i<w;i++){
  const a=Math.floor(16000*(l+i*(r-l)/w)),b=Math.ceil(16000*(l+(i+1)*(r-l)/w))
  for(let j=a;j<Math.min(pcm.length,b);j++)peaks[i]=Math.max(peaks[i],Math.abs(pcm[j]))
  max=Math.max(max,peaks[i])
 }
 for(let i=0;i<w;i++){
  const z=Math.max(.9,h*.45*Math.pow(peaks[i]/max,.69))
  g.fillStyle=i>=x(t.start)&&i<x(t.end)?'#006655':'#8ca5a3';g.fillRect(i,h/2-z,1,2*z)
 }
}
const asrWarn=q=>Number.isFinite(q.asr_review_score)&&q.asr_review_score>.70
const alertRisk=q=>Number.isFinite(q.review_score)&&(asrWarn(q)||q.review_score>.30||q.mismatch_score>.30)
let priorities=[],selectedRisk=new Set(),ranks=new Map()
const warn=q=>selectedRisk.has(q)
const note=q=>q.mismatch_score>.30?'文字与声音可能不匹配':asrWarn(q)||$('riskOrder').value==='asr'?'请核对转写文字':q.far_score>.20?'可能有较大错位':'请核对时间边界'
function renderRisk(){
 const avail=Number.isFinite(data.words[0].review_score),canASR=Number.isFinite(data.words[0].asr_review_score)
 $('review').hidden=!avail
 priorities=[];selectedRisk.clear();ranks.clear()
 if(!avail)return
 const input=$('riskOrder')
 $('asrOrder').disabled=!canASR
 if(!canASR&&input.value==='asr')input.value='warning'
 const automatic=input.value==='warning'
 const key=input.value==='asr'?'asr_review_score':'review_score'
 const ids=data.words.map((_,i)=>i)
 priorities=automatic?ids.filter(i=>alertRisk(data.words[i])):ids.sort((i,j)=>data.words[j][key]-data.words[i][key]).slice(0,Math.max(1,Math.floor(.1*ids.length)))
 priorities.forEach((i,k)=>{selectedRisk.add(data.words[i]);ranks.set(i,k+1)})
 const n=priorities.length
 $('reviewhead').textContent=n?(automatic?'建议复听 ':'优先检查 ')+n+' 处':'未发现高风险词'
 $('nextReview').hidden=!n
 $('explain').textContent=(automatic?'边界分关注错位，文字分关注音文不匹配。':'按本段内的相对风险排序，至少显示一个词。即使全部正确也会标记。')+'分数越高越建议复听，可能误报。'
}
$('riskOrder').onchange=()=>{
 if(!data)return
 renderRisk();choose(priorities[0]??active,false)
}
$('nextReview').onclick=()=>{
 if(!priorities.length)return
 const cur=priorities.indexOf(active)
 const loc=cur<0&&$('riskOrder').value==='warning'?priorities.find(i=>i>active):null
 choose(loc??priorities[(cur+1)%priorities.length])
}
async function choose(i,play=true){
 if(!data||i<0||i>=data.words.length)return
 stop();const t=data.words[i];active=i
 const page=Math.floor(i/90),list=$('tokens')
 if(Number.isFinite(t.review_score)){
  const describe=warn(t)?ranks.get(i)+' / '+priorities.length+' · '+note(t)+'　':''
  $('reviewline').textContent=describe+'边界风险 '+Math.round(100*t.review_score)+' / 100　文字风险 '+Math.round(100*t.mismatch_score)+' / 100'+(Number.isFinite(t.asr_review_score)?'　转写复核 '+Math.round(100*t.asr_review_score)+' / 100':'')
 }
 list.replaceChildren();$('chosen').textContent=t.word;$('span').textContent=t.start.toFixed(3)+' – '+t.end.toFixed(3)+' s　·　'+Math.round(1000*(t.end-t.start))+' ms'
 $('prev').disabled=i===0;$('next').disabled=i===data.words.length-1
 for(let j=page*90;j<Math.min(data.words.length,(page+1)*90);j++){
  const q=data.words[j],b=document.createElement('button');b.textContent=q.word
  const n=document.createElement('small');n.textContent=q.start.toFixed(2);b.append(n)
  if(warn(q)){b.classList.add('warning');b.title=note(q);b.setAttribute('aria-label',q.word+'，'+note(q))}
  b.classList.toggle('selected',i===j);b.setAttribute('aria-pressed',String(i===j));b.onclick=()=>choose(j);list.append(b)
 }
 $('paging').hidden=data.words.length<=90;$('count').textContent=page+1+' / '+Math.ceil(data.words.length/90)
 $('before').disabled=page===0;$('after').disabled=(page+1)*90>=data.words.length
 wave(t)
 if(play){
  await ctx.resume();stop()
  const pad=$('pad').checked?.15:0,a=Math.max(0,t.start-pad),b=Math.min(wav.duration,t.end+pad)
  playing=ctx.createBufferSource();playing.buffer=wav;playing.playbackRate.value=Number($('rate').value)
  playing.connect(ctx.destination);playing.start(0,a,b-a)
 }
}
window.onresize=()=>{if(data)wave(data.words[active])}
$('play').onclick=()=>choose(active);$('prev').onclick=()=>choose(active-1);$('next').onclick=()=>choose(active+1)
$('before').onclick=()=>choose((Math.floor(active/90)-1)*90,false);$('after').onclick=()=>choose((Math.floor(active/90)+1)*90,false)
function download(text,ext){
 const blob=new Blob([text],{type:'text/plain;charset=utf-8'}),href=URL.createObjectURL(blob),a=document.createElement('a')
 a.href=href;a.download='spx-alignment.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(href),10000)
}
$('json').onclick=()=>download(JSON.stringify(data,null,2),'json')
$('srt').onclick=()=>download(subtitleText,'srt')
$('csv').onclick=()=>download('\uFEFFword,start_s,end_s,review_score,mismatch_score,far_score,asr_review_score\n'+data.words.map(q=>'"'+q.word.replace(/^[=+@-]/,"'$&").replaceAll('"','""')+'",'+q.start+','+q.end+','+[q.review_score,q.mismatch_score,q.far_score,q.asr_review_score].join(',')).join('\n'),'csv')
fetch('/about').then(r=>r.json()).then(v=>{
 $('presets').hidden=!v.phone;$('pro').hidden=!v.pro;$('pro').disabled=!v.pro
 info=v
 for(const a of v.examples){
  const b=document.createElement('button');b.textContent=a.title;b.onclick=async()=>{const r=await fetch(a.url);if(r.ok)await openAudio(await r.blob(),a.title,a);else update('示例音频无法载入。',true)}
  $('examples').append(b)
 }
 $('examples').hidden=!v.examples.length
}).catch(()=>update('本地模型未连接。',true))
