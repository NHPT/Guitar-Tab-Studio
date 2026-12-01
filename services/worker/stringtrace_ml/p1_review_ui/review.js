"use strict";
const $ = id => document.getElementById(id);
const checks = ["missed_notes_reviewed", "extra_notes_reviewed", "repeated_attacks_reviewed", "string_fret_positions_reviewed"];
let state, mode = "alignment", selected = "", peaks, annotations, dirty = false, loadSequence = 0;
let bounds = [0, 1];
const labels = {approve:"已通过", reject:"存在问题", unresolved:"无法判定"};
const modality = value => value === "directinput" ? "直录" : "音箱麦克风";
const name = row => row.recording_id.split(":").slice(3).join(":");
const list = () => mode === "alignment" ? state.samples : state.views;
const key = row => mode === "alignment" ? row.sample_id : row.id;
const current = () => list().find(row => key(row) === selected);
const seconds = value => Number(value).toFixed(3);
async function request(url, payload) {
  const result = await fetch(url, payload ? {
    method:"POST", headers:{"Content-Type":"application/json", "X-Review-Token":state.token},
    body:JSON.stringify(payload)
  } : undefined);
  const data = await result.json();
  if (!result.ok) throw new Error(data.error || "请求失败");
  return data;
}
function message(text, error = false, target = "message") {
  $(target).textContent = text;
  $(target).classList.toggle("error", error);
}
function filtered() {
  const search = $("search").value.toLowerCase(), filter = $("filter").value;
  return list().filter(row => name(row).toLowerCase().includes(search) &&
    (filter === "all" || filter === "pending" && !row.decision ||
     filter === "approve" && row.decision === "approve" ||
     filter === "issues" && ["reject","unresolved"].includes(row.decision)));
}
function progress() {
  const a = state.gates.alignment, f = state.gates.completeness;
  $("onset-count").textContent = `${a.approved_observations}/${a.samples}`;
  $("full-count").textContent = `${f.approved}/${f.required_audio_views}`;
  $("export-progress").textContent = `起音通过 ${a.approved_observations}/${a.samples} · 整段通过 ${f.approved}/${f.required_audio_views} · 声明${a.human_attestation_verified ? "有效" : "尚未绑定"}`;
  $("export").disabled = !$("export-confirm").checked || a.pending > 0 || a.rejected_or_unresolved > 0;
  const training = state.training || {};
  if (training.state === "running") {
    $("gate-status").textContent = training.GPU_training_started ? "MPS 训练中 · 复核可选" :
      training.CPU_training_started ? "CPU 训练中 · 复核可选" : "训练准备中 · 复核可选";
  } else if (["failed", "rejected"].includes(training.state)) {
    $("gate-status").textContent = "训练已停止 · 复核可选";
  } else if (training.state === "completed") {
    $("gate-status").textContent = "研究训练已完成 · 复核可选";
  } else {
    $("gate-status").textContent = "人工复核为可选抽查";
  }
}
function renderQueue() {
  const rows = filtered();
  $("queue-list").replaceChildren();
  rows.forEach(row => {
    const button = document.createElement("button");
    button.type = "button"; button.className = key(row) === selected ? "active" : "";
    button.setAttribute("aria-current", String(key(row) === selected));
    const title = document.createElement("span"); title.className = "queue-name"; title.textContent = name(row);
    const detail = document.createElement("small");
    detail.textContent = `${modality(row.modality)} · ${labels[row.decision] || "待审核"}` +
      (mode === "alignment" ? ` · ${seconds(row.estimated_onset_seconds)} s` : "");
    button.append(title, detail);
    button.addEventListener("click", () => choose(key(row)));
    $("queue-list").append(button);
  });
  if (!rows.length) $("queue-list").textContent = "没有匹配记录";
  const index = rows.findIndex(row => key(row) === selected);
  $("position").textContent = index < 0 ? "—" : `${index + 1} / ${rows.length}`;
  $("previous").disabled = index <= 0;
  $("next").disabled = index < 0 || index >= rows.length - 1;
}
function allowLeave() {
  return !dirty || window.confirm("本条还有未保存的修改，确认离开？");
}
function markDirty() {
  dirty = true;
  $("save-status").textContent = "有未保存修改";
  updateSave();
}
function updateSave() {
  const row = current();
  if (!row) return;
  const approved = $("decision").value === "approve";
  let valid = !!$("reviewer").value.trim() && !!$("decision").value && $("human-confirm").checked;
  if (approved && mode === "alignment") {
    const value = $("observed").value;
    valid = valid && value !== "" && Number.isFinite(Number(value)) &&
      Number(value) >= Number(row.clip_start_seconds) &&
      Number(value) <= Number(row.clip_start_seconds) + row.clip_duration;
  }
  if (approved && mode === "completeness") valid = valid && checks.every(id => $(id).checked) && !$("issues").value.trim();
  $("save").disabled = !valid || !dirty;
}
async function choose(identity, skipGuard = false) {
  if (!skipGuard && !allowLeave()) return;
  selected = identity; dirty = false; peaks = undefined; annotations = undefined;
  const sequence = ++loadSequence, row = current();
  if (!row) { renderQueue(); return; }
  $("audio").pause();
  $("context").textContent = mode === "alignment" ? "起音对齐 / P1 训练候选" : "整段标注完整性 / P1 训练候选";
  $("recording").textContent = name(row);
  $("detail").textContent = `${modality(row.modality)} · ${row.recording_id.includes(":chords:") ? "和弦" : "音阶"} · ` +
    (mode === "alignment" ? `试听片段 ${row.clip_duration.toFixed(2)} s` : `完整录音 ${row.duration.toFixed(2)} s`);
  $("waveform-title").textContent = mode === "alignment" ? "起音波形" : "完整录音波形";
  $("waveform").setAttribute("aria-label", mode === "alignment" ? "音频波形，点击标记人工观测起音" : "完整录音波形，点击跳转播放");
  $("waveform-hint").textContent = mode === "alignment" ? "点击波形标记起音；数值使用源录音时间。" : "点击波形定位，结合逐弦标注审阅整段音频。";
  $("onset-fields").hidden = mode !== "alignment";
  $("completeness-fields").hidden = mode !== "completeness";
  $("annotation-section").hidden = mode !== "completeness";
  $("zoom-label").hidden = mode !== "alignment";
  $("loop-label").hidden = mode !== "alignment";
  document.querySelector(".legend").hidden = mode !== "alignment";
  $("observed").value = row.reviewed_audio_onset_seconds || "";
  $("reviewer").value = row.reviewer || $("reviewer").value;
  $("decision").value = row.decision || ""; $("notes").value = row.notes || "";
  $("issues").value = (row.issues || []).join("\n");
  checks.forEach(id => $(id).checked = row[id] === true);
  $("human-confirm").checked = false;
  $("human-label").textContent = mode === "alignment" ?
    "我已实际试听并查看波形，起音为本人观测。" : "我已完整试听此视图，并结合逐弦标注完成审核。";
  $("save-status").textContent = row.decision ? `已保存 · ${labels[row.decision]}` : "尚未填写";
  if (mode === "alignment") {
    $("observed").min = row.clip_start_seconds;
    $("observed").max = Number(row.clip_start_seconds) + row.clip_duration;
    $("onset-range").textContent = `可观测范围 ${seconds(row.clip_start_seconds)}–${seconds(Number(row.clip_start_seconds)+row.clip_duration)} s · 自动估计 ${seconds(row.estimated_onset_seconds)} s`;
  }
  $("audio").src = mode === "alignment" ? `/media/clip/${row.sample_id}` : `/media/view/${row.id}`;
  $("audio").loop = mode === "alignment" && $("loop").checked;
  $("audio").playbackRate = Number($("speed").value);
  message("正在载入波形…");
  renderQueue(); updateSave(); draw();
  try {
    const waveform = await request(`/api/waveform/${mode}/${identity}`);
    if (sequence !== loadSequence) return;
    peaks = waveform; draw(); message("");
    if (mode === "completeness") {
      const data = await request(`/api/annotations/${identity}`);
      if (sequence !== loadSequence) return;
      annotations = data; renderAnnotations(); drawFrets();
    }
  } catch (error) {
    if (sequence === loadSequence) message(error.message, true);
  }
}
function canvasContext(id) {
  const canvas = $(id), rect = canvas.getBoundingClientRect(), scale = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.round(rect.width * scale));
  canvas.height = Math.max(1, Math.round(rect.height * scale));
  const ctx = canvas.getContext("2d"); ctx.scale(scale, scale);
  return [ctx, rect.width, rect.height];
}
function draw() {
  const [ctx, width, height] = canvasContext("waveform"), row = state && current();
  if (!row || !peaks) { ctx.fillStyle="#687670"; ctx.fillText("正在载入波形…", 20, height/2); return; }
  const start = mode === "alignment" ? Number(row.clip_start_seconds) : 0;
  const zoom = mode === "alignment" ? Number($("zoom").value) : 1;
  const span = peaks.duration / zoom;
  const center = mode === "alignment" ? Number(row.estimated_onset_seconds) - start : peaks.duration/2;
  const left = Math.max(0, Math.min(peaks.duration - span, center - span/2));
  bounds = [left, left + span];
  const x = seconds => 14 + (seconds - left) / span * (width-28);
  const peakMax = Math.max(0.01, ...peaks.peaks);
  const mid = height/2-9, amplitude = height*.32;
  ctx.strokeStyle="#708878"; ctx.lineWidth=1;
  for (let px=14; px<width-14; px++) {
    const a = left + (px-14)/(width-28)*span;
    const b = left + (px-13)/(width-28)*span;
    const first = Math.floor(a/peaks.duration*peaks.peaks.length);
    const last = Math.max(first+1,Math.ceil(b/peaks.duration*peaks.peaks.length));
    const peak = Math.max(0,...peaks.peaks.slice(first,last))/peakMax*amplitude;
    ctx.beginPath(); ctx.moveTo(px,mid-peak); ctx.lineTo(px,mid+peak); ctx.stroke();
  }
  ctx.font="11px -apple-system, sans-serif"; ctx.fillStyle="#687670";
  for (let i=0;i<=4;i++) {
    const time=left+span*i/4, label=(start+time).toFixed(3);
    ctx.textAlign=i===0?"left":i===4?"right":"center";
    ctx.fillText(label+" s",x(time),height-10);
  }
  const marker=(source,color,dash) => {
    const time=source-start;
    if(time<left || time>left+span) return;
    ctx.strokeStyle=color; ctx.lineWidth=1.7; ctx.setLineDash(dash);
    ctx.beginPath();ctx.moveTo(x(time),13);ctx.lineTo(x(time),height-31);ctx.stroke();ctx.setLineDash([]);
  };
  if(mode==="alignment") {
    marker(Number(row.raw_onset_seconds),"#8d9890",[3,4]);
    marker(Number(row.estimated_onset_seconds),"#303d35",[6,4]);
    if($("observed").value!=="") marker(Number($("observed").value),"#196f61",[]);
  }
  marker(start+$("audio").currentTime,"#a4b2aa",[]);
}
$("waveform").addEventListener("click", event => {
  if (!peaks) return;
  const rect=$("waveform").getBoundingClientRect();
  const time=bounds[0]+Math.max(0,Math.min(1,(event.clientX-rect.left-14)/(rect.width-28)))*(bounds[1]-bounds[0]);
  if(mode==="alignment") {
    $("observed").value=seconds(Number(current().clip_start_seconds)+time);markDirty();draw();
  } else { $("audio").currentTime=time;draw();drawFrets(); }
});
function renderAnnotations() {
  const table=document.createElement("table"), head=document.createElement("thead"), hr=document.createElement("tr");
  ["原始起音 s","对齐估计 s","弦","绝对品位","音高","标注状态"].forEach(text=>{const th=document.createElement("th");th.textContent=text;hr.append(th);});
  head.append(hr);table.append(head);
  const body=document.createElement("tbody"), offset=Number(annotations.correction.offset_seconds || 0);
  annotations.raw_events.forEach((event,index)=>{
    const tr=document.createElement("tr");tr.dataset.onset=event.raw_onset+offset;
    const valid=annotations.correction.effective_events?.[index]?.positive_label_valid ?? event.position_valid;
    if(!valid)tr.className="invalid";
    const values=[seconds(event.raw_onset),seconds(event.raw_onset+offset),event.string,event.fret,event.pitch,valid?"待人工核验":"无效或未知"];
    values.forEach((value,column)=>{const td=document.createElement("td");if(column===1){const button=document.createElement("button");button.type="button";button.textContent=value;button.addEventListener("click",()=>{$("audio").currentTime=Math.max(0,event.raw_onset+offset);draw();drawFrets();});td.append(button);}else{td.textContent=value;}tr.append(td);});
    body.append(tr);
  });
  table.append(body);$("annotation-table").replaceChildren(table);
}
function drawFrets() {
  if(mode!=="completeness" || !annotations)return;
  const [ctx,width,height]=canvasContext("fret-canvas"), time=$("audio").currentTime;
  const start=Math.max(0,time-2), span=8, offset=Number(annotations.correction.offset_seconds||0);
  const x=value=>42+(value-start)/span*(width-56);
  ctx.font="11px -apple-system, sans-serif";ctx.textAlign="left";
  for(let string=1;string<=6;string++){
    const y=16+(string-1)*24;ctx.fillStyle="#687670";ctx.fillText(`${string} 弦`,6,y+4);
    ctx.strokeStyle="#d0d9d1";ctx.beginPath();ctx.moveTo(42,y);ctx.lineTo(width-14,y);ctx.stroke();
  }
  annotations.raw_events.forEach(event=>{
    const onset=event.raw_onset+offset,end=event.raw_offset+offset;
    if(end<start||onset>start+span)return;
    const left=x(Math.max(start,onset)),right=x(Math.min(start+span,end)),y=16+(event.string-1)*24;
    ctx.fillStyle=event.position_valid?"#cfdfd3":"#e4d2ca";ctx.fillRect(left,y-8,Math.max(3,right-left),16);
    if(onset>=start){ctx.fillStyle="#30573e";ctx.fillText(String(event.fret),left+3,y+4);}
  });
  ctx.strokeStyle="#196f61";ctx.beginPath();ctx.moveTo(x(time),5);ctx.lineTo(x(time),height-17);ctx.stroke();
  ctx.fillStyle="#687670";ctx.fillText(`${start.toFixed(1)}–${(start+span).toFixed(1)} s`,42,height-3);
}
$("fret-canvas").addEventListener("click",event=>{
  if(!annotations)return;
  const rect=$("fret-canvas").getBoundingClientRect(),start=Math.max(0,$("audio").currentTime-2);
  $("audio").currentTime=Math.min(current().duration,start+Math.max(0,Math.min(1,(event.clientX-rect.left-42)/(rect.width-56)))*8);draw();drawFrets();
});
$("audio").addEventListener("timeupdate",()=>{draw();drawFrets();document.querySelectorAll("#annotation-table tr[data-onset]").forEach(row=>row.classList.toggle("current",Math.abs(Number(row.dataset.onset)-$("audio").currentTime)<.12));});
$("audio").addEventListener("error",()=>message("音频载入失败，请重新载入本条。",true));
$("audio").addEventListener("loadedmetadata",()=>{$("audio").playbackRate=Number($("speed").value);});
$("speed").addEventListener("change",()=>{$("audio").playbackRate=Number($("speed").value);});
$("loop").addEventListener("change",()=>{$("audio").loop=$("loop").checked&&mode==="alignment";});
$("zoom").addEventListener("change",draw);
$("observed").addEventListener("input",()=>{markDirty();draw();});
["reviewer","decision","notes","issues","human-confirm",...checks].forEach(id=>$(id).addEventListener("input",markDirty));
["minus-ms","plus-ms"].forEach((id,index)=>$(id).addEventListener("click",()=>{
  if($("observed").value==="")return;
  $("observed").value=seconds(Number($("observed").value)+(index?0.001:-0.001));markDirty();draw();
}));
$("clear-onset").addEventListener("click",()=>{$("observed").value="";markDirty();draw();});
["search","filter"].forEach(id=>$(id).addEventListener("input",renderQueue));
["previous","next"].forEach((id,index)=>$(id).addEventListener("click",()=>{const rows=filtered(),at=rows.findIndex(row=>key(row)===selected),row=rows[at+(index?1:-1)];if(row)choose(key(row));}));
async function changeMode(value) {
  if(mode===value||!allowLeave())return;
  mode=value;dirty=false;$("mode-alignment").setAttribute("aria-pressed",String(mode==="alignment"));
  $("mode-completeness").setAttribute("aria-pressed",String(mode==="completeness"));
  $("filter").value="all";$("search").value="";$("zoom").value="1";
  await choose(key(list().find(row=>!row.decision)||list()[0]),true);
}
$("mode-alignment").addEventListener("click",()=>changeMode("alignment"));
$("mode-completeness").addEventListener("click",()=>changeMode("completeness"));
$("review-form").addEventListener("submit",async event=>{
  event.preventDefault();if($("save").disabled)return;$("save").disabled=true;
  const changes={reviewer:$("reviewer").value,decision:$("decision").value,notes:$("notes").value};
  if(mode==="alignment")changes.reviewed_audio_onset_seconds=$("observed").value;
  else{changes.issues=$("issues").value.split("\n").map(value=>value.trim()).filter(Boolean);checks.forEach(id=>changes[id]=$(id).checked);}
  try {
    state=await request("/api/save",{mode,id:selected,revision:state.revision,human_confirmed:$("human-confirm").checked,changes});
    dirty=false;$("save-status").textContent="已保存";$("human-confirm").checked=false;progress();renderQueue();
    message("本条结果已保存。");updateSave();
  }catch(error){message(error.message,true);updateSave();}
});
$("open-export").addEventListener("click",()=>{$("export-panel").hidden=false;progress();$("export-panel").scrollIntoView({behavior:"smooth",block:"center"});});
$("close-export").addEventListener("click",()=>{$("export-panel").hidden=true;});
$("export-confirm").addEventListener("input",progress);
$("export").addEventListener("click",async()=>{
  if(dirty){message("先保存当前修改，再导出。",true,"export-message");return;}
  $("export").disabled=true;
  try{
    const result=await request("/api/export",{revision:state.revision,human_confirmed:$("export-confirm").checked});
    const url=URL.createObjectURL(new Blob([JSON.stringify(result.attestation,null,2)],{type:"application/json"}));
    const link=document.createElement("a");link.href=url;link.download="P1-review-attestation.json";link.click();URL.revokeObjectURL(url);
    state=await request("/api/state");progress();message("声明已保存并下载；起音子门禁"+(result.gates.alignment.manual_alignment_gate_passed?"通过。":"尚未通过。"),false,"export-message");
  }catch(error){message(error.message,true,"export-message");progress();}
});
window.addEventListener("resize",()=>{draw();drawFrets();});
window.addEventListener("beforeunload",event=>{if(dirty){event.preventDefault();event.returnValue="";}});
(async()=>{
  try{state=await request("/api/state");progress();await choose(key(list().find(row=>!row.decision)||list()[0]),true);}
  catch(error){$("recording").textContent="材料载入失败";message(error.message,true);}
})();
