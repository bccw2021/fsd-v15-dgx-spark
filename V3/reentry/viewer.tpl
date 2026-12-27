/* Extra controls for the two manually reviewed clips. */
#inspect{margin:9px 0;padding:9px 12px;background:#f4f7fa;border-radius:7px}
#inspect button{font-size:13px;background:#fff;min-height:32px}
#inspect button[aria-pressed=true]{background:#123450;color:white}
#inspect button[data-kind="P"]{border-bottom:3px solid #ac6720}
#inspect button[data-match="true"]{border-bottom-color:#028476}
#auditFocus{font-weight:600;color:#633376;font-size:13px;margin-top:6px}
#partialTotals{font-weight:600;color:var(--ink)}
#selectedNotes{margin-top:8px}
<!-- slot -->
<div id="inspect">
 <div class="row" id="shortcuts"><b>逐车放大</b></div>
 <div id="auditFocus" role="status"></div>
</div>
<!-- slot -->
function focusTrack(id,track,i) {
 pause();
 $('group').value='all';
 $('boxes').checked=false;
 $('zoom').checked=true;
 $('layer').value='none';
 t=i;
 select(id);
 look=track;
 $('stage').scrollIntoView()
}
function trackButton(parent,id,track,i,text) {
 const button=document.createElement('button');
 const state=track.states[i-4], f=d.cases[id].frames[i];
 button.textContent=text;
 button.dataset.kind=state;
 button.dataset.match=String(f.audit.trial[track.code]!=null);
 button.dataset.code=track.code;
 button.dataset.index=i;
 button.title=id+' · '+track.title+' · '+sec(i)+' 秒';
 button.onclick=()=>focusTrack(id,track,i);
 parent.append(button)
}
function renderAudit() {
 for(const button of document.querySelectorAll('[data-code]')){
  const picked=look?.code===button.dataset.code && (button.parentElement.id==='shortcuts'||t===+button.dataset.index);
  button.setAttribute('aria-pressed',String(picked))
 }
 const track=look?.code, a=active().frames[t].audit, state=look?.states[t-4];
 const selected=track && a && state && state!=='-' && state!=='U';
 $('auditFocus').textContent=selected?'与实拍目视框的交并比　'+sides.map(s=>names[s]+' '+(
    a[s][track]==null?'未配对':n(a[s][track],3)
  )).join('　')+'。放大图不画框。':'';
}
function setupAudit() {
 const p=d.totals.P;
 $('focusStats').textContent+='　疑似局部遮挡 '+p.baseline+' / '+p.total+' → '+p.trial+' / '+p.total+' 框。';
 const panel=document.createElement('div');
 panel.id='selectedNotes';
 panel.innerHTML='<h2>疑似局部遮挡　·　逐个核对 6 个估框</h2>'+
  '<p id="partialTotals" class="note"></p><div class="row" id="partialCases"></div>'+
  '<p class="note">每个按钮对应一个实拍估框。括号内依次为上轮与本轮。✓ 表示找到重合的检测框，× 表示未配对。点击后按左右键跟随车辆。</p>'+
  '<p class="note" id="partialCaveat"></p>'+
  '<p class="note">在同一行程的 05 和 07 窗口，Codex 按后四帧实拍估计车身范围。三列均用同一检测器，与估框按交并比从高到低一对一配对，至少 0.50 算匹配。估框、漏检与错位都影响结果。没有独立身份标注，不能证明车辆完全被挡后重新出现。</p>'+
  '<p class="note" id="reviewBreakdown"></p>';
 $('tracks').insertBefore(panel,$('tracks').querySelector('details'));
 const describe=r=>sides.map(a=>names[a]+' '+r[a]+' / '+r.total).join('　');
 $('partialTotals').textContent=describe(p)+' 框。';
 $('reviewBreakdown').textContent=['V','C'].map(s=>positions[s]+'　'+describe(d.totals[s])+' 框。').join('　')+'过小或模糊的目标不计入。';
 const seen=new Set(), absent=[];
 for(const id of ['curve-05','curve-07']){
  const w=d.cases[id];
  for(const track of w.review){
   const code=track.code;
   const target={B:7,C:7,E:5,K:6,M:7}[code];
   if(target!=null)trackButton($('shortcuts'),id,track,target,id.slice(-2)+' · '+(code==='E'?'被挡的浅色车':track.title)+' '+sec(target)+' 秒');
   for(let i=4;i<8;i++){
    if(track.states[i-4]!=='P')continue;
    const audit=w.frames[i].audit;
    if(audit.trial[code]!=null)seen.add(id.slice(-2)+' '+code);
    if(audit.truth[code]==null)absent.push(id.slice(-2)+' '+code+' '+sec(i)+' 秒');
    const result=arms.map(s=>w.frames[i].audit[s][code]!=null?'✓':'×').join(' → ');
    trackButton($('partialCases'),id,track,i,id.slice(-2)+' '+code+' '+sec(i)+' 秒（'+result+'）')
   }
  }
 }
 $('partialCaveat').textContent='本轮匹配涉及 '+seen.size+' 个目视编号'+(seen.size?'（'+[...seen].join('、')+'）':'')+
  '。同一编号可在多帧计数。'+(absent.length?'实拍检测器也未配上 '+absent.join('、')+' 的估框。':'');
 const jump=document.createElement('a');jump.href='#selectedNotes';jump.textContent='查看 6 个遮挡估框';
 $('shortcuts').append(jump);
}
