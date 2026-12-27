const token = document.querySelector('meta[name=studio-token]').content;
const $ = selector => document.querySelector(selector);
const esc = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const musicFlag = flag => ({low_word_probability:'Weak match to sung words',limited_vocal_activity_overlap:'Little detected vocal activity in this interval',collapsed_lyric_timing:'Too much text in a very short interval',no_acoustic_word_anchor:'Could not locate matching sung words',zero_duration:'Missing line duration',verify_line_edges:'Check the start and end of this line',verify_vocal_gender:'Check whether this vocal line is female, male, or duet'}[flag]||flag);
let current = null, revision = 0, lastDrawn = 0;
let submittedJob = null;
let renderedProject = null;
let lastConnectionCheck = 0;
let previousConnection;
async function checkSetup(){
  const control=$('#checkSetup'), title=$('#setupSummary');
  if(control.disabled)return;
  control.disabled=true;
  title.textContent='Checking tools and models…';
  try{
    const report=await api('/api/setup');
    if(!Array.isArray(report.checks))return;
    const issues=report.checks.filter(c=>!c.optional&&!c.passed);
    title.textContent=issues.length?`Setup · ${issues.length} required items need attention`:'Setup · Required tools and models detected';
    title.className=issues.length?'missing':'success';
    const row=c=>`<article><b class="${c.passed?'success':c.unknown?'unknown':'missing'}">${c.passed?'✓':c.unknown?'?':'!'} ${esc(c.name)}</b>
      <div>${esc(c.detail)}${c.hint&&!c.passed?`<br><span class="muted">${esc(c.hint)}</span>`:''}
      ${c.setting?`<br><code>${esc(c.setting)}</code>`:''}</div></article>`;
    $('#setupReport').innerHTML=issues.map(row).join('')+
      '<details><summary>Detected requirements</summary>'+report.checks.filter(c=>!c.optional&&c.passed).map(row).join('')+'</details>'+
      '<details><summary>Optional features</summary>'+report.checks.filter(c=>c.optional).map(row).join('')+'</details>';
    if(issues.length&&!current)$('#setup').open=true;
  }catch(error){title.textContent='Setup check unavailable · '+error.message;title.className='missing';}
  finally{control.disabled=false;}
}
$('#checkSetup').onclick=checkSetup;
async function checkConnection(){
  if(Date.now()-lastConnectionCheck<5000)return;
  lastConnectionCheck=Date.now();
  try{const state=await api('/api/connection');$('#connection').textContent=state.connected?'ComfyUI connected':'Waiting for ComfyUI · queued jobs are held until it connects';$('#connection').className=state.connected?'success':'muted';
    if(previousConnection!==state.connected||previousConnection===undefined)checkSetup();
    previousConnection=state.connected;
  }
  catch(error){
    $('#connection').textContent=error.status===403?'Studio restarted. Click Refresh to reconnect to your saved production.':'Studio connection unavailable · '+error.message;
    if(error.status===403)$('#refresh').onclick=()=>location.reload();
    $('#connection').className='error';
  }
}
function notice(text, error=false){ $('#message').textContent=text; $('#message').className=error?'error':''; }
async function api(path, data){
  const response=await fetch(path,{method:data?'POST':'GET',headers:{'X-Studio-Token':token,'Content-Type':'application/json'},body:data?JSON.stringify(data):undefined});
  const result=await response.json(); if(!response.ok){const error=Error(result.error||`HTTP ${response.status}`);error.status=response.status;throw error;} return result;
}
const mediaUrl = path => `/api/media?project=${encodeURIComponent(current)}&path=${encodeURIComponent(path)}&token=${encodeURIComponent(token)}`;
const image = item => item?.path?`<img loading="lazy" class="preview" ${item.text_method==='font_render'?'style="background:white"':''} src="${esc(mediaUrl(item.path))}" alt="Reference or generated candidate">`:'';
const audio = item => item?.path?`<audio controls preload="metadata" src="${esc(mediaUrl(item.path))}"></audio>`:'';
function button(action,label,target='',extra=''){return `<button data-action="${action}" data-target="${esc(target)}" ${extra}>${label}</button>`;}
async function command(action,target='',extra={}){
  try{
    let r;
    for(let attempt=0;attempt<3;attempt++){
      try{r=await api('/api/command',{project_id:current,revision,action,target,...extra});break;}
      catch(error){if(action!=='add_asset'||error.status!==409||attempt===2)throw error;revision=(await api('/api/project?id='+current)).project.revision;}
    }
    if(action==='add_asset')sessionStorage.removeItem('design-draft-'+current);
    if(action==='create_next_chapter'&&r.project?.id){
      current=r.project.id;globalThis.localStorage?.setItem('studio-project',current);
      submittedJob=null;await projects();await refresh(true);
      notice(`Opened ${r.project.title} with carried references and continuity.`);return;
    }
    submittedJob=r.job?{id:r.job.id,project:current}:null;
    notice(r.jobs?`Queued ${r.jobs.length} keyframes. ${r.skipped.length} skipped: ${Object.entries(r.skipped.reduce((counts,row)=>(counts[row.reason]=(counts[row.reason]||0)+1,counts),{})).map(([reason,count])=>`${count} ${reason}`).join('; ')||'none'}.`:r.job?`Request ${r.job.id.slice(0,8)} accepted. Checking its current status…`:action==='add_asset'?`Added ${extra.kind}: ${extra.name}. Find it under Visual and voice bibles.`:'Saved.'); await refresh(true);
    if(action==='add_asset'){const cards=[...document.querySelectorAll('[data-asset]')];cards.at(-1)?.scrollIntoView({behavior:'smooth',block:'start'});}
  }
  catch(error){submittedJob=null;notice(error.message,true); await refresh(false);}
}
async function projects(){
  const values=await api('/api/projects'); $('#projects').innerHTML='<option value="">Choose a production</option>'+values.map(p=>`<option value="${p.id}">${esc(p.title)}</option>`).join('');
  const previous=globalThis.localStorage?.getItem('studio-project');
  current=current||values.find(p=>p.id===previous)?.id||
    values.find(p=>['running','uncertain','queued'].includes(p.director_status))?.id||
    values.find(p=>p.director_status)?.id||(values.length===1?values[0].id:'');
  $('#projects').value=current;
  if(current)$('#newProject').open=false;
}
// Shot IDs are stable across cuts. A Bible scene can span several numbered shots.
const shotLabel=id=>String(id??'').replace(/^shot_0*(\d+)(?:_ext(\d+))?$/i,
  (_,number,part)=>'Shot '+number+(part?' · Continuation '+part:''));
const shotText=text=>String(text??'').replace(/\bshot_\d+(?:_ext\d+)?\b/gi,shotLabel);
function biblePart(row){
  const guide=row?.scene_bible;
  const saved=(row?.scene_label||guide?.label||'').match(/^Scene (.+?)(?: Extension (\d+))?$/i);
  const number=row?.scene_number??guide?.number??saved?.[1];
  if(number==null)return '';
  const part=Number(row?.extension_index??guide?.extension_index??saved?.[2]??((guide?.part||1)-1))+1;
  const total=Number(row?.scene_parts||guide?.parts||1);
  return 'Bible scene '+number+(total>1||part>1?' · Part '+part+(total>=part?' of '+total:''):'');
}
const sceneHeading=(row,index=0)=>[shotLabel(row.id)||'Shot '+(index+1),biblePart(row)].filter(Boolean).join(' · ');
function adaptationLabels(item){
  const src=shotLabel(item.shot_id)||item.source_label;
  const targets=(item.new_ids?.length?item.new_ids.map(shotLabel):item.new_labels||[]).join(' + ');
  return {src,targets};
}
const verdict=r=>({pass:'Passed',repair:'Needs repair',pending:'Awaiting review',uncertain:'Needs review'}[r.decision]||'Needs review');
function currentDirection(id,plan){
  const story=plan?.story||plan?.summary;
  if(!story)return '';
  return '<div class="scene-meta-tags"><div><b>Current direction · '+esc(sceneHeading({...plan,id}))+'</b>'+
    esc(story)+'</div></div>';
}
function takePlan(session,clip){
  const plan=clip.earlier?{}:session.plans?.[clip.id]||{}, b=clip.blocking||{};
  const route=!clip.earlier&&session.production_bible?.routes?.[clip.id];
  const incoming=!clip.earlier&&clip.id&&Object.entries(session.production_bible?.joins||{}).find(([,join])=>join.next===clip.id);
  const rows=[['Source',biblePart(plan)],['Story',plan.story||plan.summary],['Lyric cue',plan.lyrics],['Beat',plan.beat],['Mood on screen',b.mood],
    ['Camera & angle',b.framing||plan.camera],['Camera movement',b.camera_move],['Screen direction',b.axis],
    ['Look & lighting',b.light||plan.look],['Atmosphere',b.air||plan.atmosphere],
    ['Opening',b.opening||b.entry],['Performance',b.movement],['Midpoint',b.midpoint],['Exit',b.exit||plan.continuity]].filter(([,v])=>v);
  if(incoming){
    const [previous,join]=incoming;
    const edit={continuous:'Continuous movement',same_view:'Same view',match_action:'Cut on action',
      cause_effect:'Cut · cause and effect',visual_echo:'Cut · visual echo',time_jump:'Cut · time jump',
      contrast:'Cut · contrast'}[join.mode]||'';
    rows.push(['From '+esc(shotLabel(previous)),[edit,join.bridge].filter(Boolean).join(' · ')]);
  }
  if(route)rows.push(['Starting mark',route.origin],['Path',route.path],['End mark',route.destination]);
  const flux=clip.flux_profile;
  const alternative=clip.still_profile;
  const selected=alternative||flux;
  if(plan.film_skills?.length)rows.push(['Film skills',plan.film_skills.join(' · ')]);
  if(clip.movement_frames?.length)rows.unshift(['Movement reference','Body and hand positions from frames '+clip.movement_frames.join(', ')+' · faces excluded']);
  if(clip.video_model)rows.unshift(['Video model',clip.video_model]);
  if(clip.pending_tail)rows.unshift(['Video repair','Keep frames 1–'+(clip.pending_tail.start-1)+' · continue at '+clip.pending_tail.start]);
  if(clip.tail_repairs?.length)rows.unshift(['Video continuation',clip.tail_repairs.map(t=>'Kept 1–'+(t.start-1)+' · resumed at '+t.start).join(' / ')]);
  if(clip.evidence_rechecks?.length)rows.unshift(['Evidence rechecked',clip.evidence_rechecks.map(r=>r.subject).join(', ')]);
  if(selected?.style)rows.unshift(['Style preference',selected.style.replaceAll('_',' ')+' · '+selected.selection]);
  if(alternative){
    rows.unshift(['Starting image model',alternative.name]);
    if(alternative.rejections>=2)rows.unshift(['Automatic switch',alternative.rejections+' rejected starting images · '+
        alternative.faults.map(k=>k.replaceAll('_',' ')).join(', ')]);
  }
  if(clip.editing)rows.unshift(['Editing',clip.flux2_touch?'Qwen pending · showing FLUX 2 texture':flux?.texture_pass?'FLUX 2 texture and Qwen pending':'Qwen pending · showing FLUX original']);
  if(clip.flux2_touch)rows.unshift(['FLUX 2 texture',clip.flux2_touch.model]);
  if(clip.edit_notice)rows.unshift(['Image edit',clip.edit_notice]);
  if(clip.qwen_edit)rows.unshift(['Qwen Image Edit',clip.qwen_edit.model]);
  if(clip.repairing)rows.unshift(['Local repair pending',clip.repairing]);
  const selection=clip.opening_selection;
  if(selection)rows.unshift(['Opening selected',selection.options.find(o=>o.sha256===selection.selected)?.label+' of '+selection.options.length+' options']);
  const patch=clip.local_repair;
  const composite=patch?.method==='guided_composite';
  const comparison=patch?.comparison||clip.portrait_comparison;
  if(patch)rows.unshift([composite?'Local composite':patch.method==='portrait_comparison'?'Full-face repair':'SDXL local repair',patch.name+' · '+patch.kind+(patch.portrait?' · portrait guided':'')]);
  if(comparison)rows.unshift(['Portrait comparison',Object.keys(comparison.results).map(key=>key+(comparison.results[key].error?' (unavailable)':'')).join(' / ')+' · '+(comparison.choice?'selected '+comparison.choice:'original retained')]);
  if(clip.repair_history?.length>1)rows.unshift(['Repair sequence',clip.repair_history.map(p=>p.name+' · '+p.kind).join(' → ')]);
  if(flux){
    rows.unshift(['FLUX 3 · '+esc(flux.id),flux.unet_name+' · '+flux.steps+' steps · CFG '+flux.cfg],
      ['Selection',flux.category+' · '+flux.observations+' reviewed examples'+
        (flux.calibration!=null?' · calibrated':'')+(flux.tried?.length?' · tried '+flux.tried.join(', '):'')]);
  }
  if(clip.preserved?.length){
    const names={camera_move:'camera movement',air:'atmosphere',axis:'screen direction',light:'lighting',opening:'opening pose'};
    rows.unshift(['Keep for retake',clip.preserved.map(k=>names[k]||k).join(', ')]);
  }
  const current=clip.earlier?currentDirection(clip.id,session.plans?.[clip.id]):'';
  const repair=clip.tail_repairs?.at(-1);
  const caption=repair?.prompt||clip.caption;
  if(!rows.length&&!caption)return current;
  return current+(current?'<h4>Earlier version</h4>':'')+'<div class="scene-meta-tags">'+rows.map(([label,value])=>'<div><b>'+label+'</b>'+esc(value)+'</div>').join('')+'</div>'+
    (caption?'<details><summary>'+(repair?.prompt?'Continuation prompt from frame '+esc(repair.start):clip.kind==='image'?'Exact image prompt':clip.video_model==='MiniMax H3 Ref2VA'?'Exact H3 prompt':'Exact LTX prompt')+'</summary><pre>'+esc(caption)+'</pre></details>':'')+
    (selection&&clip.opening_options?.length?'<details><summary>Compare opening options</summary><p>'+esc(selection.reason)+'</p>'+
      clip.opening_options.map(o=>'<p><b>'+esc(o.label)+(o.sha256===selection.selected?' · Selected':'')+'</b> '+esc(o.detail)+'</p>'+(o.path?image({path:o.path}):'')).join('')+'</details>':'')+
    (clip.raw_image?'<details><summary>FLUX 3 source before texture pass</summary>'+image({path:clip.raw_image})+'</details>':'')+
    (clip.flux2_touch?'<details><summary>Exact FLUX 2 texture prompt</summary><pre>'+esc(clip.flux2_touch.prompt)+'</pre></details>':'')+
    (clip.qwen_edit?'<details><summary>Exact Qwen edit prompt</summary><pre>'+esc(clip.qwen_edit.prompt)+'</pre></details>':'')+
    (clip.evidence_rechecks?.length?'<details><summary>First and second observations</summary><pre>'+esc(JSON.stringify(clip.evidence_rechecks,null,2))+'</pre></details>':'')+
    (patch?'<details><summary>'+(composite?'Local repair details':'SDXL repair prompt and failed checks')+'</summary><pre>'+esc(patch.prompt+'\n'+Object.values(patch.failed||{}).join('\n'))+'</pre></details>':'');
}
function showBibleAddendum(book){
  const panel=$('#bibleAddendum');
  if(!panel)return;
  const routes=Object.entries(book?.routes||{}).sort(([a],[b])=>a.localeCompare(b));
  const links=Object.values(book?.performers||{});
  const joins=Object.entries(book?.joins||{});
  panel.hidden=!routes.length&&!links.length&&!joins.length;
  if(panel.hidden)return;
  const version=JSON.stringify(book);
  if(panel.lastVersion===version)return;
  panel.lastVersion=version;
  const roles=links.map(r=>'<p><b>'+esc(r.name)+'</b> · '+esc(r.performer)+'<br>'+esc(r.direction)+'</p>').join('');
  const cards=Object.entries(book.sets||{}).map(([key,set])=>{
    const entries=Object.values(book.discoveries||{}).filter(d=>d.location===key);
    const extra=entries.map(d=>'<p><b>'+esc(d.name)+'</b> · '+esc(d.kind)+' · '+esc(shotLabel(d.source))+'<br>'+esc(d.detail)+'</p>').join('');
    const marks=routes.filter(([,r])=>r.location===key).map(([id,r])=>
      '<p><b>'+esc(shotLabel(id))+'</b><br>'+esc(r.origin)+' → '+esc(r.path)+' → '+esc(r.destination)+'</p>').join('');
    return '<details><summary>'+esc(set.name)+'</summary><p>'+esc(set.layout)+'</p>'+extra+marks+'</details>';
  });
  const edit=joins.length?'<details><summary>Film edit · '+joins.length+' transitions</summary>'+joins.map(([id,j])=>
    '<p><b>'+esc(shotLabel(id))+' → '+esc(shotLabel(j.next))+'</b> · '+esc(j.mode.replaceAll('_',' '))+'<br>'+esc(j.why)+'<br>'+esc(j.bridge)+'</p>').join('')+'</details>':'';
  $('#bibleNotes').innerHTML='<p class="muted">Direction for this cut only. Published Bible entries stay unchanged.</p>'+roles+edit+cards.join('');
}
function showPlanAdaptations(items){
  const panel=$('#planAdaptations'), body=$('#planAdaptationsBody');
  if(!panel||!body)return;
  const list=Array.isArray(items)?items:[];
  panel.hidden=!list.length;
  if(!list.length)return;
  const version=JSON.stringify(list);
  if(panel.lastVersion===version)return;
  panel.lastVersion=version;
  body.innerHTML=list.map(item=>{
    const {src,targets}=adaptationLabels(item);
    const action=item.kind==='split'
      ?`Split ${src} → ${targets}${item.durations?` (${item.durations.map(d=>d+'s').join(' + ')})`:''}`
      :`Enriched prompt for ${src}`;
    return `<p><b>${esc(action)}</b>${item.failed_checks?.length?` · <small>${esc(item.failed_checks.join(', '))}</small>`:''}<br>${esc(item.diagnosis||item.reason)}</p>`;
  }).join('');
}
let screeningView;
function takeMatches(row,plan,query){
  const q=query.trim().toLowerCase();
  if(!q)return true;
  const shot=q.match(/^(?:shot[ _-]*)?(\d+)$/);
  if(shot)return Number(row.id.match(/^shot_(\d+)/i)?.[1])===Number(shot[1]);
  const scene=q.match(/^(?:bible )?scene\s*(\d+)$/);
  if(scene)return Number(plan.scene_number)===Number(scene[1]);
  const text=[row.id,shotLabel(row.id),biblePart(plan),'take '+row.attempt,
    plan.story,plan.summary,plan.lyrics,plan.beat,row.blocking?.opening,row.evidence].join(' ').toLowerCase();
  return text.includes(q);
}
function takeResults(rows,plans,view){
  const results=rows.filter(r=>(view.media==='all'||r.kind===view.media)&&
    (r.earlier?view.status==='earlier':view.status==='all'||r.decision===view.status)&&
    takeMatches(r,plans?.[r.id]||{},view.query));
  if(view.sort==='latest')return results;
  const direction=view.sort==='desc'?-1:1;
  return results.sort((a,b)=>{
    const parts=id=>id.match(/^shot_(\d+)(?:_ext(\d+))?$/i);
    const x=parts(a.id),y=parts(b.id);
    if(!x||!y)return direction*a.id.localeCompare(b.id,undefined,{numeric:true});
    // Keep each base shot and its continuations together in story order.
    return direction*(Number(x[1])-Number(y[1]))||Number(x[2]||0)-Number(y[2]||0);
  });
}
function showOpeningPreview(session){
  const box=$('#openingPreview'), item=session.production_bible?.opening_preview;
  if(!box)return;
  box.hidden=!item?.path;
  const draft=session.production_bible?.opening_study;
  const signature=item?.signature+(draft?.sha256||'');
  if(!item?.path||box.signature===signature)return;
  box.signature=signature;
  box.innerHTML=`<summary>Opening &amp; credits · ${esc(item.duration)} s</summary>
    <div class="screeningGrid"><video controls playsinline preload="metadata" src="${esc(mediaUrl(item.path))}"></video>
    <div><h3>Jump to a cue</h3>${[{start:0,text:'Opening'},...item.cues].map(c=>
    `<p><button type="button" data-cue="${Number(c.start)}">${Number(c.start).toFixed(2)} s · ${esc(c.text)}</button></p>`).join('')}
    <a download="opening.mp4" href="${esc(mediaUrl(item.path))}">Download opening</a></div></div>`;
  if(draft?.path)box.insertAdjacentHTML('beforeend','<h3>Opening study · '+esc(draft.label)+'</h3><video controls playsinline preload="metadata" src="'+esc(mediaUrl(draft.path))+'"></video>');
  box.onclick=e=>{
    const mark=e.target.closest('[data-cue]');
    if(!mark)return;
    const player=box.querySelector('video');
    player.currentTime=Number(mark.dataset.cue);
    player.play().catch(()=>notice('Use the player controls to start playback.',true));
  };
}
function showCastViews(session,assets){
  const box=$('#castViews');
  if(!box)return;
  const views=session.portrait_views||{};
  const trials=session.profile_comparisons||{};
  const signature=JSON.stringify([views,trials,Object.keys(views).map(id=>assets?.[id]?.approved?.version)]);
  if(box.signature===signature)return;
  box.signature=signature;
  const cards=Object.entries(views).map(([id,pair])=>{
    const actor=assets?.[id];
    const master=actor?.approved?.images?.find(r=>r.sha256===pair.profile?.source);
    if(!master)return '';
    const photos=[['Approved portrait',master],['Side profile',pair.profile],['Three-quarter',pair.three_quarter]];
    const row=photos.filter(([,v])=>v?.path&&(v===master||v.source===master.sha256)).map(([label,v])=>{
      const status=v===master?'':v.status==='verified'?' · Checked':v.status==='withdrawn'?' · Withdrawn':' · Excluded from guidance';
      return '<figure><a target="_blank" rel="noopener" href="'+esc(mediaUrl(v.path))+'">'+image(v)+'</a><figcaption>'+label+status+'</figcaption></figure>';
    }).join('');
    const report=trials[id];
    const comparison=report?.source===master.sha256?report.cards.map(card=>{
      const notes=card.grades.map(({passed,mark},i)=>{
        const reasons=[mark.framing_issue,mark.direction,mark.pose,mark.outline,mark.framing?.visible_eyes?'eyes visible · '+mark.framing.visible_eyes:'',mark.anatomy,mark.likeness]
          .filter(Boolean).join(' · ').replaceAll('_',' ');
        const observations=['lower_face','midface','brow'].map(k=>mark[k]?.observation).filter(Boolean).join(' ');
        return '<details><summary>Reviewer '+(i+1)+(passed?' · Passed':' · Excluded')+'</summary><p>'+
          esc(reasons)+'</p><p>'+esc(observations)+'</p></details>';
      }).join('');
      return '<figure><a target="_blank" rel="noopener" href="'+esc(mediaUrl(card.path))+'">'+image(card)+'</a><figcaption>'+
        esc(card.label.replaceAll('_',' '))+(card.selected?' · Selected':' · Unused')+'</figcaption>'+notes+'</figure>';
    }).join(''):'';
    return '<h4>'+esc(actor.name||id)+'</h4><div class="row">'+row+'</div>'+
      (comparison?'<details><summary>Compare side profiles</summary><div class="row">'+comparison+'</div></details>':'');
  }).join('');
  box.hidden=!cards;
  box.innerHTML=cards?'<details><summary>Cast portraits · side and three-quarter views</summary>'+
    '<p>Checked views help compare faces at an angle. The approved portrait remains the identity reference.</p>'+cards+'</details>':'';
}
function showPortraitTrials(session){
  const box=$('#portraitTrials');
  if(!box)return;
  const trials=session.production_bible?.portrait_trials||{}, signature=JSON.stringify(trials);
  if(box.signature===signature)return;
  box.signature=signature;
  box.hidden=!Object.keys(trials).length;
  box.innerHTML=Object.entries(trials).map(([shot,trial])=>{
    const decision=trial.choice?'Director preference · '+trial.choice:'No checkpoint cleared the full cast';
    const stills=Object.entries(trial.results).sort().map(([tag,item])=>
      `<div><b>Asian Realism ${esc(tag)}</b><a href="${esc(mediaUrl(item.path))}" target="_blank" rel="noopener">${image(item)}</a></div>`).join('');
    const actors=trial.actors.map(actor=>
      `<details><summary>${esc(actor.name)} · ${actor.preferred?'Closer · '+esc(actor.preferred):'No agreed preference'} · Convincing to both reviewers · ${esc(actor.convincing.join(', ')||'neither')}</summary>`+
      actor.reviews.map(vote=>`<b>${esc(vote.reviewer)} · ${esc(vote.closer||'No preference')}</b>`+Object.entries(vote.ratings).sort().map(([tag,r])=>{
        const detail=r.evidence.replace(/([.!?。])[^.!?。]+$/u,'$1');
        return `<p>${esc(tag)} · ${esc(r.likeness)} · ${esc(r.quality)}<br>${esc(detail)}</p>`;
      }).join('')).join('')+'</details>').join('');
    return `<details><summary>${esc(shotLabel(shot))} · Portrait comparison · ${esc(decision)}</summary>
      <p class="muted">Same layout, seed ${Number(trial.seed)} and portrait masks. The reviewers saw the faces in opposite orders. Take approval is separate.</p>
      <div class="screeningGrid">${stills}</div>${actors}</details>`;
  }).join('');
}
function showScreening(p){
  const session=p.screening, panel=$('#screening');
  if(!session||!panel)return;
  showOpeningPreview(session);
  showPortraitTrials(session);
  showCastViews(session,p.assets);
  showBibleAddendum(session.production_bible);
  showPlanAdaptations(session.plan_adaptations);
  const interrupted=['failed','uncertain'].includes(session.status);
  const stage=session.status==='completed'?(p.director?.issue?.replacement?'Replacement ready for review':p.director?.issue?'Director needs your input':'Cut finished'):
    session.progress?.stage||'Preparing the cut';
  const status=p.paused?'Paused':interrupted?'Interrupted':session.status==='completed'?'Your review':session.status==='queued'?'Queued':'In progress';
  const total=session.total||session.progress?.total_shots;
  const count=total?`${session.passed??session.progress?.completed_shots??0} / ${total} shots passed`:'';
  const banner=`<div class="row"><strong>${status}</strong>
    <span>${esc(shotText(stage).replace(/take (\d+)\/(\d+)/,'take $1 of $2'))}</span>
    <span class="pill">${count}</span>${session.saved?'<span class="muted">Checkpoint saved</span>':''}</div>
    ${session.sequence?`<p>Shots ${session.sequence.first}–${session.sequence.last} · In sequence · ${esc(shotLabel(session.sequence.active))}</p>`:''}
    ${session.batch?.length?'<p class="muted">'+session.batch.map(t=>esc(shotLabel(t.id)+(t.repair?' repair':'')+' · '+t.phase)).join(' &nbsp; / &nbsp; ')+'</p>':''}
    ${Object.entries(session.face_flags||{}).map(([id,reason])=>'<details><summary>'+esc(shotLabel(id))+' · Check opening face · clip retained</summary>'+esc(reason)+'</details>').join('')}
    ${session.deferred?.length?'<p>'+esc(session.deferred.map(shotLabel).join(', '))+' · '+(session.status==='running'&&!session.sequence?'Set aside for repair. Independent scenes can continue.':'Still needs repair.')+'</p>':''}
    ${!p.paused&&session.status==='running'&&['repair','uncertain'].includes(session.clips.filter(r=>!r.earlier).at(-1)?.decision)?'<p>Director is handling the rejected take. No action needed.</p>':''}
    ${interrupted?`<p>${esc(session.error?.startsWith('Submission has no queue')?'ComfyUI lost this render. Studio will check for an existing result before retrying the same take.':session.error)}</p>
      ${button('resume_director','Resume saved take',session.id,'class="primary"')}` : ''}`;
  if(panel.lastBanner!==banner){$('#screeningStatus').innerHTML=banner;panel.lastBanner=banner;}
  const scope=JSON.stringify([p.id,session.id]);
  if(screeningView?.scope!==scope)screeningView={scope,query:'',sort:'asc',media:'all',status:'all'};
  const view=screeningView;
  const key=JSON.stringify([scope,session.clips,session.images,session.still,session.target,session.status,session.plans,session.blocking,session.production_bible]);
  if(panel.clipKey===key)return;
  panel.clipKey=key;
  const images=session.images??(session.still?[{id:session.target,path:session.still,decision:'pending',
    blocking:session.blocking,references:session.references}]:[]);
  const rows=[...session.clips.map(r=>({...r,kind:'video'})),...images.map(r=>({...r,kind:'image'}))]
    .map((r,i)=>({...r,order:r.order??i})).sort((a,b)=>b.order-a.order);
  const player=$('#screeningPlayer'), select=$('#screeningSelect');
  const controls={query:$('#takeSearch'),sort:$('#takeSort'),media:$('#takeMedia'),status:$('#takeStatus')};
  const preview=$('#takePreview'), latest=$('#screeningLatest');
  function displayPlan(clip){
    const plan=$('#takePlan'), body=$('#takePlanBody');
    const content=takePlan(session,clip);
    plan.hidden=!content;
    const seconds=clip.earlier?null:Math.round(session.plans?.[clip.id]?.duration*100)/100;
    $('#takePlanTitle').textContent='Shooting plan · '+shotLabel(clip.id)+(seconds?' · '+seconds+'s':'');
    if(body.lastContent!==content){body.innerHTML=content;body.lastContent=content;}
  }
  const running=session.status==='running';
  const label=(r,compact=false)=>{
    const plan=session.plans?.[r.id];
    const source=!compact&&!r.earlier&&plan?.scene_parts>1?' · '+biblePart(plan):'';
    const name=r.kind==='image'?'Starting image'+(r.attempt?' '+r.attempt:''):'Take '+r.attempt;
    const decision=r.decision==='repair'&&compact?'Rejected':running&&r.decision==='repair'?'Rejected by director':verdict(r);
    return `${shotLabel(r.id)}${source} · ${name} · ${r.earlier?'Earlier version':decision}`;
  };
  const identity=r=>JSON.stringify([r.id,r.kind,r.attempt,r.path]);
  let clips,newest;
  function choose(i){
    const r=clips[i];
    if(!r)return;
    view.selected=identity(r);
    select.value=String(i);
    $('#screeningTitle').textContent=label(r);
    displayPlan(r);
    $('#screeningEvidence').textContent=r.evidence||'Waiting for the director’s quality check.';
    const panel=$('#screeningPanel');
    if(panel){
      panel.hidden=!r.panel?.length;
      panel.innerHTML=panel.hidden?'':'<summary>Second opinion</summary>'+r.panel.map(report=>
        `<h4>${esc(report.scope)} · ${esc(report.decision)}</h4>`+report.rounds.map(turn=>
          `<p><b>${esc(turn.model)} · ${esc(turn.role)} · ${esc(turn.verdict)}</b><br>${esc(turn.evidence)}</p>`).join('')+
          `<p>${esc(report.reason)} ${esc(report.repair)}</p>`).join('');
    }
    $('#screeningCorrection').textContent=r.decision==='pass'?'':r.applied_correction||r.correction||'';
    const refs=[...(r.references||[])];
    if(r.ending_image)refs.push({path:r.ending_image,name:'Ending image',role:'camera target'});
    const refPanel=$('#screeningReferences');
    if(refPanel)refPanel.innerHTML=referencePanel(refs);
    latest.hidden=i===newest;
    preview.hidden=!(r.starting_image||r.original_image);
    if(panel.path!==r.path){
      player.innerHTML=r.kind==='image'?image(r):`<video controls playsinline preload="metadata" src="${esc(mediaUrl(r.path))}"></video>`;
      panel.path=r.path;
      panel.preview=false;
    }
    function showGuide(show){
      if(r.kind==='image'&&r.original_image){
        player.innerHTML=image({path:show?r.original_image:r.path});
        panel.preview=show;
        preview.textContent=r.local_repair?(show?(r.local_repair.method==='portrait_comparison'?'Back to full-face repair':r.local_repair.method==='guided_composite'?'Back to local repair':'Back to SDXL repair'):'Compare before repair'):
          show?'Back to Qwen edit':r.flux2_touch?'Compare FLUX 2 texture':'Compare FLUX original';
        return;
      }
      const video=player.querySelector('video');
      if(video){
        if(show)video.pause();
        video.hidden=show;
        let still=player.querySelector('img');
        if(show&&!still){
          player.insertAdjacentHTML('beforeend',image({path:r.starting_image}));
          still=player.querySelector('img');
        }
        if(still)still.hidden=!show;
      }
      panel.preview=show;
      preview.textContent=show?'Back to video':'Preview starting image';
    }
    showGuide(!!(panel.preview&&(r.starting_image||r.original_image)));
    preview.onclick=()=>showGuide(!panel.preview);
  }
  function renderList(){
    clips=takeResults(rows,session.plans,view);
    $('#takeFilters').hidden=!rows.length&&!Object.keys(session.plans||{}).length;
    $('#screeningTools').hidden=!clips.length;
    $('#takeCount').textContent=clips.length+' of '+rows.length;
    if(!clips.length){
      select.innerHTML='';
      const matches=view.query.trim()?Object.entries(session.plans||{}).filter(([id,plan])=>
        takeMatches({id},plan,view.query)):[];
      const direction=matches.length===1?currentDirection(...matches[0]):'';
      const message=rows.length?'No matches. Change the filters or select Earlier versions under Review.':
        'The first starting image or video will appear here.';
      player.innerHTML=direction+'<p class="muted">'+message+'</p>';
      panel.path=null;
      return;
    }
    newest=clips.reduce((best,r,i)=>r.order>clips[best].order?i:best,0);
    select.innerHTML=clips.map((r,i)=>`<option value="${i}">${esc(label(r,true))}${i===newest?' · Latest':''}</option>`).join('');
    const previous=clips.findIndex(r=>identity(r)===view.selected);
    const playing=player.querySelector('video');
    const passed=clips.reduce((best,r,i)=>!r.earlier&&r.kind==='video'&&r.decision==='pass'&&
      (best<0||r.order>clips[best].order)?i:best,-1);
    const preferred=running&&!view.pinned&&passed>=0&&['repair','uncertain'].includes(clips[newest].decision)?passed:newest;
    choose(previous>=0&&(view.pinned||panel.preview||(playing&&!playing.paused&&!playing.ended))?previous:preferred);
  }
  for(const [field,control] of Object.entries(controls)){
    control.value=view[field];
    control[field==='query'?'oninput':'onchange']=()=>{
      view[field]=control.value;
      view.pinned=true;
      renderList();
    };
  }
  $('#takeClear').onclick=()=>{
    for(const field of ['query','media','status'])controls[field].value=view[field]=field==='query'?'':'all';
    renderList();
  };
  select.onchange=()=>{view.pinned=true;choose(Number(select.value));};
  latest.onclick=()=>{view.pinned=false;choose(newest);};
  renderList();
}
function modelPicker(family){
  return `<div class="row"><select data-model aria-label="Replacement model"><option value="">Keep current model</option></select>
    <button type="button" data-models="${esc(family)}">Find installed models</button><span class="muted" data-model-status></span></div>`;
}
function referencePanel(refs){
  return '<b>Keyframe references</b>'+ (refs.length?refs.map(ref=>
    `<figure>${image(ref)}<figcaption>${esc(ref.name)} · ${esc((ref.role||'reference').replaceAll('_',' '))}</figcaption></figure>`).join(''):'<p>No reference record for this guide.</p>');
}
function musicSequence(rows){
  const time=s=>{const cs=Math.round(s*100);return Math.floor(cs/6000)+':'+((cs%6000)/100).toFixed(2).padStart(5,'0');};
  const groups=[];
  for(const r of rows){
    const g=r.scene_bible;
    if(g.part===1)groups.push({g,start:r.start,lyrics:new Map(),sections:new Set(),actions:[]});
    const group=groups[groups.length-1];
    if(!group)return '';
    group.end=r.start+r.duration;
    group.actions.push(shotLabel(r.id));
    for(const name of r.song_sections||[])group.sections.add(name);
    for(const [i,line] of (r.lyric_ids||[]).entries())group.lyrics.set(line,(r.lyric_text||'').split(' / ')[i]||'');
  }
  const last=groups[groups.length-1];
  return `<div class="sequenceSummary"><h3>Music sequence ready</h3>
    <p>${groups.length} scenes · ${rows.length} clips · ${time(last.end)} total. Longer scenes continue across clips.</p>
    <p>Final scene · <b>${esc(last.g.name)}</b> · ${time(last.start)}–${time(last.end)}</p>
    <p>${esc(last.g.direction.motion)}</p>
    <details><summary>View scenes, lyrics and timing</summary>
    <div class="sequenceList">${groups.map(({g,start,end,sections,lyrics,actions})=>`<article>
      <div><b>Scene ${esc(g.number)} · ${esc(g.name)}</b><br><small>${time(start)}–${time(end)} · ${esc(actions.join(' → '))}</small></div>
      <div>${esc(g.direction.motion)}<br><small>${esc([...sections].join(' · '))}</small></div>
      <div>${esc([...lyrics.values()].join(' / ')||'Instrumental')}</div></article>`).join('')}</div></details>
    <p>Direct and render full film uses this sequence. Individual clip approval is optional in director mode.</p></div>`;
}
function softwareCreditFields(prefix,cut){
  const choices={auto:'Automatic',en:'English',zh:'简体中文','zh-hant':'繁體中文',ja:'日本語',ko:'한국어',ms:'Bahasa Melayu',id:'Bahasa Indonesia',fr:'Français',es:'Español',pt:'Português',de:'Deutsch'};
  const options=Object.entries(choices).map(([code,label])=>`<option value="${code}" ${cut?.credit_language===code?'selected':''}>${label}</option>`).join('');
  return `<div class="row"><span>Creative Studio · Software by Zen CHAN · Included in every export</span>
    <label>Credit language<select id="${prefix}CreditLanguage">${options}</select></label></div>`;
}

function trainingOptions(p,a){
  const review=p.study_reviews?.[a.id];
  const report=review?.version===a.approved?.version?review:null;
  const studies=studyImages(a);
  const masters=studies.some(v=>v.alternate_design)?[]:(a.approved?.images||[]).filter(v=>v.role!=='design_sheet');
  const training=a.lora_training||{};
  const minimum=a.kind==='character'?5:4;
  const seen=new Set(),angles=new Set(),options=[];
  for(const ref of [...masters,...studies]){
    if(seen.has(ref.sha256))continue;
    seen.add(ref.sha256);
    const draft=studies.includes(ref);
    const generated=draft&&!!ref.angle;
    const code=(draft?'D':'M')+((draft?studies:masters).indexOf(ref)+1);
    const item=report?.views?.[ref.sha256];
    const excluded=ref.excluded||item?.excluded;
    const saved=training.images?.find(v=>v.sha256===ref.sha256);
    const selected=!excluded&&(Array.isArray(training.images)?!!saved:generated);
    const angle=(ref.look||'base')+' '+ref.angle;
    const coverage=generated&&(!ref.look||ref.look==='body')&&!angles.has(angle);
    if(!excluded&&generated)angles.add(angle);
    const suggested=!excluded&&(report?!!item?.recommended:coverage);
    const reason=item?.reason||ref.screening_note||(coverage?'Adds angle coverage. Check visually against the original.':'');
    options.push({ref,code,generated,selected,suggested,excluded,saved,reason,screened:!!item});
  }
  const recommended=options.filter(v=>v.suggested).length;
  return {options,minimum,recommended,eligible:options.filter(v=>!v.excluded).length,
    title:report?.label||a.name,note:report?.note||'',screened:!!report};
}
function selectionText(count,minimum){
  return count+' selected · '+minimum+' minimum · '+(count<minimum?(minimum-count)+' more needed':count>100?'Maximum 100':'Check captions and confirm below');
}
function studyPanel(id){
  return [...document.querySelectorAll('[data-study-panel]')].find(el=>el.dataset.studyPanel===id);
}
function syncGallery(panel){
  const id=panel.dataset.studyPanel;
  const boxes=new Map([...panel.querySelectorAll('[data-training-selected]')].map(box=>[box.dataset.hash,box]));
  for(const input of document.querySelectorAll('[data-gallery-pick]')){
    if(input.dataset.galleryPick!==id)continue;
    const box=boxes.get(input.dataset.hash);
    input.checked=!!box?.checked;
    input.disabled=!box||box.disabled;
  }
  const selected=[...boxes.values()].filter(box=>box.checked).length;
  for(const counter of document.querySelectorAll('[data-gallery-count]')){
    if(counter.dataset.galleryCount===id)counter.textContent=selected+' selected';
  }
}
function datasetFields(panel){
  const value=name=>panel.querySelector('[data-train="'+name+'"]').value;
  const images=[...panel.querySelectorAll('[data-training-image]')]
    .filter(row=>row.querySelector('[data-training-selected]:checked:not(:disabled)'))
    .map(row=>({path:row.dataset.trainingImage,reviewed:true,caption:row.querySelector('[data-training-caption]').value.trim()}));
  return {family:value('family'),trigger:value('trigger').trim(),steps:Number(value('steps')),
    rank:Number(value('rank')),resolution:Number(value('resolution')),reviewed_dataset:true,images};
}
// One GPU worker consumes the persisted job queue in creation order. Browser
// controls only submit or withdraw waiting jobs, never terminate a running one.
let trainingJobs=[],trainingBusy=false;
function savedTargets(p,jobs){
  const active=new Set(jobs.filter(j=>['queued','running','uncertain'].includes(j.status)).map(j=>j.payload.target));
  return (p.preparation||[]).filter(it=>it.stage==='train'&&!active.has(it.id)&&
    p.assets[it.id]?.lora_training?.dataset_reviewed);
}
function studioMode(){
  return globalThis.localStorage?.getItem('studio-workflow')||renderedProject?.workflow_mode||'advanced';
}
function showMode(){
  const mode=studioMode();
  if(document.body)document.body.dataset.workflow=mode;
  for(const btn of document.querySelectorAll('#studioModes [data-mode]')){
    btn.setAttribute('aria-pressed',String(btn.dataset.mode===mode));
    btn.disabled=trainingBusy;
  }
  const create=$('#create [type=submit]');
  if(create)create.textContent=mode==='simple'?'Create & prepare video':'Create production';
}
function guide(p){
  const needs=(p.preparation||[]).filter(it=>it.stage!=='ready');
  const focus=needs.find(it=>it.stage==='publish'||it.stage==='voice')||needs.find(it=>it.stage==='review')||needs[0];
  const step=(name,note,control)=>'<section class="simple-only"><h3>'+esc(name)+'</h3><p>'+esc(note)+'</p>'+control+'</section>';
  const go=(label,area,id='')=>'<button type="button" class="primary" data-guide="'+area+'" data-subject="'+esc(id)+'">'+esc(label)+'</button>';
  if(p.director?.current&&p.director.film)return step('Review your video','Watch the current cut, request a change or download the finished film.',go('Watch video','film'));
  if(p.paused)return step('Paused','Resume the production to continue.',button('pause','Resume production','','data-paused="false"'));
  if(p.mode==='music'&&(!p.music.prepared||p.music.lyrics_applicable&&!p.music.alignment?.approved))
    return step('Soundtrack','Prepare your song and confirm lyric timing.',go('Review soundtrack','music'));
  if(focus?.stage==='publish'||focus?.stage==='voice')
    return step('Cast and locations','Check the draft for '+focus.name+'. Studio uses supplied pictures and generates missing designs.',go('Review '+focus.name,'design',focus.id));
  if(p.preparation_required&&focus){
    const label=['evaluate','publish_lora'].includes(focus.stage)?'Check trained references':focus.stage==='review'?'Review suggested views':'Prepare your references';
    return step(label,needs.length+' sets left before filming. Studio keeps the story and camera work together.',go('Review '+focus.name,focus.stage==='review'?'gallery':'design',focus.id));
  }
  if(!Object.keys(p.assets).length||Object.values(p.assets).some(a=>!a.approved)||(p.questions||[]).some(q=>!p.answers[q.id]))
    return step('Prepare your story',p.waiting||'Add your references or let Studio draft the cast and locations.',go('Review story and designs','library'));
  if(p.director?.current&&p.director.issue)return step('Director needs a decision',p.director.issue.reason,go('Review the cut','film'));
  if(p.screening&&p.screening.status==='running')return step('Making your video','Follow progress and watch the latest take.',go('Watch progress','film'));
  return step('Make your video','Studio will plan shots, film the sequence and assemble a cut for you to watch.',button('direct','Make video','','class="primary"'));
}
function openSection(el){
  if(!el)return;
  for(let node=el;node;node=node.parentElement)if(node.tagName==='DETAILS')node.open=true;
  el.scrollIntoView({block:'start'});
}
function queuePanel(){
  return '<section class="training-queue"><h3>Preparation &amp; LoRA training queue</h3>'+
    '<p data-shadow-ready></p><p data-queue-count></p><p data-queue-state role="status"></p>'+
    '<button type="button" data-hold-training hidden>Return waiting sets to review</button>'+
    '<p data-mode-info></p><div class="row"><select aria-label="Reviewed dataset" data-ready-sets></select><button type="button" data-start-set>Start now</button><button type="button" data-train-saved>Queue all reviewed sets</button> <a href="#jobs">View queue and logs</a></div><small>Start now adds one set to the next available queue slot. The current run continues.</small></section>';
}
function showTrainingQueue(){
  const p=renderedProject;
  if(!p)return;
  const simple=studioMode()==='simple';
  const pending=trainingJobs.filter(j=>j.kind==='train_lora'&&j.status==='queued');
  const running=trainingJobs.find(j=>j.kind==='train_lora'&&j.status==='running');
  const free=savedTargets(p,trainingJobs);
  for(const bar of document.querySelectorAll('.training-queue')){
    bar.querySelector('[data-shadow-ready]').textContent=(p.preparation||[]).filter(item=>item.fixed_shadow).map(item=>item.name+' · Approved shadow · Uses the saved outline without a LoRA').join(' · ');
    const summary=[running?'Training '+p.assets[running.payload.target]?.name:'No current training',pending.length+' waiting'];
    if(running?.progress)summary.push(running.progress.completed_steps+' / '+running.progress.total_steps+' steps');
    if(p.paused)summary.push('Project paused');
    const review=(p.preparation||[]).filter(it=>it.stage==='review').map(it=>it.name);
    if(review.length)summary.push('Needs review · '+review.join(', '));
    if(free.length)summary.push('Ready to queue · '+free.map(it=>it.name).join(', '));
    bar.querySelector('[data-queue-count]').textContent=summary.join(' · ');
    const start=bar.querySelector('[data-train-saved]');
    start.disabled=trainingBusy||!p.trainer_status?.ready||p.paused||!free.length;
    start.textContent='Queue all reviewed sets ('+free.length+')';
    const one=bar.querySelector('[data-start-set]');
    const choices=bar.querySelector('[data-ready-sets]');
    const options=free.map(it=>'<option value="'+esc(it.id)+'">'+esc(it.name)+'</option>').join('');
    if(choices.dataset.options!==options){
      const selected=choices.value;
      choices.innerHTML=options;
      choices.dataset.options=options;
      if(free.some(it=>it.id===selected))choices.value=selected;
    }
    one.disabled=choices.disabled=start.disabled;
    const hold=bar.querySelector('[data-hold-training]');
    hold.hidden=!pending.length;
    hold.disabled=trainingBusy;
    hold.textContent='Return '+pending.length+' waiting sets to review';
    bar.querySelector('[data-mode-info]').textContent=(simple?
      'Simple · Prepare designs from references or the story, then generate missing views. Confirming a dataset also queues training. ':
      'Advanced · Review designs, save datasets, train and evaluate separately. ')+
      (pending.length?'Switching modes keeps queued jobs. Return waiting sets to review only to remove them from the queue. ':'')+
      'Jobs run one at a time. Review evaluation images before publishing.';
  }
  for(const b of document.querySelectorAll('[data-action="save_lora_dataset"]')){
    b.textContent=simple?'Confirm review, save & train':'Confirm review & save dataset · 确认并保存';
  }
}
function reportQueue(message){
  notice(message);
  for(const el of document.querySelectorAll('[data-queue-state],[data-gallery-status]'))el.textContent=message;
}
async function trainingSequence(targets,withdraw=false,expected=revision){
  if(trainingBusy||!targets.length)return;
  const id=current;
  let count=0,problem='';
  trainingBusy=true;
  showTrainingQueue();
  try{
    for(const target of targets){
      if(id!==current)break;
      reportQueue((withdraw?'Returning to review · ':'Queuing · ')+(count+1)+' / '+targets.length);
      await api('/api/command',{project_id:id,revision:expected,action:withdraw?'cancel_job':'train_lora',target});
      count++;
    }
  }catch(error){problem=' · '+error.message;}
  finally{
    trainingBusy=false;
    if(current===id){
      await refresh(false);
      reportQueue((withdraw?'Returned to review · ':'Training jobs submitted · ')+count+' / '+targets.length+problem);
    }
  }
}
async function setStudioMode(mode){
  if(trainingBusy)return;
  if(!current||!renderedProject||$('#newProject').open){
    globalThis.localStorage.setItem('studio-workflow',mode);
    showMode();
    showTrainingQueue();
    showBatch();
    return;
  }
  const id=current;
  trainingBusy=true;
  showTrainingQueue();
  try{
    const {project}=await api('/api/command',{project_id:id,revision,action:'autobuild',enabled:mode==='simple',workflow_mode:mode});
    globalThis.localStorage.setItem('studio-workflow',mode);
    if(current!==id)return;
    // This changes scheduling only. Keep unsaved captions and selections on screen.
    revision=lastDrawn=project.revision;
    Object.assign(renderedProject,{workflow_mode:mode,autobuild:project.autobuild,revision});
  }catch(error){reportQueue(error.message);}
  finally{trainingBusy=false;showMode();showTrainingQueue();showBatch();}
}
async function queueSaved(){
  const ready=savedTargets(renderedProject,trainingJobs);
  const ids=ready.filter(it=>!studyPanel(it.id)?.querySelector('[data-action="train_lora"]')?.disabled).map(it=>it.id);
  if(ids.length!==ready.length)return reportQueue('Save or discard pending review changes before starting the queue.');
  return trainingSequence(ids);
}
function galleryBatch(){
  const ready=[],held=[],saved=[];
  for(const input of document.querySelectorAll('[data-batch-set]')){
    const id=input.dataset.batchSet;
    const panel=studyPanel(id),asset=renderedProject.assets[id];
    if(asset.lora_training?.dataset_reviewed){saved.push(asset.name);continue;}
    const count=panel.querySelectorAll('[data-training-selected]:checked:not(:disabled)').length;
    const min=Number(panel.querySelector('[data-training-count]').dataset.minimum);
    if(!input.checked||count<min||count>100){
      held.push(asset.name+(input.checked?' ('+count+'/'+min+')':''));
      continue;
    }
    ready.push({id,panel,name:asset.name,count});
  }
  return {ready,held,saved};
}
function showBatch(){
  const {ready,held,saved}=galleryBatch();
  for(const bar of document.querySelectorAll('.gallery-actions')){
    const submit=bar.querySelector('[data-save-gallery]');
    submit.disabled=!ready.length;
    const simple=studioMode()==='simple';
    submit.textContent=simple?'Confirm, save & train selected sets ('+ready.length+')':'Confirm & save selected sets ('+ready.length+') · 批量确认并保存';
    bar.querySelector('[data-batch-summary]').textContent=[
      ready.length?'Save after review · '+ready.map(r=>r.name+' ('+r.count+')').join(', '):'No new sets meet the minimum.',
      held.length?'Skipped · '+held.join(', '):'',
      saved.length?saved.length+' already saved. Edit individually to change.':''
    ].filter(Boolean).join(' · ');
  }
}
async function saveGallery(single=null){
  const ready=single?[{id:single.dataset.studyPanel,panel:single}]:galleryBatch().ready;
  const simple=studioMode()==='simple';
  if(!ready.length)return;
  const datasets=ready.map(({id,panel})=>({target:id,...datasetFields(panel)}));
  for(const b of document.querySelectorAll('[data-save-gallery]'))b.disabled=true;
  const requestProject=current;
  try{
    const saved=await api('/api/command',{project_id:current,revision,...(single?
      {action:'save_lora_dataset',...datasets[0]}:{action:'save_lora_datasets',datasets})});
    if(current!==requestProject)return;
    await refresh(true);
    if(current!==requestProject)return;
    if(simple&&studioMode()==='simple'&&!trainingBusy)return trainingSequence(datasets.map(row=>row.target),false,saved.project.revision);
    const message=datasets.length+' reviewed datasets saved. Training has not started.';
    notice(message);
    for(const el of document.querySelectorAll('[data-gallery-status]'))el.textContent=message;
  }catch(error){
    notice(error.message,true);
    for(const el of document.querySelectorAll('[data-gallery-status]'))el.textContent=error.message;
    showBatch();
  }
}
function galleryToolbar(){
  return '<div class="gallery-actions"><div class="row"><button type="button" class="primary" data-gallery-group="generated">Select all eligible generated views · 全选可用生成图</button>'+
    '<button type="button" data-gallery-group="suggested">Use recommended views</button><span data-gallery-status role="status">Selection applies to unsaved sets. Excluded views stay off.</span></div><div class="gallery-confirm"><p data-batch-summary></p><button type="button" class="primary" data-save-gallery disabled>Confirm &amp; save selected sets</button><small> I have checked the selected views for identity, structure and defects.</small></div></div>';
}
function updateSelection(panel){
  syncGallery(panel);
  showBatch();
  const counter=panel.querySelector('[data-training-count]');
  const count=panel.querySelectorAll('[data-training-selected]:checked:not(:disabled)').length;
  const minimum=Number(counter.dataset.minimum);
  counter.textContent=selectionText(count,minimum);
  panel.querySelector('[data-action="save_lora_dataset"]').disabled=count<minimum||count>100;
  panel.querySelector('[data-action="train_lora"]').disabled=true;
}
function selectTrainingGroup(panel,group){
  for(const box of panel.querySelectorAll('[data-training-selected]')){
    box.checked=!box.disabled&&box.hasAttribute('data-'+group);
  }
  updateSelection(panel);
}
document.addEventListener('input',event=>{
  if(event.target.matches('[data-batch-set]'))showBatch();
  if(event.target.id==='cutInstruction'){chatProposal=null;$('#directorAnswer').textContent='';}
  if(event.target.matches('[data-gallery-pick]')){
    const panel=studyPanel(event.target.dataset.galleryPick);
    const box=[...panel.querySelectorAll('[data-training-selected]')].find(el=>el.dataset.hash===event.target.dataset.hash);
    if(box&&!box.disabled){box.checked=event.target.checked;updateSelection(panel);}
    return;
  }
  const panel=event.target.closest('[data-study-panel]');
  if(panel&&event.target.matches('[data-training-selected],[data-training-caption],[data-train]'))updateSelection(panel);
});
function retryPreview(img){
  const link=img.closest('a');
  const url=new URL(link.href);
  url.searchParams.set('retry',String(Date.now()));
  img.src=url.href;
}
document.addEventListener('error',event=>{
  const img=event.target;
  if(!img.matches?.('#studyBoard img,.training-preview img'))return;
  const attempt=Number(img.dataset.attempt||0);
  if(attempt<2){
    img.dataset.attempt=String(attempt+1);
    setTimeout(()=>{if(img.isConnected&&!img.naturalWidth)retryPreview(img);},400*(attempt+1)+Math.random()*800);
    return;
  }
  const link=img.closest('a');
  if(!link.parentElement.querySelector('[data-retry-preview]')){
    link.insertAdjacentHTML('afterend','<button type="button" data-retry-preview>Retry preview</button>');
  }
  const card=img.closest('[data-training-image]');
  if(card){
    const box=card.querySelector('[data-training-selected]');
    box.checked=false;
    box.disabled=true;
    updateSelection(card.closest('[data-study-panel]'));
  }
},true);
document.addEventListener('load',event=>{
  const img=event.target;
  if(!img.matches?.('#studyBoard img,.training-preview img'))return;
  img.closest('a').parentElement.querySelector('[data-retry-preview]')?.remove();
  if(!img.matches('.training-preview img'))return;
  const card=img.closest('[data-training-image]');
  const undersized=Math.min(img.naturalWidth,img.naturalHeight)<256;
  card.querySelector('[data-training-size]').textContent=img.naturalWidth+' × '+img.naturalHeight+(undersized?' · Reference only. Minimum 256 px per side.':'');
  if(!undersized&&card.querySelector('[data-training-selected]').disabled){
    card.querySelector('[data-training-selected]').disabled=false;
    syncGallery(card.closest('[data-study-panel]'));
  }
  if(undersized){
    const box=card.querySelector('[data-training-selected]');
    box.disabled=true;
    card.querySelector('[data-advice]').textContent='Reference only';
    if(box.checked){box.checked=false;updateSelection(card.closest('[data-study-panel]'));}else syncGallery(card.closest('[data-study-panel]'));
  }
},true);

function studyImages(a){
  const approved=a.approved||{},refs=approved.images||[];
  return (a.training_images||[]).filter(r=>!r.angle||(r.study_version===approved.version&&refs.some(m=>m.sha256===r.source)));
}
function prepBoard(p){
  const items=p.preparation||[],on=p.preparation_required;
  const stages={publish:'Publish reference',voice:'Approve voice',views:'Prepare angles',body:'Prepare full body',review:'Review dataset',train:'Train',evaluate:'Evaluate',publish_lora:'Approve LoRA',ready:'Ready'};
  const rows=items.map(it=>{
    const a=p.assets[it.id], stats=a?.approved?trainingOptions(p,a):null;
    if(it.fixed_shadow)return '<div class="row"><b>'+esc(it.name)+'</b><span>Approved shadow · Ready without training</span></div>';
    const review=stats?'<span>'+stats.eligible+' eligible · '+stats.recommended+(stats.screened?' recommended':' angle suggestions')+'</span><button type="button" data-study-open="'+esc(it.id)+'">Review views</button>':'';
    return '<div class="row"><b>'+esc(stats?.title||it.name)+'</b><span>'+esc(stages[it.stage])+'</span>'+review+'</div>';
  }).join('');
  return '<details class="prepBoard"><summary>Before filming · '+items.filter(a=>a.stage==='ready').length+' / '+items.length+' ready · '+(on?'Required':'Optional')+'</summary>'+
    '<p>Use supplied references first. With a story, run until review to extract the cast and locations. Compare bright images before confirming a dataset. Train each reviewed set, then evaluate and publish.</p>'+
    '<p>'+({music:'Use the supplied soundtrack. Performers can sing along or stay silent.',dialogue:'Select a voice and approve the audition for each speaking role.',silent:'Silent film. Voice preparation is skipped.'}[p.mode]||'')+'</p>'+rows+
    button('set_preparation',on?'Make preparation optional':'Require preparation','','data-enabled="'+(!on)+'"')+
    (on?button('autobuild','Prepare until review'):'')+button('reference_views','Prepare missing full-body views','','data-look="body"')+'</details>';
}
function studyBoard(p){
  const actors=Object.values(p.assets).filter(a=>['character','location'].includes(a.kind)&&a.approved?.images?.some(r=>r.role!=='design_sheet'));
  if(!actors.length)return '';
  const groups=actors.filter(a=>!p.assets[p.performance_roles?.[a.id]?.body]?.approved).map(a=>[a,studyImages(a).filter(v=>v.angle)]);
  const count=groups.reduce((sum,[,items])=>sum+items.length,0);
  let html='<details id="studyBoard" '+(p.preparation_required?'open':'')+'><summary>Cast and location views · '+count+' drafts</summary>'+galleryToolbar()+
    '<p>Compare each view with its original. Click an image to inspect it. Each character needs 5 views and each location needs 4. Use the set checkbox to defer a subject. Review for LoRA is optional for captions and settings.</p>'+
    button('reference_views','Prepare missing views for the cast and locations');
  for(const [a,items] of groups){
    if(!items.length)continue;
    const info=trainingOptions(p,a);
    if(p.preparation?.some(it=>it.id===a.id&&it.fixed_shadow)){
      const fixed=p.shadow_designs[a.id];
      html+='<h4>'+esc(info.title)+' · Approved shadow</h4><p>Reuse the approved outline and rain projection. No training required.</p>'+image(fixed.preview);
      continue;
    }
    const advice=new Map(info.options.map(o=>[o.ref.sha256,o]));
    const main=a.approved.images.find(v=>v.sha256===items[0].source);
    const saved=new Set((a.lora_training?.images||[]).map(v=>v.sha256));
    const thumb=(v,label)=>{
      const o=advice.get(v.sha256);
      const badge=(!o||v.excluded||o.excluded)?'Excluded':saved.has(v.sha256)?'Saved':o?.suggested?(o.screened?'Recommended':'Angle suggestion'):'Check';
      const note=v.excluded||o?.excluded||o?.reason;
      const pick=`<label class="gallery-pick"><input type="checkbox" data-gallery-pick="${esc(a.id)}" data-hash="${esc(v.sha256)}" ${!o||v.excluded||o.excluded?'disabled':o.selected?'checked':''}>${badge}</label>`;
      return `<figure><a target="_blank" rel="noopener" href="${esc(mediaUrl(v.path))}"><img loading="lazy" alt="${esc(label)}" src="${esc(mediaUrl(v.path))}"></a><figcaption>${esc(o?.code)} · ${esc(label)}</figcaption>${pick}${note?'<small>'+esc(note)+'</small>':''}</figure>`;
    };
    html+=`<div class="row"><h4>${esc(info.title)} · ${a.kind==='location'?'Location':'Cast'}</h4><label><input type="checkbox" data-batch-set="${esc(a.id)}" ${a.lora_training?.dataset_reviewed?'disabled':'checked'}>${a.lora_training?.dataset_reviewed?'Saved separately':'Include set in batch'}</label><span data-gallery-count="${esc(a.id)}">${info.options.filter(v=>v.selected).length} selected</span><button type="button" data-gallery-group="generated" data-set="${esc(a.id)}">Select all eligible generated views</button><button type="button" data-gallery-group="suggested" data-set="${esc(a.id)}">Use ${info.screened?'recommended views':'angle suggestions'} (${info.recommended})</button><button type="button" data-study-open="${esc(a.id)}">Review for LoRA</button></div><p>${esc(info.note)}</p>`;
    const extras=info.options.filter(o=>!o.generated&&o.ref.sha256!==main?.sha256);
    if(extras.length)html+='<b>Additional references</b><div class="study-row">'+extras.map(o=>thumb(o.ref,o.ref.role.replaceAll('_',' '))).join('')+'</div>';
    for(const group of new Set(items.map(v=>v.look||''))){
      const subset=items.filter(v=>(v.look||'')===group);
      const label=({hair:'Hairstyle',silhouette:'Silhouette',latin:'Latin dance',nightgown:'Satin nightgown',body:'Full body',glasses:'Eyeglasses',wrap:'Ivory wrap · chorus',qipao:'Qipao · dance study',mastiff:'鬼獒 · alternate shadow'})[group]||'Base views';
      html+='<b>'+label+'</b><div class="study-row">'+thumb(main,'Original')+
        subset.map(v=>thumb(v,v.angle.replaceAll('_',' '))).join('')+'</div>';
    }
  }
  return html+galleryToolbar()+'</details>';
}

// Only offer named, reviewable actions. Free-form shot notes use the cut preview.
function directorRequest(p,instruction){
  const normalize=value=>String(value||'').normalize('NFKC').toLowerCase().replace(/[’']/g,'').replace(/[^\p{L}\p{N}]+/gu,' ').trim();
  const text=normalize(instruction);
  if(!text)return {message:'Ask about a subject or describe a change to the film.'};
  const views=/\b(views?|angles?|references?|dataset|drafts?|portraits?)\b/.test(text);
  const training=/\b(train|training|retrain|loras?|evaluate|evaluation)\b/.test(text);
  if(!training&&!(views&&/\b(show|review|compare|best|eligible|recommend\w*|prepare|generate|make|create|which)\b/.test(text))){
    return p.director?.current?{preview:true}:{message:'Open a current cut for shot changes. You can review cast and location views here.'};
  }
  const blocked=/\b(dont|do not|no|not|never|stop|cancel|avoid|except|without|skip|unless|if|later|after|before|wait|pause|should|why|how)\b/.test(text);
  if(/^(?:please |can you )?(?:start training|train|queue|train all|queue all) (?:all )?(?:the )?(?:saved|reviewed|approved) (?:sets|datasets|loras)(?: please)?$/.test(text)){
    const ready=savedTargets(p,trainingJobs);
    if(!ready.length)return {message:'No additional saved sets are waiting to start. Check the LoRA training queue.'};
    return {message:'Train one at a time · '+ready.map(it=>it.name).join(', '),action:'train_saved',label:'Train all saved sets ('+ready.length+')'};
  }
  const matches=Object.values(p.assets).filter(a=>{
    const report=p.study_reviews?.[a.id];
    const names=[a.name,a.id,a.approved?.design_spec?.species,...(report?.aliases||[])];
    return names.map(normalize).some(name=>name&&(/[\u3400-\u9fff]/.test(name)?text.includes(name):
      [' '+name+' ',' '+name+'s '].some(term=>(' '+text+' ').includes(term))));
  });
  if(matches.length!==1){
    const sets=(p.preparation||[]).filter(it=>it.stage==='review');
    return {message:(sets.length?sets.length+' sets await review. ':'')+'Name one cast member or location for a LoRA request. No job queued.'};
  }
  const a=matches[0],body=p.performance_roles?.[a.id]?.body;
  if(body&&p.assets[body]?.approved)return {target:body,message:'This role shares the original performer. Review '+p.assets[body].name+' instead.'};
  if(!a.approved)return {message:'Publish the reference for '+a.name+' first.'};
  if(p.preparation?.some(it=>it.id===a.id&&it.fixed_shadow)){
    return {message:a.name+' · '+p.shadow_designs[a.id].label+' is locked. Studio reuses the approved outline without training.',shadow:a.id};
  }
  const stats=trainingOptions(p,a),dataset=a.lora_training;
  const reply={target:a.id,message:stats.title+' · '+stats.eligible+' eligible · '+stats.recommended+(stats.screened?' recommended':' angle suggestions')+' · '+stats.minimum+' minimum. '};
  const status=a.active_lora?'LoRA active. ':a.lora_runs?.length?'Trained. No active LoRA. ':'No active LoRA. ';
  const train=/\b(train|retrain|(?:start|begin|queue|launch|run|kick off)(?: the| a| lora)* training|(?:start|queue|run) (?:the )?lora)\b/.test(text);
  const generate=views&&/\b(prepare|generate|make|create)\b/.test(text);
  const evaluate=/\b(evaluate|test)\b/.test(text)&&training;
  if(blocked||[train,generate,evaluate].filter(Boolean).length!==1||/\b(and|then|all|or|is|was|has|did|when)\b/.test(text)){
    reply.message+=status+(dataset?.dataset_reviewed?'Dataset saved. ':'Review and save a dataset before training. ')+stats.note;
  }else if(generate&&a.kind!=='prop'){
    reply.action='reference_views';
    reply.label='Generate views for '+stats.title;
    if(/\bfull body\b/.test(text))reply.look='body';
  }else if(evaluate){
    const run=a.lora_runs?.at(-1);
    if(!run)reply.message+='Complete a training run before evaluation.';
    else {reply.action='evaluate_lora';reply.run=run.job_id;reply.label='Evaluate latest run for '+stats.title;}
  }else if(train){
    if(!dataset?.dataset_reviewed)reply.message+='Training is blocked. Review the selection and save this dataset first. '+stats.note;
    else if(!p.trainer_status?.ready)reply.message+='The local trainer is unavailable. Check Setup.';
    else{
      reply.action='train_lora';
      reply.label='Start training '+stats.title;
      reply.message+='Use the saved dataset of '+dataset.images.length+' images · '+dataset.family+' · '+dataset.steps+' steps.';
    }
  }
  return reply;
}
function toggleChat(open){
  const box=$('#directorChat');
  box.hidden=!open;
  $('#chatToggle').setAttribute('aria-expanded',String(open));
  if(open)$('#cutInstruction')?.focus?.();
}
$('#chatToggle').onclick=()=>toggleChat($('#directorChat').hidden);
$('#chatClose').onclick=()=>toggleChat(false);
document.addEventListener('keydown',event=>{
  if(event.key==='Escape'&&!$('#directorChat').hidden)toggleChat(false);
  if(event.target?.id==='cutInstruction'&&event.key==='Enter'&&!event.shiftKey&&!event.isComposing){
    event.preventDefault();
    $('#directorChat [data-ask-director]').click();
  }
});
function translatedRequest(p,route,instruction){
  const id=route.subject;
  if(route.action==='status')return {message:(p.preparation||[]).filter(it=>it.stage==='ready').length+' sets ready · '+trainingJobs.length+' training or evaluation jobs in progress. '+(p.waiting||'')};
  if(route.action==='prepare')return {action:'prepare',message:'Draft missing designs and views from the story and references. Stop for review.',label:'Start preparation'};
  if(route.action==='render')return {action:'render',message:'Use the current film brief and approved references. Studio will check readiness before starting a new cut.',label:'Make video'};
  if(route.action==='train_saved')return directorRequest(p,'Train all saved sets');
  if(route.action==='preview_direction'&&p.director?.current)return {preview:true};
  if(!id||!p.assets[id])return {message:'Name one subject and what you want to do, or describe an edit to a current cut.'};
  const verb={review:'Show best views for ',train:'Start training ',generate_views:'Generate views for ',evaluate:'Evaluate LoRA for '}[route.action];
  if(!verb)return {message:'Please clarify the request.'};
  return directorRequest(p,verb+id);
}
let chatProposal=null;
async function askDirector(confirm=false){
  const instruction=$('#cutInstruction').value.trim();
  const answer=$('#directorAnswer');
  const p=renderedProject;
  if(!p||p.id!==current||!instruction){answer.textContent='Choose a production and enter your direction.';return;}
  let reply=directorRequest(p,instruction);
  if(confirm){
    if(!chatProposal||chatProposal.revision!==revision||chatProposal.instruction!==instruction||chatProposal.project!==current){
      answer.textContent='Your project or instruction changed. Send the request again.';
      return;
    }
    reply=chatProposal.reply;
    chatProposal=null;
  }else{
    chatProposal=null;
    // Common named shortcuts remain responsive while the GPU is busy.
    if(reply.preview||(!reply.target&&!reply.action&&!reply.shadow)){
      answer.textContent='Reading your request with the local language model…';
      try{
        const route=await api('/api/director-chat',{project_id:current,instruction});
        if(current!==p.id||answer!==$('#directorAnswer')||instruction!==$('#cutInstruction').value.trim())return;
        reply=translatedRequest(p,route,instruction);
      }catch(error){
        if(answer!==$('#directorAnswer')||instruction!==$('#cutInstruction').value.trim())return;
        answer.textContent=error.message+' Try a named shortcut or Preview changes for a film note.';
        return;
      }
    }
  }
  if(reply.preview){
    answer.textContent='Sending the change to the Director for a preview…';
    await command('preview_direction','',{instruction});
    if(current===p.id)$('#directorAnswer').textContent=$('#message').textContent;
    return;
  }
  if(confirm&&reply.action==='prepare'){
    await setStudioMode('simple');
    answer.textContent=renderedProject.autobuild?'Preparing references. Watch progress in Jobs.':$('#message').textContent;
    return;
  }
  if(confirm&&reply.action==='render'){
    const start=$('.director [data-action="direct"]:not([data-resume])');
    if(!start||start.disabled){answer.textContent='Wait for the current cut to finish.';return;}
    toggleChat(false);
    start.click();
    return;
  }
  if(reply.action==='train_lora'&&renderedProject.preparation?.some(it=>it.id===reply.target&&['ready','evaluate','publish_lora'].includes(it.stage))){
    reply.message='This dataset already has a completed training run. Review the result before deciding to retrain.';
    delete reply.action;
  }
  if(reply.action==='train_lora'&&trainingJobs.some(j=>j.payload.target===reply.target)){
    reply.message='This subject already has a training or evaluation job. Check the LoRA training queue.';
    delete reply.action;
  }
  if(reply.action==='train_lora'&&studyPanel(reply.target)?.querySelector('[data-action="train_lora"]')?.disabled){
    reply.message='Review and save pending dataset changes before training.';
    delete reply.action;
  }
  if(confirm&&reply.action==='train_saved'){
    if(answer.textContent.indexOf(reply.message)!==0)return askDirector(false);
    answer.textContent='Check the LoRA training queue below.';
    return queueSaved();
  }
  if(confirm&&reply.action){
    answer.textContent='Sending request…';
    const extra=reply.run?{run_id:reply.run}:reply.look?{look:reply.look}:{};
    await command(reply.action,reply.target,extra);
    if(current===p.id)$('#directorAnswer').textContent=$('#message').textContent;
    return;
  }
  if(reply.action)chatProposal={instruction,project:current,revision,reply};
  const active=trainingJobs.find(j=>j.payload.target===reply.target);
  answer.innerHTML='<p>'+esc(reply.message)+'</p>'+(reply.shadow?image(p.shadow_designs[reply.shadow].preview):'')+
    (active?'<p>'+esc(active.kind==='train_lora'?'Training':'Evaluation')+' · '+esc(active.status)+(active.queue_position?' #'+Number(active.queue_position):'')+'</p>':'')+
    (reply.target?'<button type="button" data-study-open="'+esc(reply.target)+'">Review for LoRA</button>':'')+
    (reply.action?'<button type="button" class="primary" data-confirm-director>'+esc(reply.label)+'</button>':'');
  answer.scrollIntoView({block:'nearest'});
}
function directionEditor(p,cut){
  const draft=p.direction_preview;
  let html='<section class="cutNote"><p>Try “Show me the yellow dog’s best views” or “Start training Wang Cai”. Shot edits open a preview.</p>';
  if(cut.last_direction)html+='<details><summary>Last applied direction</summary><p>'+esc(cut.last_direction)+'</p></details>';
  html+='<label>Direction<textarea id="cutInstruction" rows="4" maxlength="4000" placeholder="In the last chorus, follow one singer from her feet to her face. Reveal her identity only on the last beat.">'+esc(draft?.instruction||'')+'</textarea></label>'+
    '<button type="button" data-ask-director>Send</button>'+(cut.current?button('preview_direction','Preview changes'):'')+'<div id="directorAnswer" role="status"></div>';
  if(draft){
    html+='<h4>'+esc(draft.intent)+'</h4><p>'+esc(draft.instruction)+'</p>';
    for(const key of draft.dirty){
      const row=draft.changes[key];
      html+='<article class="card"><b>'+esc(shotLabel(key))+'</b><p>Before · '+esc(draft.before[key])+'</p>';
      if(row)html+='<p>'+esc(row.assets.map(k=>p.assets[k]?.name||k).join(' · '))+' · '+esc(row.relation)+'</p>'+
        ['opening','motion','ending','camera','lighting'].map(k=>'<p><b>'+esc(k)+'</b> · '+esc(row[k])+'</p>').join('');
      else html+='<p>Continuation · Refilm from the revised ending.</p>';
      html+='</article>';
    }
    html+='<p>Applying archives the previous takes for these '+draft.dirty.length+' shots. Rendering stays paused until you resume.</p>'+
      button('apply_direction','Apply this preview',draft.id,'class="primary"')+' '+button('discard_direction','Discard preview',draft.id);
  }
  return html+'</section>';
}
function directorPanel(p){
  const session=p.screening;
  const active=session&&session.status!=='completed';
  const cut=active?null:p.director;
  const rows=p.storyline?.length?p.storyline:p.shots;
  const seconds=p.mode==='music'?p.music.prepared?.analysis?.duration:rows.reduce((n,s)=>n+s.duration,0);
  const published=Object.values(p.assets).filter(a=>a.approved).length;
  let html=`<section class="director"><div class="row"><h2>Film director</h2><span class="pill">${published} published bibles</span>
    ${rows.length?`<span>${rows.length} shots</span>`:''}${seconds?`<span>${seconds.toFixed(1)} s</span>`:''}</div>
    <p class="muted">The director checks openings, motion and cuts. Independent shots can share a render batch within the current group. Linked shots wait for the preceding clip.</p>
    <div id="directorProgress" role="status"></div>`;
  if(!session&&rows.length&&rows.every(r=>r.directed_action)&&p.song_timing_current)html+=musicSequence(rows);
  if(p.opening?.length&&!session){
    html+='<div class="grid opening">'+p.opening.map(row=>`<article class="card">
      <h3>${esc(shotLabel(row.id))}</h3><p>${esc(row.summary)}</p>
      ${row.guide?image({path:row.guide}):'<p class="muted">Keyframe pending</p>'}
      <div class="openingRefs">${referencePanel(row.references)}</div></article>`).join('')+'</div>';
  }
  if(session&&!cut?.film){
    html=`<section class="director"><div class="row"><h2>Film director</h2></div>
      <div id="screening"><div id="screeningStatus" role="status"></div>
      <details id="openingPreview" hidden></details>
      <div id="castViews" hidden></div>
      <div id="portraitTrials" hidden></div>
      <details id="bibleAddendum" hidden><summary>Production Bible addendum · locations, characters and routes</summary><div id="bibleNotes"></div></details>
      <details id="planAdaptations" hidden><summary>Director plan refinements · enriched prompts &amp; split scenes</summary><div id="planAdaptationsBody"></div></details>
      <div id="takeFilters" hidden>
        <label>Search<input id="takeSearch" type="search" placeholder="Shot number, scene or keyword" autocomplete="off"></label>
        <label>Sort by<select id="takeSort"><option value="asc">Shot number ↑</option><option value="desc">Shot number ↓</option><option value="latest">Newest first</option></select></label>
        <label>Media<select id="takeMedia"><option value="all">All media</option><option value="video">Videos</option><option value="image">Starting images</option></select></label>
        <label>Review<select id="takeStatus"><option value="all">Current results</option><option value="pass">Passed</option><option value="repair">Rejected</option><option value="uncertain">Needs review</option><option value="pending">Awaiting review</option><option value="earlier">Earlier versions</option></select></label>
        <div class="row"><span id="takeCount" class="muted" role="status"></span><button type="button" id="takeClear">Clear filters</button></div>
      </div>
      <div class="screeningGrid"><div id="screeningPlayer"></div>
      <div id="screeningTools" hidden><small>NOW VIEWING</small><h3 id="screeningTitle"></h3>
      <label>Watch a take<select id="screeningSelect"></select></label>
      <button type="button" id="takePreview" hidden>Preview starting image</button>
      <button type="button" id="screeningLatest" hidden>Show latest match</button>
      <details id="takePlan" hidden><summary id="takePlanTitle">Shooting plan</summary><div id="takePlanBody"></div></details>
      <p id="screeningEvidence"></p><details id="screeningPanel" hidden></details><p class="muted" id="screeningCorrection"></p><div id="screeningReferences"></div></div></div></div>`;
    if(active&&session.status!=='failed')return html+'</section>';
  }
  html+='<div class="advanced-only"><label>Shots per group<input id="sequenceSize" type="number" min="0" max="1000" step="1" value="'+Number(cut?.sequence_size??10)+'"></label>'+
    '<p class="muted">Linked shots wait for the preceding clip. Set 0 to batch across the film.</p>'+softwareCreditFields('director',cut)+'</div>';
  if(cut){
    if(cut.plan_adaptations?.length)html+=`<details><summary>Director plan refinements · ${cut.plan_adaptations.length}</summary>${cut.plan_adaptations.map(item=>{const {src,targets}=adaptationLabels(item);return `<p><b>${esc(item.kind==='split'?`Split ${src} → ${targets}`:`Enriched ${src}`)}</b><br>${esc(item.diagnosis||item.reason)}</p>`;}).join('')}</details>`;
    if(Object.keys(cut.observations||{}).length)html+=`<details><summary>What the director saw in the references</summary>${Object.entries(cut.observations).map(([id,text])=>`<p><b>${esc(p.assets[id]?.name||id)}</b> · ${esc(text)}</p>`).join('')}</details>`;
    if(!cut.current)html+='<p>Earlier cut · production inputs have changed.</p>';
    if(cut.direction)html+=`<details><summary>Film direction</summary>${Object.entries(cut.direction).map(([k,v])=>`<h4>${esc(k.replaceAll('_',' '))}</h4><p>${esc(v)}</p>`).join('')}</details>`;
    if(cut.issue&&cut.current){
      const issue=cut.issue;
      const profiles=issue.family==='image'&&!issue.replacement
        ? (session?.held_profiles||[]).filter(row=>row.shot===issue.id) : [];
      const profileHold=profiles.length>0;
      html+=`<h3>${esc(shotLabel(issue.id||'Planning'))} · ${issue.replacement?'Replacement keyframe':esc(issue.family)+' needs your input'}</h3>
        <p>${esc(issue.reason)}</p>
        ${issue.replacement?`<div class="grid"><article class="card">${image(issue.replacement)}</article><article class="card"><p>Resume to check this image before animation. Earlier passed shots and the soundtrack stay in place. Notes apply to this preview.</p>${referencePanel(issue.references||[])}</article></div>`:''}
        ${profileHold?profiles.map(row=>`<p><b>${esc(p.assets[row.actor]?.name||row.actor)} · ${esc(row.side)} profile</b> · ${row.count} candidates excluded. Reviewing these same images again cannot clear this hold. The current opening and motion reference are saved.</p>`).join(''):
          issue.family==='image'?'<p>Continue checks the saved image against your direction. A failed check still blocks animation.</p>':''}
        ${issue.family==='transition'?'<p>The image passed. Continue rechecks only how the previous clip leads into this shot.</p>':''}
        ${issue.direction?`<p>Saved ${issue.family==='transition'?'transition ':''}direction · ${esc(issue.direction)}</p>`:''}
        ${issue.preview?.endsWith('.mp4')?(session?.clips.length?'':`<video controls src="${esc(mediaUrl(issue.preview))}"></video>`):image({path:issue.preview})}
        ${issue.family==='image'&&issue.can_redraw?'<label><input type="checkbox" id="newOpening"> Render a new opening instead of checking the saved frame</label>':''}
        ${['image','video','planner'].includes(issue.family)&&(issue.family!=='image'||issue.can_redraw!==false)?`<details><summary>Optional model change for the remaining cut</summary>${issue.family==='image'?'<p>Choosing a different image model also requests a fresh opening.</p>':''}${modelPicker(issue.family)}</details>`:''}
        <label>Optional direction<textarea id="takeNotes" rows="2" placeholder="${issue.direction?'Leave blank to keep the saved direction, or write a replacement':'Describe the intended action or what should change'}"></textarea></label>
        ${profileHold?button('direct','Try fresh side profiles','','class="primary" data-resume="yes" data-profiles="yes"'):''}
        ${profileHold?profiles.map(row=>`<button type="button" data-study-open="${esc(row.actor)}">Review character views for LoRA</button>`).join(''):''}
        ${profileHold?(issue.can_redraw?button('direct','Redraw entire opening','','data-resume="yes" data-redraw="yes"'):''):
          button('direct',issue.replacement?'Check replacement and continue':issue.family==='image'?'Review and continue':issue.family==='transition'?'Recheck cut and continue':'Resume from checkpoint','','class="primary" data-resume="yes"')}`;
    }
    if(cut.film){
      html+=`<h3>${cut.sign_off?'Approved film':'Final review'}</h3><video id="directorFilm" controls preload="metadata" src="${esc(mediaUrl(cut.film.path))}"></video>
        <a download="film.mp4" href="${esc(mediaUrl(cut.film.path))}">Download MP4</a>`;
      if(cut.current){
        if(!cut.sign_off)html+=`<label><input type="checkbox" id="filmReviewed">I reviewed the full film for picture, continuity and sound.</label>${button('sign_off','Approve this cut',cut.job,'class="primary"')}`;
        html+=`<details><summary>Request a retake</summary><label>Shot<select id="retake">${cut.timeline.map(row=>`<option value="${esc(row.id)}" data-start="${row.start}">${esc(sceneHeading(row))} · ${row.start.toFixed(1)} s · ${esc(row.summary)}</option>`).join('')}</select></label>
          <label>What should change?<textarea id="takeNotes" rows="2"></textarea></label>
          ${button('direct','Redo shot and dependent continuations','','data-resume="yes"')}</details>`;
      }
    }
    if(cut.reviews.length)html+=`<details><summary>Quality checks · ${cut.reviews.length}</summary>${cut.reviews.map(r=>`<p><b>${esc(shotLabel(r.id))} · ${esc(r.stage)} · take ${r.attempt} · ${esc(r.decision)}</b><br>${esc(r.evidence)} ${r.decision==='pass'?'':esc(r.correction)}</p>`).join('')}</details>`;
  }
  html+=`<details ${cut||session?'':'open'}><summary>${cut||session?'Start a new cut':'Creative brief'}</summary>
    <label>Direction and quality requirements<textarea id="filmBrief" rows="3" placeholder="Pacing, mood, camera movement, period details and must-have moments">${esc(cut?.brief)}</textarea></label>
    ${!rows.length&&p.mode!=='music'?`<label>Running time in seconds<input type="number" min="6" max="960" value="${p.bible?.seconds||60}" id="filmSeconds"></label>`:''}
    <details><summary>Add exact lettering to the finished film</summary>
    <label>Title<input id="titleText" placeholder="饕餮" maxlength="80"></label>
    <div class="row"><label>Start (s)<input type="number" step="0.01" value="0" id="titleStart"></label>
    <label>End (s)<input type="number" step="0.01" value="4" id="titleEnd"></label>
    <label>Appearance<select id="titleLook"><option value="shadow">Soft shadow</option><option value="ink">Black ink</option><option value="white">White</option></select></label></div></details>
    ${button('direct','Direct and render full film','','class="primary"')}</details></section>`;
  return html;
}
function draw(p){
  renderedProject=p;
  revision=p.revision; lastDrawn=p.revision;
  let out=`<section><div class="row"><h2>${esc(p.title)}</h2><span class="pill">${esc(p.mode)}</span><span class="pill">revision ${p.revision}</span></div>`;
  out+=button('pause',p.paused?'Resume production':'Pause after active work','',`data-paused="${!p.paused}"`);
  out+='</section>'+guide(p)+queuePanel()+directorPanel(p)+prepBoard(p)+studyBoard(p);
  const chat=$('#chatBody');
  const same=chat.project===p.id;
  const text=same?$('#cutInstruction')?.value:'';
  chat.project=p.id;
  chat.innerHTML=directionEditor(p,p.director||{});
  chatProposal=null;
  if(text&&!p.direction_preview)$('#cutInstruction').value=text;
  if(p.direction_preview)toggleChat(true);
  $('#chatToggle').hidden=!current;
  showMode();
  out+=`<details id="library" ${p.screening||p.director||p.opening?.length||p.storyline?.[0]?.directed_action?'':'open'}><summary>Production library · ${Object.values(p.assets).filter(a=>a.approved).length} published bibles · ${p.shots.length} planned shots · Manual controls</summary><section>`;
  out+=button('autobuild','Run automatically until review');
  if(p.image_model)out+=`<p class="muted">当前图像模型：${esc(p.image_model)}</p>`;
  const resumed=['running','queued'].includes(p.screening?.status)&&p.screening.id!==p.director?.job;
  if(p.waiting&&!(resumed&&p.waiting===p.director?.message))out+=`<p class="success">${esc(p.waiting)}</p>`;
  if(p.mode==='music'){
    const map=p.music.alignment;
    out+=`<h3>1 · Music and lyric timing</h3>${button('prepare_music','Prepare audio / estimate tempo')}<div data-music-player>${audio(p.music.prepared)}</div>${p.music.prepared?`<p>Estimated tempo: ${esc(p.music.prepared.analysis.bpm_estimate??'undetermined')} BPM · ${esc(p.music.prepared.analysis.duration)} seconds</p>`:''}`;
    if(p.music.lyrics_applicable)out+=`<label>Lyrics language (auto, zh, en, ja, ko…)<input id="musicLanguage" value="${esc(map?.language||'auto')}"></label>${button('align_music',map?'Reanalyze vocals and supplied lyrics':'Analyze vocals, sections & align lyrics')}<p class="muted">Uses local vocal separation and forced alignment of your supplied text. Preserve provided timing cues. Review vocal boundaries, line timestamps and proposed verse/chorus labels before planning.</p>`;
    if(map){
      out+=`<h4>Song map · ${map.approved?'Approved':'Needs review'}</h4><p>${map.lines.length} lyric lines · ${map.vocal_segments.length} vocal regions · ${map.sections.length} section candidates · ${esc(map.language)}</p><details><summary>Listen to isolated vocals</summary>${audio(map.vocal_audio)}</details><details open><summary>Lyric line timing · play the song from any line</summary>`;
      for(const line of map.lines){
        const vg=line.vocal_gender||'unknown';
        out+=`<div class="card" data-lyricid="${esc(line.id)}"><p>${esc(line.text)}</p><div class="row"><label>Start (s)<input data-start type="number" step="0.01" min="0" value="${line.start}"></label><label>End (s)<input data-end type="number" step="0.01" min="0" value="${line.end}"></label><label>Voice<select data-vocal-gender>${['unknown','female','male','duet','uncertain','instrumental'].map(v=>`<option value="${v}" ${vg===v?'selected':''}>${v}</option>`).join('')}</select></label><button type="button" data-seek="${line.start}">Play from line</button></div>${line.vocal_f0_hz?`<small class="muted">Detected vocal pitch: ${esc(line.vocal_f0_hz)} Hz (${esc(line.vocal_gender_source||'auto')})</small>`:''}${line.review_flags?.length?`<p class="muted">Review: ${esc(line.review_flags.map(musicFlag).join(', '))}</p>`:''}${line.anchor!=null?`<small>Supplied timing cue: ${line.anchor}s</small>`:''}</div>`;
      }
      out+='</details><details open><summary>Song sections · inferred labels need review</summary>';
      for(const section of map.sections)out+=`<div class="card" data-sectionid="${esc(section.id)}"><label>Section name<input data-label value="${esc(section.label)}"></label><div class="row"><label>Start (s)<input data-start type="number" step="0.01" min="0" value="${section.start}"></label><label>End (s)<input data-end type="number" step="0.01" min="0" value="${section.end}"></label><button type="button" data-seek="${section.start}">Play section</button></div><small>${esc(section.source)}</small></div>`;
      out+=`</details><label><input id="reviewSongWarnings" type="checkbox" ${map.uncertainty_reviewed?'checked':''}>I listened to and reviewed the flagged lyric intervals</label>${button('save_music_alignment','Save timing / section edits')}${button('approve_music_alignment',map.approved?'Approve updated song map':'Approve reviewed song map')}`;
      if(map.approved&&!p.song_timing_current)out+=`<p class="muted">Your current plot is retained, but its shots do not yet use this song map. Replanning keeps the previous plot as a guide and uses actual lyrics, vocals and section boundaries for each shot.</p>${button('new_storyline_revision','Replan storyline to reviewed song timing')}`;
      const chars=Object.values(p.assets||{}).filter(a=>a.kind==='character'&&a.form!=='shadow');
      const svc=p.singing_status||{};
      const charOpts=`<option value="">Keep original guide vocal</option>`+chars.map(c=>`<option value="${esc(c.id)}">${esc(c.name)}${c.singing_model?` (${esc(c.singing_model.backend)})`:''}</option>`).join('');
      out+=`<details class="svc-panel"><summary>Character Singing Voice Conversion (SVC) · ${p.music.character_vocals_active?'Character-sung master active':svc.ready?`${esc(svc.backend)} ready`:'Configure local Seed-VC / RVC'}</summary>
        <p class="muted">Tune the guide singer's isolated vocals to your main character's voice (Seed-VC zero-shot or trained RVC v2) and remix cleanly with the HTDemucs instrumental.</p>
        <div class="row"><label>Female vocal lines → Character<select id="svcFemaleChar">${charOpts}</select></label><label>Male vocal lines → Character<select id="svcMaleChar">${charOpts}</select></label><label>Or convert full song → Character<select id="svcAllChar">${charOpts}</select></label><label>Pitch shift<select id="svcPitch"><option value="auto">Auto (match character pitch)</option>${[0,2,-2,4,-4,7,-7,12,-12].map(v=>`<option value="${v}">${v>0?'+'+v:v} st</option>`).join('')}</select></label></div>
        <div class="row">${button('convert_song_vocals','Tune song vocals to character voice & remix','','class="primary"')}${p.music.original_prepared?button('restore_original_music','Restore original song'):''}</div>
        ${p.music.character_vocals?.converted_vocal?`<p class="muted">Converted character vocal stem:</p>${audio(p.music.character_vocals.converted_vocal)}`:''}
      </details>`;
    }
  }
  const formatClock=s=>{const total=Math.max(0,Math.round(Number(s)||0));return `${Math.floor(total/60)}:${String(total%60).padStart(2,'0')}`;};
  const renderSceneTags=plan=>{
    if(!plan||!Object.values(plan).some(v=>String(v||'').trim()))return '';
    const entries=[['Beat',plan.beat],['Camera & Angle',plan.camera],['Look',plan.look],['Atmosphere',plan.atmosphere],['Continuity',plan.continuity]].filter(([,v])=>String(v||'').trim());
    if(!entries.length)return '';
    return `<div class="scene-meta-tags">${entries.map(([k,v])=>`<div><b>${esc(k)}</b>${esc(v)}</div>`).join('')}</div>`;
  };
  if(p.chapter_handoff){
    const h=p.chapter_handoff;
    out+=`<div class="continuity-banner"><b>Carried continuity from ${esc(h.from_title||'previous chapter')}</b>
      <p class="muted">${esc(h.continuity_note||h.last_summary||'Outgoing visual and physical continuity loaded for Shot 1.')}</p></div>`;
  }
  if(p.script?.chapters?.length){
    const chapters=p.script.chapters, activeIdx=p.script.active_chapter||1;
    const locked=!!(p.shots.length||p.storyline_approved);
    out+=`<h3>Script &amp; chapters · ${chapters.length} chapter${chapters.length>1?'s':''} (${p.script.text.length.toLocaleString()} chars)</h3>
      <div class="chapter-list">${chapters.map(ch=>`<span class="chapter-pill ${ch.index===activeIdx?'active':''}"><b>Ch ${ch.index}</b> · ${esc(ch.title)} · ~${ch.estimated_beats} atomic scenes (${ch.estimated_seconds}s) ${!locked&&ch.index!==activeIdx?button('set_script','Select',String(ch.index),`data-chapter="${ch.index}"`):''}</span>`).join('')}</div>`;
    if(activeIdx<chapters.length)out+=button('create_next_chapter',`Continue to Chapter ${activeIdx+1} (carry references & continuity)`,'',`class="primary" data-chapter="${activeIdx+1}"`);
    else if(p.shots.length||p.storyline?.length)out+=button('create_next_chapter','Start linked sequel chapter (carry references & continuity)');
  }
  if(p.bible){
    out+=`<h3>Imported film bible</h3><p>${esc(p.story)}</p>
      ${p.bible.titles.map(t=>`<p>${esc(t.text)} · ${t.start}–${t.end} s · ${esc(t.look)}</p>`).join('')}
      <div class="grid">${Object.entries(p.bible.scenes).map(([n,s])=>`<article class="card"><h4>Scene ${n} · ${esc(s.name)}</h4>${image(s.image)}<p>${esc(s.scene_plan?.story||s.fields.motion||s.fields.description)}</p>${renderSceneTags(s.scene_plan)}</article>`).join('')}</div>`;
  }else out+=`<h3>${p.mode==='music'?'2':'1'} · Understand the story</h3>${button('analyze','Extract world & questions')}<p class="muted">Planning output proposes bibles. Your reference approvals establish their identity.</p>`;
  const bibleLocked=!!(p.shots.length||p.storyline_approved);
  out+=`<div class="row">${button('expand_bible','Expand bible with AI (extract missing cast, places, props & continuity rules)','',bibleLocked?'disabled':'class="primary"')}
    <span class="muted">Reads the full script/story and fills missing characters, locations, outfits and continuity rules without overwriting published references.</span></div>`;
  if(!bibleLocked){
    out+=`<details class="script-intake"><summary>${p.script?.chapters?.length?'Replace attached script / novel':'Attach a long script, novel or movie treatment (up to 200,000 chars)'}</summary>
      <label>Script / novel text<textarea id="projectScriptText" rows="5" maxlength="200000" placeholder="Paste a novel or screenplay to auto-split into chapters and atomic scenes.">${esc(p.script?.text||'')}</textarea></label>
      ${button('set_script','Save & split script into chapters')}</details>`;
  }
  if(p.world_continuity?.length){
    out+=`<div class="continuity-banner"><b>Locked Bible continuity rules (${p.world_continuity.length})</b><ul>${p.world_continuity.map(r=>`<li>${esc(r)}</li>`).join('')}</ul></div>`;
  }
  const nr=p.novel_readiness;
  if(nr){
    const vaults=p.series_vaults||[];
    out+=`<details class="series-vault"><summary>Series Vault &amp; Novel Pre-Production · ${nr.characters.published}/${nr.characters.total} cast · ${nr.locations.published}/${nr.locations.total} places · ${nr.characters.loras+nr.locations.loras} LoRAs · ${nr.ost.with_audio}/${nr.ost.themes} OST</summary>
      <p class="muted">Lock permanent Character &amp; Location LoRAs, Voice Samples, and Series OST Themes once, then reuse them across every chapter or episode.</p>
      <div class="row"><label>Series Vault name<input id="seriesVaultName" value="${esc(p.series_name||p.title)}"></label>${button('save_series_vault','Save locked assets to Series Vault','','class="primary"')}${p.mode==='dialogue'?button('auto_cast_voices','Refresh character voice profiles'):''}</div>
      ${vaults.length?`<div class="row"><label>Load from Series Vault<select id="seriesVaultSelect">${vaults.map(v=>`<option value="${esc(v.id)}" ${v.id===p.series_id?'selected':''}>${esc(v.name)} (${v.characters} cast · ${v.locations} places · ${v.loras} LoRAs · ${v.voices} voices · ${v.ost_themes} OST)</option>`).join('')}</select></label>${button('import_series_vault','Import locked cast, places, voices & OST')}</div>`:'<p class="muted">No Series Vault saved yet. Publish your characters, locations, voices, and OST, then save them here for future episodes.</p>'}
    </details>`;
  }
  if(p.mode!=='music'){
    const ost=p.ost_palette||[];
    out+=`<details class="ost-palette"><summary>Movie / Series OST Score Palette · ${ost.length} theme${ost.length===1?'':'s'} (${ost.filter(t=>t.audio?.path).length} with audio · auto-ducked under dialogue)</summary>
      <p class="muted">Map recurring musical themes across scenes. During film assembly, OST tracks fade cleanly between mood cues and automatically duck underneath spoken dialogue.</p>
      ${ost.map(t=>`<div class="card" data-ost="${esc(t.id)}"><b>${esc(t.name)}</b> <span class="pill">${esc(t.mood)}</span>${t.instruments?` <small>${esc(t.instruments)}</small>`:''}<p class="muted">${esc(t.prompt)}</p>${t.audio?audio(t.audio):'<p class="muted">No audio attached yet.</p>'}<div class="row"><label>Import OST audio file (WAV/MP3)<input data-ost-path placeholder="/path/to/theme.wav"></label>${button('import_ost_audio','Attach audio',t.id)}${button('generate_ost_theme','Generate OST locally',t.id)}${button('delete_ost_theme','Remove',t.id)}</div></div>`).join('')}
      <div class="card"><b>Add OST Theme</b><div class="row"><label>Theme name<input id="ostNewName" placeholder="Main Hero Theme"></label><label>Mood<input id="ostNewMood" placeholder="heroic, warm, nostalgic"></label><label>Instruments<input id="ostNewInstruments" placeholder="strings, erhu, soft piano"></label></div><label>Music generation prompt<input id="ostNewPrompt" placeholder="Cinematic orchestral motif with solo cello and soft strings, instrumental only"></label>${button('save_ost_theme','Add OST theme')}</div>
    </details>`;
  }
  out+=p.questions.map(q=>`<label>${esc(q.text)}<textarea data-answer="${esc(q.id)}" rows="2">${esc(p.answers[q.id]||'')}</textarea></label>`).join('');
  out+=`<label>Shared visual style<textarea id="worldStyle" rows="3">${esc(p.style)}</textarea></label>${button('answers','Save answers & style')}</section>`;
  out+='<section><h2>Visual and voice bibles</h2>';
  out+='<button type="button" data-add-design>Add character / design</button><p class="muted">Missing something from analysis? Add it here, including animal characters and separate shadow forms.</p>';
  out+=`<details data-newasset><summary>Add character, location, prop or character variant</summary><label>Design name<input data-field="name"></label><label>Kind<select data-field="kind"><option value="character">Character</option><option value="location">Location</option><option value="prop">Prop</option><option value="mechanism">Mechanism</option><option value="style">Style</option></select></label><label>Same character as (optional)<select data-field="identity_id"><option value="">New independent design</option>${Object.values(p.assets).filter(a=>a.kind==='character').map(a=>`<option value="${esc(a.id)}">${esc(a.name)}</option>`).join('')}</select></label><label>Form<select data-field="form"><option value="standard">Standard</option><option value="shadow">Shadow form</option><option value="transformed">Transformed form</option></select></label><label>Physical design description<textarea data-field="description" rows="3"></textarea></label>${button('add_asset','Add design')}</details><div class="grid asset-grid">`;
  for(const a of Object.values(p.assets)){
    if(a.approved)out+=`<details><summary>${esc(a.name)} · Published</summary>`;
    const voice=a.voice||{};
    out+=`<article class="card" data-asset="${esc(a.id)}"><h3>${esc(a.name)} <span class="pill">${esc(a.kind)}</span></h3><p data-generation-status role="status"></p><p class="${a.approved?'success':'muted'}">${a.approved?`Published · version ${a.approved.version}`:(a.versions?.length?`Editing replacement · published version ${a.versions.at(-1).version} retained in history`:'Draft · not published')}</p>`;
    if(a.approved)out+=button('edit_published_asset',p.shots.length?'Published · locked by shot plan':'Edit / Replace design',a.id,p.shots.length?'disabled':'');
    out+=`<fieldset ${a.approved?'disabled':''} style="border:0;padding:0;margin:0;min-width:0">`;
    out+=`<label>Fixed facts and appearance<textarea data-field="description" rows="4">${esc(a.description)}</textarea></label><details><summary>Story evidence / proposed design</summary><pre>${esc(a.evidence.join('\n'))}</pre><p>${esc(a.suggestions)}</p></details>`;
    out+=`<label>Your approved design direction<textarea data-field="design_notes" rows="2">${esc(a.design_notes)}</textarea></label>`;
    if(a.kind==='character'){
      const spec=a.design_spec||{};
      out+=`<h4>Character design · ${esc(a.form||'standard')}${a.identity_id?` · linked to ${esc(p.assets[a.identity_id]?.name||a.identity_id)}`:''}</h4><p class="muted">Record physical identity here. Keep scene action and expressions in story/shot prompts. Neutral studio references exclude story lighting, weather and acting directions.</p>`;
      for(const [key,label] of [['species','Species / creature type (e.g. human, dog, cat)'],['face','Face / muzzle / age / distinguishing features'],['body','Height / build / anatomy / body proportions'],['hair','Hair / fur / feathers / markings'],['outfit','Fixed clothing / collar / accessories'],['rendering','Reference rendering style (e.g. photographic, ink, 3D)']])out+=`<label>${label}<textarea data-design="${key}" rows="2">${esc(spec[key])}</textarea></label>`;
    }
    if(a.kind==='location'){
      const spec=a.design_spec||{};
      out+='<h4>Fixed location design</h4>';
      for(const [key,label] of [['layout','Layout / spatial relationships'],['landmarks','Fixed buildings / landmarks / furniture'],['materials','Materials / colors'],['lighting','Time of day / lighting / weather'],['access','Doors / entrances / paths']])out+=`<label>${label}<textarea data-design="${key}" rows="2">${esc(spec[key])}</textarea></label>`;
    }
    if(a.kind==='prop'){
      const spec=a.design_spec||{};
      out+=`<h4>Prop label / cover lettering</h4><label>Exact text (leave empty for no lettering)<textarea data-design="exact_text" rows="2">${esc(spec.exact_text)}</textarea></label><label>Label box: x,y,width,height (fractions from 0 to 1)<input data-design="label_box" value="${esc(spec.label_box||'0.25,0.18,0.5,0.16')}"></label><p class="muted">Exact text is typeset with a font on an opaque label after the blank prop is generated. Review label position on the cover. This fixes reference lettering; video models can still distort it during motion.</p>`;
      if(a.candidate?.unlettered_path)out+=`<p class="muted">Save label edits first, then apply them to this candidate without running image generation again.</p>${button('apply_prop_label','Apply label to current candidate',a.id)}`;
    }
    if(a.kind==='style'){
      const spec=a.design_spec||{};
      out+=`<h4>Exact title / calligraphy</h4><label>Exact characters (leave empty for a visual style reference)<textarea data-design="exact_text" rows="2">${esc(spec.exact_text)}</textarea></label><label>Font<select data-design="text_font"><option value="kaishu" ${!spec.text_font||spec.text_font==='kaishu'?'selected':''}>Kai · calligraphy</option><option value="heiti" ${spec.text_font==='heiti'?'selected':''}>Hei · bold</option><option value="sans" ${spec.text_font==='sans'?'selected':''}>Sans · clean</option></select></label><label>Layout<select data-design="text_layout"><option value="horizontal" ${spec.text_layout!=='vertical'?'selected':''}>Horizontal</option><option value="vertical" ${spec.text_layout==='vertical'?'selected':''}>Vertical</option></select></label><p class="muted">Save edits, then Generate. Exact title mode typesets the characters as an isolated transparent PNG, without an image-model spelling step or scene background. It completes quickly without GPU rendering.</p>`;
    }
    if(p.mode==='dialogue'&&a.kind==='character'){
      out+=`<h3>Voice source</h3><label>Voice engine<select data-field="voice_engine"><option value="none" ${!voice.engine||voice.engine==='none'?'selected':''}>No speech yet</option><option value="windows_sapi" ${voice.engine==='windows_sapi'?'selected':''}>Installed Windows voice</option><option value="macos_say" ${voice.engine==='macos_say'?'selected':''}>macOS built-in voice (say)</option><option value="local_voxcpm" ${voice.engine==='local_voxcpm'?'selected':''}>My sample · local VoxCPM2</option><option value="comfy_reference" ${voice.engine==='comfy_reference'?'selected':''}>My sample · custom speech workflow</option></select></label>`;
      out+=`<label>Exact voice ID / installed voice name<input data-field="voice_id" value="${esc(voice.voice_id)}"></label><button data-list-voices>List installed voices</button>`;
      out+=`<label>Reference audio sample path (for my-sample mode)<input data-field="reference_path" placeholder="C:\…\my-voice.wav"></label><label>Language / accent direction<input data-field="language" value="${esc(voice.language)}"></label><label>Voice model/version label<input data-field="model_version" value="${esc(voice.model_version)}" placeholder="Record your selected model version"></label>`;
      out+=`<label>Exact transcript of your sample (optional, if available)<textarea data-field="reference_transcript" rows="2">${esc(voice.reference_transcript)}</textarea></label>`;
      out+=`<p class="muted">${voice.approved?'Voice audition approved and locked':'Generate, listen, then approve an audition. Sample mode requires a configured reference-speech workflow.'}</p>`;
    }
    out+=button('edit_asset','Save bible edits',a.id);
    out+=`<label>Reference image file path<input data-field="path" placeholder="C:\…\character-front.png"></label><label>View name<input data-field="view" value="main"></label>`;
    out+=`<label>Changes for the next candidate (optional)<textarea data-field="correction" rows="2" placeholder="What should change in the new design?"></textarea></label>`;
    if(a.kind==='prop')out+='<label><input type="checkbox" data-field="use_references" checked>Use saved object references for shape/material (uncheck to redesign from scratch)</label>';
    out+=button('import_reference','Import reference image',a.id)+button('asset_image',a.kind==='character'?'Generate new full character design set':a.kind==='location'?'Generate new multi-angle location set':'Generate new candidate view',a.id);
    if(a.kind==='character')out+=a.form==='shadow'?`<p class="muted">Shadow-only design: full-body front, three-quarter, profile and back silhouettes on white. No face close-up, visible facial detail or normal animal alongside it. Review all outlines before publishing.</p>`:`<p class="muted">One design: full-body front, three-quarter, side, back, and face close-up. Other angles use the front image as their shared identity reference. Review every angle before approval. The combined sheet is passed to later shots. For an imported multi-angle sheet, use view name design_sheet.</p>`;
    if(a.kind==='location')out+=`<p class="muted">One location: establishing wide, reverse, left and right views. All angles reference the same establishing image. Review geometry, entrances and landmark placement; image generation does not guarantee a consistent 3D layout. No characters are requested. The approved combined sheet is passed to later shots.</p>`;
    if(a.images.length)out+=`${a.candidate?'<details><summary>Saved references · older than the candidate below</summary>':''}${a.images.map(i=>`<div><small>${esc(i.role)}</small>${image(i)}</div>`).join('')}${a.candidate?'</details>':''}`;
    if(a.kind==='character'&&a.form!=='shadow'&&!a.approved){
      const help=a.candidate?.handoff;
      out+=`<details ${help?'open':''}><summary>Director · check and repair each angle</summary>
        <label><input type="checkbox" data-field="localOnly" ${help?.local_only===false?'':'checked'}>Local only · try another installed image model if needed</label>
        <p class="muted">Clear this option to receive a copyable prompt if local attempts fail. You choose what to share.</p>`;
      if(help){
        out+=`<h4>${esc(help.role)}</h4>${image(a.candidate)}<p>${esc(help.reason)}</p>${modelPicker('image')}`;
        if(help.prompt)out+=`<label>Prompt for ChatGPT or another image tool<textarea readonly rows="6" data-handoff>${esc(help.prompt)}</textarea></label>
          <button type="button" data-copy-prompt>Copy prompt</button><p>${a.candidate.views.length?'Use the completed front view below as the identity reference. ':''}Save the returned image locally and enter its path below.</p>`;
        out+='<label>Replacement image path for this angle<input data-field="replacement"></label>';
        out+=a.candidate.views.map(v=>`<div>${esc(v.role)}${image(v)}</div>`).join('');
      }
      out+=button('asset_image',help?'Check replacement or retry locally':'Direct character views',a.id,'data-assisted="yes"')+'</details>';
    }
    if(a.candidate&&!a.candidate.handoff)out+=`<h4>Candidate — not yet approved</h4>${image(a.candidate)}${(a.candidate.views||[]).map(v=>`<div><small>${esc(v.role)}</small>${image(v)}</div>`).join('')}${button('approve_asset_candidate',a.candidate.views?'Accept complete design set':'Use this candidate view',a.id)}`;
    if(p.mode==='dialogue'&&a.kind==='character')out+=`<label>Voice audition text<input data-field="audition" value="${esc(a.voice_profile?.audition_line||'This is my voice. I am ready to tell this story.')}"></label>${button('voice_sample','Generate voice audition',a.id)}${audio(a.voice_sample)}${a.voice_sample?.voice_check&&!a.voice_sample.voice_check.ok?`<p class="muted"><b>Voice check warning:</b> ${esc(a.voice_sample.voice_check.warning)}</p>`:''}${a.voice_sample?button('approve_voice','Approve this voice',a.id):''}`;
    if(a.kind==='character'&&a.form!=='shadow'){
      const sm=a.singing_model||{};
      out+=`<details><summary>Singing Voice Model (SVC) · ${sm.backend?`${esc(sm.backend)} locked`:'Not bound'}</summary><p class="muted">Bind a permanent RVC v2 singing checkpoint (.pth + optional .index) or zero-shot Seed-VC using this character's voice WAV so they sing in their own voice across episodes.</p><div class="row"><label>Backend<select data-svc="backend">${['seed_vc','rvc','comfy_svc'].map(v=>`<option value="${v}" ${(sm.backend||'seed_vc')===v?'selected':''}>${v}</option>`).join('')}</select></label><label>Default pitch shift<select data-svc="pitch_shift"><option value="auto" ${(sm.pitch_shift??'auto')==='auto'?'selected':''}>Auto</option>${[0,2,-2,4,-4,12,-12].map(v=>`<option value="${v}" ${sm.pitch_shift===v?'selected':''}>${v>0?'+'+v:v} st</option>`).join('')}</select></label></div><label>RVC model path (.pth, required for rvc)<input data-svc="model_path" value="${esc(sm.model_path||'')}"></label><label>RVC index path (.index, optional)<input data-svc="index_path" value="${esc(sm.index_path||'')}"></label><label>Voice reference WAV (for seed_vc if not already locked above)<input data-svc="reference_path" value="${esc(sm.reference_path||'')}"></label>${button('set_singing_model','Save singing voice model',a.id)}</details>`;
    }
    out+='</fieldset>';
    out+=a.approved?`<button disabled>Published · v${esc(a.approved.version)}</button>`:button('approve_asset','Publish design',a.id);
    const performer=p.assets[p.performance_roles?.[a.id]?.body];
    if(p.preparation?.some(it=>it.id===a.id&&it.fixed_shadow)){
      out+='<p>Approved shadow · Reuse saved projection and outline directly.</p>'+image(p.shadow_designs[a.id].preview);
    }else if(performer?.approved){
      out+='<p>Performed by '+esc(performer.name)+' · Shared identity. No separate training.</p>';
    }else if(['character','location','prop'].includes(a.kind)&&a.approved){
      const training=a.lora_training||{},trigger=training.trigger||'studio_'+a.id,trainingFamily=training.family||p.trainer_status?.default_family||'flux2_klein_4b';
      const kindTitle=a.kind==='location'?'场景地点 LoRA 训练 (Location LoRA)':a.kind==='prop'?'道具 LoRA 训练 (Prop LoRA)':'角色 LoRA 训练 (Character LoRA)';
      out+=`<details data-study-panel="${esc(a.id)}"><summary>${kindTitle} · ${a.active_lora?'已绑定版本 · Active':training.dataset_reviewed?'训练集已保存 · Dataset saved':'未发布 · Inactive'}</summary><p class="muted">${p.trainer_status?.ready?'训练器已安装':'训练器尚未就绪'} · 训练与图像生成共用队列。至少选择 ${a.kind==='character'?5:4} 张审核通过的单视角参考图。请排除拼图、变形脸和场景不一致的图片。</p><label>模型架构<select data-train="family"><option value="flux2_klein_4b" ${trainingFamily==='flux2_klein_4b'?'selected':''}>FLUX.2 Klein 4B</option><option value="flux3" ${trainingFamily==='flux3'?'selected':''}>FLUX 3 Image Klein</option></select></label><label>唯一触发词<input data-train="trigger" value="${esc(trigger)}"></label><div class="row"><label>Steps<input type="number" data-train="steps" min="1" max="4000" value="${training.steps||1000}"></label><label>Rank<select data-train="rank">${[4,8,16,32].map(v=>`<option ${v===(training.rank||16)?'selected':''}>${v}</option>`).join('')}</select></label><label>Resolution<select data-train="resolution">${[512,768,1024].map(v=>`<option ${v===(training.resolution||512)?'selected':''}>${v}</option>`).join('')}</select></label></div>`;
      if(a.kind!=='prop')out+=button('reference_views','Generate another set of views',a.id);
      if(a.kind==='character'&&a.form!=='shadow'&&!a.approved.design_spec?.species&&a.approved.images?.some(v=>['identity_photo','face_closeup'].includes(v.role))){
        out+='<p>Optional character studies · keep costume changes separate from the neutral identity set.</p><div class="row">'+
          [['body','Full body'],['hair','Hair up'],['glasses','Glasses'],['qipao','Qipao'],['wrap','Ivory wrap'],['silhouette','Shadow'],['latin','Latin dance'],['nightgown','Satin nightgown']].map(([look,label])=>
            button('reference_views',label,a.id,'data-look="'+look+'"')).join('')+'</div>';
      }
      const {minimum,options,recommended,title:subject,note,screened}=trainingOptions(p,a);
      const count=options.filter(v=>v.selected).length;
      out+='<h4>Review images · '+esc(subject)+'</h4><p>'+esc(note)+'</p>'+
        '<p>'+(training.images?'Saved choices restored.':'Eligible generated views start checked. Original references are optional.')+
        ' Open a photo to inspect it. Remove any inconsistent views. Check the save button for the current training mode.</p>'+
        '<div class="row"><button type="button" data-pick="suggested">Use '+(screened?'recommended views':'angle suggestions')+' ('+recommended+')</button>'+
        '<button type="button" data-pick="generated">Select all eligible generated views</button><button type="button" data-pick="none">Clear selection</button></div>'+
        '<p class="training-count" aria-live="polite" data-training-count data-minimum="'+minimum+'">'+selectionText(count,minimum)+'</p><div class="training-grid">';
      const excluded=[];
      for(const choice of options){
        const {ref,code,generated,suggested,selected,saved,reason}=choice;
        const title=code+' · '+(ref.role||'reference').replaceAll('_',' ');
        const url=esc(mediaUrl(ref.path));
        if(choice.excluded){
          excluded.push(`<p><input type="checkbox" disabled aria-label="Excluded"><a target="_blank" rel="noopener" href="${url}">${esc(title)} ↗</a> · ${esc(choice.excluded)}</p>`);
          continue;
        }
        const badge=suggested?(choice.screened?'Recommended':'Angle suggestion'):generated?'Eligible · check':'Original or imported';
        out+=`<div class="card" data-training-image="${esc(ref.path)}"><strong class="${suggested?'success':'muted'}" data-advice>${badge}</strong><a class="training-preview" target="_blank" rel="noopener" href="${url}"><img loading="lazy" src="${url}" alt="${esc(subject+' '+title)}"><span>${esc(title)} ↗</span></a><label class="training-pick"><input type="checkbox" data-hash="${esc(ref.sha256)}" data-training-selected ${selected?'checked':''} ${generated?'data-generated':''} ${suggested?'data-suggested':''}>Include in dataset · 选择此图</label><small data-training-size></small>${reason?'<p>'+esc(reason)+'</p>':''}<label>训练描述（须包含触发词）<textarea data-training-caption rows="3">${esc(saved?.caption||trigger+', '+(ref.study_description||a.description)+', '+ref.role.replaceAll('_',' '))}</textarea></label></div>`;
      }
      out+='</div>';
      if(excluded.length)out+='<details><summary>Excluded · '+excluded.length+'</summary>'+excluded.join('')+'</details>';
      out+=`<p>Confirm that you reviewed all selected single views for identity, structure and defects.</p>${button('save_lora_dataset','Confirm review &amp; save dataset · 确认并保存',a.id,count>=minimum&&count<=100?'class="primary"':'disabled class="primary"')}${button('train_lora','加入 LoRA 训练队列',a.id,p.trainer_status?.ready&&training.dataset_reviewed?'':'disabled')}<label>导入额外单视角训练图（文件路径）<input data-field="training_path"></label>${button('import_training_image','导入训练图',a.id)}<p class="muted">小于 200 steps 的运行仅用于训练器测试，不能发布。训练权重还必须在当前生成模型上生成四张独立测试图并审核。</p>`;
      if(a.active_lora)out+=`<p>已绑定：${esc(a.active_lora.trigger)} · ${esc(a.active_lora.family)} · ${esc(a.active_lora.job_id.slice(0,8))}</p>`;
      for(const run of a.lora_runs||[]){
        out+=`<article data-lora-run="${esc(run.job_id)}"><h4>${esc(run.family)} · ${run.steps} steps · ${esc(run.job_id.slice(0,8))}</h4>${button('evaluate_lora','生成四场景 LoRA 验收图',a.id)}${(run.evaluation?.images||[]).map(row=>`<div><small>${esc(row.test)}</small>${image(row)}</div>`).join('')}<label><input type="checkbox" data-lora-review="identity">四张图均保持批准的主体/场景身份</label><label><input type="checkbox" data-lora-review="anatomy">结构/人体无明显变形</label><label><input type="checkbox" data-lora-review="consistency">不同角度、光线和构图符合要求</label>${button('publish_lora','发布并绑定 LoRA',a.id,run.steps>=200&&run.evaluation?.adapter_graph_verified&&run.evaluation?.images?.length===4?'':'disabled')}<p class="muted">绑定后，使用此资产的未接受关键帧需重新生成和审核；已有已接受片段时禁止替换绑定。</p></article>`;
      }
      out+='</details>';
    }
    out+='</article>';
    if(a.approved)out+='</details>';
  }
  const reviseForSong=p.mode==='music'&&p.music.alignment?.approved&&!p.song_timing_current&&p.storyline?.length;
  out+='</div></section><section><h2>Scene Planning · visual direction &amp; continuity</h2>'+button(p.plan_approved||reviseForSong?'new_storyline_revision':'plan',p.plan_approved||reviseForSong?'Plan complete scenes · new revision':'Plan complete scenes');
  if(p.plan_history?.length)out+=`<details><summary>Previous plan revisions · ${p.plan_history.length} retained</summary>${p.plan_history.map((entry,index)=>`<details><summary>Revision ${entry.revision||index+1} · ${(entry.storyline?.length?entry.storyline:entry.shots||[]).length} shots ${entry.plan_approved?'· previously approved':''}</summary><textarea rows="10" readonly>${esc(JSON.stringify(entry,null,2))}</textarea></details>`).join('')}</details>`;
  if(p.storyline?.length){
    const total=p.storyline.reduce((sum,row)=>sum+row.duration,0),approved=p.storyline.filter(row=>row.approved).length;
    out+=`<p>${p.storyline.length} scenes · ${total.toFixed(2)} seconds · ${approved} approved. Every scene locks Story beats, emotional Beat, Camera &amp; Angle, Look, Atmosphere and Continuity before generation.</p>`;
    if(p.mode==='music'&&p.music.lyrics_applicable&&!p.song_timing_current)out+='<p class="muted">This plot has not been retimed to a reviewed vocal/lyric map. Complete the song-map review above, then replan its shot timing.</p>';
    out+=button('approve_storyline',p.storyline_approved?'Scene plan approved':'Approve entire scene plan','',p.storyline_approved?'disabled':'');
    if(p.storyline_approved&&p.shots.length<p.storyline.length)out+=button('detail_plan','Resume detailed shot planning');
    if(p.storyline_approved)out+='<details><summary>Approved scenes</summary>';
    out+='<div class="scene-plan-list">';
    for(const [sceneIndex,row] of p.storyline.entries()){
      const plan=row.scene_plan||{};
      const detailShot=p.shots.find(s=>s.id===row.id);
      const bibleScene=row.scene_bible?.number?p.bible?.scenes?.[row.scene_bible.number]:null;
      const thumb=detailShot?.keyframe||detailShot?.candidate_image||(row.scene_bible?.part===1?bibleScene?.image:null);
      out+=`<article class="scene-card" data-storyshot="${esc(row.id)}"><div class="scene-card-grid ${thumb?'':'no-thumb'}">
        ${thumb?`<div class="scene-thumb">${image(thumb)}<small>${esc(shotLabel(row.id))}</small></div>`:''}
        <div><div class="row"><h3>${esc(sceneHeading(row, sceneIndex))}</h3>
          <span class="pill">${formatClock(row.start)}–${formatClock(row.start+row.duration)} · ${row.duration.toFixed(1)}s</span>
          <span class="pill">${esc(row.relation)}</span>
          ${plan.beat?`<span class="pill beat-pill">${esc(plan.beat)}</span>`:''}
          <span class="pill">${row.approved?'Approved':'Needs review'}</span></div>
        <p class="muted">${esc(p.assets[row.location_id]?.name||row.location_id)} · ${row.cast.map(key=>esc(p.assets[key]?.name||key)).join(', ')||'No visible cast'}</p>
        ${row.script_excerpt?`<p class="muted"><b>Script beat:</b> ${esc(row.script_excerpt)}</p>`:''}
        ${row.lyric_text?`<p><b>Sung lyrics:</b> ${esc(row.lyric_text)}</p>`:''}${row.song_sections?.length?`<p>${esc(row.song_sections.join(' / '))} · ${esc(row.vocal_state)}${row.vocal_gender&&row.vocal_gender!=='unknown'?` · ${esc(row.vocal_gender)} voice`:''}</p>`:''}
        <div class="scene-plan-fields">
          <label class="span-2">Story (numbered beats)<textarea data-plan="story" rows="2">${esc(plan.story||row.summary)}</textarea></label>
          <label>Beat (emotional intent)<input data-plan="beat" value="${esc(plan.beat||'')}"></label>
          <label>Summary (short beat)<input data-field="summary" value="${esc(row.summary)}"></label>
          <label>Camera &amp; Angle<textarea data-plan="camera" rows="2" placeholder="Shot size, angle, lens, framing, screen direction, camera movement">${esc(plan.camera||'')}</textarea></label>
          <label>Look (optical &amp; lighting)<textarea data-plan="look" rows="2" placeholder="Film/lens feel, key/fill/rim light direction, color temperature, shadows">${esc(plan.look||'')}</textarea></label>
          <label>Atmosphere<textarea data-plan="atmosphere" rows="2" placeholder="Surfaces, mist/weather, reflections, environmental depth">${esc(plan.atmosphere||'')}</textarea></label>
          <label>Continuity (entry, props &amp; exit)<textarea data-plan="continuity" rows="2" placeholder="Pose/prop carry-over, handedness, eyeline, exit cut motivation">${esc(plan.continuity||'')}</textarea></label>
        </div>
        <details><summary>Edit location, cast and references</summary><label>Location<select data-field="location_id">${Object.values(p.assets).filter(a=>a.kind==='location'&&a.approved).map(a=>`<option value="${esc(a.id)}" ${row.location_id===a.id?'selected':''}>${esc(a.name)}</option>`).join('')}</select></label><label>Visible characters (Ctrl / Cmd to select several)<select data-field="cast" multiple>${Object.values(p.assets).filter(a=>a.kind==='character'&&a.approved).map(a=>`<option value="${esc(a.id)}" ${row.cast.includes(a.id)?'selected':''}>${esc(a.name)}</option>`).join('')}</select></label><label>Visual references · maximum four including location and cast<select data-field="asset_ids" multiple>${Object.values(p.assets).filter(a=>a.approved).map(a=>`<option value="${esc(a.id)}" ${row.asset_ids.includes(a.id)?'selected':''}>${esc(a.name)} (${esc(a.kind)})</option>`).join('')}</select></label><label>Relation<select data-field="relation">${['new_scene','cut','continue'].map(value=>`<option ${row.relation===value?'selected':''}>${value}</option>`).join('')}</select></label></details>
        <div class="row">${button('edit_storyline_shot','Save scene direction',row.id)}${button('approve_storyline_shot',row.approved?'Approved':'Approve scene',row.id,row.approved?'disabled':'')}</div>
        <label>AI revision note<textarea data-field="notes" rows="2" placeholder="Describe how this scene's angle, action or look should change while keeping its timeline slot"></textarea></label>${button('replace_storyline','AI replace this scene',row.id)}
        </div></div></article>`;
    }
    out+='</div>';
    if(p.storyline_approved)out+='</details>';
  }else out+='<p class="muted">Generate the complete scene plan, then review, refine or approve each scene before rendering keyframes and video.</p>';
  out+='</section><section><h2>Detailed production shots</h2>';
  if(p.shots.length){
    const planned=p.shots.reduce((total,s)=>total+s.duration,0),musicDuration=p.music?.prepared?.analysis?.duration;
    out+=`<p>${p.shots.length} shots · ${planned.toFixed(2)} seconds planned${p.mode==='music'&&musicDuration?` of ${Number(musicDuration).toFixed(2)} seconds of music`:''}.</p>`;
    if(p.mode==='music'&&musicDuration&&planned<musicDuration-.5)out+='<p class="muted">Partial preview · review story and music coverage before approving this draft.</p>';
    out+=`<details><summary>Review / edit structured shot plan</summary><p class="muted">Edits are validated for approved assets, duration, speakers and continuity. Approved plans are frozen.</p><textarea id="planJson" rows="20">${esc(JSON.stringify({shots:p.shots.map(s=>Object.fromEntries(['id','relation','duration','asset_ids','image_prompt','motion_prompt','dialogue','incoming','outgoing',...(s.scene_plan?['scene_plan']:[])].map(k=>[k,s[k]])))},null,2))}</textarea>${button('save_plan','Save edited plan')}</details>${button('approve_plan',p.plan_approved?'Plan approved':'Approve this shot plan')}`;
  }
  out+='</section>';
  if(p.shots.length)out+=`<section><h2>Keyframe queue</h2>${button('queue_keyframes','Queue all approved keyframes')}<p class="muted">Adds missing keyframes to the existing queue in shot order. Existing images and queued jobs are skipped. Continuing shots wait for their preceding accepted clip.</p></section>`;
  for(const [shotIndex,s] of p.shots.entries()){
    if(s.accepted)out+=`<details><summary>${esc(shotLabel(s.id))} · Accepted clip</summary>`;
    const needsPrevious=s.relation==='continue'&&shotIndex>0&&!p.shots[shotIndex-1].accepted;
    const planReady=!!s.planning_approved;
    const shotStart=p.shots.slice(0,shotIndex).reduce((sum,row)=>sum+Number(row.duration),0);
    const alignedBeat=p.storyline?.find(row=>row.id===s.id);
    out+=`<section data-shot="${esc(s.id)}"><div class="row"><h2>${esc(shotLabel(s.id))}</h2><span class="pill">${esc(s.relation)} · ${s.duration}s</span><span class="pill">${s.planning_approved?'Shot plan approved':'Shot plan needs review'}</span><span class="pill">${s.accepted?'Accepted':'Awaiting production/review'}</span></div>${renderSceneTags(s.scene_plan||alignedBeat?.scene_plan)}<p>${esc(s.motion_prompt)}</p><pre>${esc(s.dialogue.map(l=>`${p.assets[l.speaker_id]?.name}: ${l.text}`).join('\n'))}</pre>${button('approve_shot_plan',s.planning_approved?'Shot plan approved':'Approve this shot plan',s.id,s.planning_approved?'disabled':'')}`;
    out+=`<p class="muted">${p.mode==='music'?'Song interval':'Timeline'}: ${shotStart.toFixed(2)}–${(shotStart+Number(s.duration)).toFixed(2)} seconds${alignedBeat?.lyric_text?` · Aligned lyric: ${esc(alignedBeat.lyric_text)}`:''}</p>`;
    out+=`<details><summary>Edit this shot's generation prompts</summary><label>Image prompt<textarea data-field="image_prompt" rows="4">${esc(s.image_prompt)}</textarea></label><label>Motion prompt<textarea data-field="motion_prompt" rows="3">${esc(s.motion_prompt)}</textarea></label>${button('edit_shot_prompts','Save shot prompt edits',s.id)}</details>`;
    out+=`<details><summary>Adjust timing / dialogue before accepting this clip</summary><label>Duration in seconds (1–8)<input data-field="duration" type="number" min="1" max="8" step="0.25" value="${s.duration}"></label><label>Dialogue JSON (speaker_id and text)<textarea data-field="dialogue" rows="4">${esc(JSON.stringify(s.dialogue,null,2))}</textarea></label><p class="muted">Rebuilds audio and unaccepted clips from here onward; approved character voices stay fixed.</p>${button('adjust_timing','Save timing / dialogue change',s.id)}</details>`;
    out+=`<p class="muted">Approve this shot to prepare its audio and keyframe; other shot plans can remain unapproved.${needsPrevious?' This continuing shot needs the preceding accepted clip for its starting frame.':''}</p>`;
    out+=button('shot_audio','Prepare locked dialogue / music audio',s.id,planReady?'':'disabled')+audio(s.audio);
    out+=button('shot_image','Generate shot keyframe',s.id,planReady&&!needsPrevious?'':'disabled')+image(s.candidate_image);
    if(s.candidate_image){
      const quality=s.candidate_image.quality||{decision:'not_checked',reason:'This older keyframe has not been visually checked.'};
      out+=`<p class="${quality.decision==='repair'?'error':'muted'}">Keyframe quality: ${esc(quality.decision)} · ${esc(quality.reason||'Automated review is advisory; inspect the image before approval.')}</p>${quality.issues?.length?`<ul>${quality.issues.map(issue=>`<li>${esc(issue.category)}: ${esc(issue.detail)}</li>`).join('')}</ul>`:''}<label><input type="checkbox" data-image-quality>I checked identity, facial anatomy, number of characters, clothing and expression against the references</label>`;
      out+=button('approve_image',s.keyframe_review_current?'Keyframe approved':s.keyframe?'Review keyframe again':'Approve keyframe',s.id,quality.decision==='repair'?'disabled':'');
    }
    out+=button('shot_video','Render clip',s.id,planReady&&!needsPrevious&&s.keyframe_review_current&&s.audio?'':'disabled');
    if(s.candidate_video){
      out+=`<video controls preload="metadata" src="${esc(mediaUrl(s.candidate_video.path))}"></video><div class="reviewFrames">${s.candidate_video.review_frames.map(image).join('')}</div><pre>${esc(JSON.stringify(s.candidate_video.checks,null,2))}</pre>`;
      out+=button('review','Run configured visual review',s.id);
      if(s.candidate_video.machine_review)out+=`<pre>${esc(JSON.stringify(s.candidate_video.machine_review,null,2))}</pre>`;
      out+=`<label><input type="checkbox" data-review="identity">Same character, outfit, props and location</label><label><input type="checkbox" data-review="boundary">Action and incoming/outgoing continuity match the plan</label><label><input type="checkbox" data-review="audio">Voice/music and dialogue timing are acceptable</label>`;
      out+=`<details><summary>Expected outgoing state — confirm against the video</summary><pre>${esc(JSON.stringify(s.outgoing,null,2))}</pre></details>`;
      out+=`<label>Review / repair notes<textarea data-field="notes" rows="3">${esc(s.repair_notes)}</textarea></label>${button('approve_video','Accept clip',s.id)}${button('reject_video','Reject; record correction for retry',s.id)}`;
    }
    out+='</section>';
    if(s.accepted)out+='</details>';
  }
  const release=p.release_audit;
  out+=`<section><h2>Release quality gate</h2><p>${release?.ready?'All clips have current recorded reviews. Ready to assemble.':`${release?.issues?.length??p.shots.length} clips need review or correction before release.`}</p><p class="muted">Generated does not mean quality approved. Reviews are tied to the exact file, prompts, keyframe and audio. Changes invalidate the review. An unavailable automatic reviewer is never counted as a pass.</p>${release?.issues?.length?`<details><summary>Release blockers</summary><ul>${release.issues.map(issue=>`<li>${esc(shotLabel(issue.shot_id))}: ${esc(issue.reason)}</li>`).join('')}</ul></details>`:''}${softwareCreditFields('release')}${button('export','Export film & production manifest','',release?.ready?'':'disabled')}${p.export?`<video controls src="${esc(mediaUrl(p.export.path))}"></video><a href="${esc(mediaUrl(p.export.manifest_path))}">Production manifest</a>`:''}</section>`;
  $('#production').innerHTML=out+'</details>';
  showBatch();
  showScreening(p);
  const draft=sessionStorage.getItem('design-draft-'+current);
  if(draft){try{const values=JSON.parse(draft),form=document.querySelector('[data-newasset]');for(const [key,value] of Object.entries(values)){const field=form.querySelector(`[data-field="${key}"]`);if(field)field.value=value;}form.open=true;}catch{sessionStorage.removeItem('design-draft-'+current);}}
}
function drawJobs(jobs,screening){
  const pending=jobs.filter(j=>j.status==='queued');
  const running=jobs.filter(j=>j.status==='running');
  const uncertain=jobs.filter(j=>j.status==='uncertain');
  if(submittedJob?.project===current){
    let job=jobs.find(j=>j.id===submittedJob.id);
    const newer=job&&jobs.find(j=>j.kind===job.kind&&j.payload.target===job.payload.target&&j.created>job.created);
    if(newer){job=newer;submittedJob.id=newer.id;}
    if(job?.kind==='direct'){
      submittedJob=null;
      notice('');
    }else if(job){
      const label=`${job.kind}${job.payload.target?' · '+shotLabel(job.payload.target):''} · request ${job.id.slice(0,8)}`;
      const states={queued:`Waiting: ${label}${job.queue_position?' · queue position '+job.queue_position:''}.`,running:`Running: ${label}. It has left the waiting queue.`,completed:`Completed: ${label}. The result is ready for review.`,failed:`Failed: ${label}. ${job.error}`,uncertain:`Needs reconciliation: ${label}. ${job.error}`,cancelled:`Cancelled: ${label}.`};
      notice(states[job.status]||`${label}: ${job.status}`,['failed','uncertain'].includes(job.status));
    }else notice('The submitted request is not present in this production’s job history. Refresh to check its status.',true);
  }
  const active=jobs.find(j=>j.status==='running')||pending[pending.length-1];
  const elapsed=j=>{const seconds=Math.max(0,Math.floor(Date.now()/1000-j.created));return `${Math.floor(seconds/60)}m ${seconds%60}s since queued`;};
  $('#activity').innerHTML=active?`<b>${esc(active.kind)} · ${esc(active.status)}</b> · ${elapsed(active)}<p>Server checked at ${esc(new Date().toLocaleTimeString())}. ${active.progress?.completed_steps==null?'Waiting for progress from the worker.':''}</p><a href="#jobs">View job status and errors ↓</a>`:`<b>No queued or running jobs.</b> · Server checked at ${esc(new Date().toLocaleTimeString())}<a href="#jobs"> · View job history ↓</a>`;
  const priority=j=>j.status==='running'?0:j.status==='queued'?1:2;
  const ordered=[...jobs].sort((a,b)=>priority(a)-priority(b)||(priority(a)<2?a.created-b.created:b.created-a.created));
  const isActive=j=>['running','queued','uncertain'].includes(j.status);
  const history=ordered.filter(j=>!isActive(j));
  const card=j=>`<article class="card"><b>${esc(j.kind)}</b> · ${esc(j.status)}${j.status==='queued'?` · ${j.queue_position?`waiting #${j.queue_position}`:'paused'}`:''} · ${esc(renderedProject?.assets?.[j.payload.target]?.name||shotLabel(j.payload.target))} · request ${esc(j.id.slice(0,8))}<p>${esc(j.error)}</p>${j.status==='queued'?button('cancel_job','Remove from queue',j.id):''}${j.status==='uncertain'?`<button data-reconcile="${esc(j.id)}">Check for completed result</button><p>If no result can be recovered, check ComfyUI and any planning process before resolving.</p><button data-resolve="${esc(j.id)}">I checked: this job is no longer running</button>`:''}</article>`;
  const open=$('#jobHistory')?.open;
  const directorJob=ordered.find(j=>j.id===screening?.id&&isActive(j));
  const details=$('#directorJob')?.open;
  $('#jobs').innerHTML='<h2>Jobs</h2>'+ordered.filter(j=>isActive(j)&&j!==directorJob).map(card).join('')+
    (directorJob?`<details id="directorJob" ${details?'open':''}><summary>Director job details · ${esc(directorJob.status)}</summary>${card(directorJob)}</details>`:'')+
    `<details id="jobHistory" ${open?'open':''}><summary>Job history · ${history.length}</summary>${history.map(card).join('')}</details>`;
  $('#activity').insertAdjacentHTML('beforeend',`<p><b>${running.length} running · ${pending.length} waiting${uncertain.length?' · '+uncertain.length+' needs reconciliation':''}</b>. ${!running.length&&!pending.length?'Work is finished or needs review; check the job history below.':''} <a href="#jobs">View queue and history</a></p>`);
  if(active?.progress?.completed_steps!=null){const progress=active.progress;$('#activity').insertAdjacentHTML('beforeend',`<p>${esc(shotText(progress.stage))} · ${progress.completed_steps} / ${progress.total_steps} steps${progress.percent!=null?' · '+progress.percent+'%':''}</p>`);}
  else if(active?.progress){const progress=active.progress;$('#activity').insertAdjacentHTML('beforeend',Number.isFinite(progress.completed_seconds)?`<p>${esc(shotText(progress.stage))}${progress.total_seconds?' · '+progress.completed_seconds+' / '+progress.total_seconds+' seconds processed':''}${progress.percent!=null?' · '+progress.percent+'% of this phase':''}</p>`:`<p>${esc(shotText(progress.stage))} · ${progress.completed_shots} / ${progress.total_shots} validated shots${['storyline','detailed_shots'].includes(progress.stage)?' · '+Math.floor(100*progress.completed_shots/progress.total_shots)+'%':''}</p>`);}
  for(const job of jobs.filter(j=>j.log_tail))$('#jobs').insertAdjacentHTML('beforeend',`<details><summary>LoRA training log · ${esc(job.payload.target)} · ${esc(job.id.slice(0,8))}</summary><pre>${esc(job.log_tail)}</pre></details>`);
  for(const job of jobs.filter(j=>j.kind==='train_lora'&&j.status==='running'))$('#jobs').insertAdjacentHTML('beforeend',button('stop_lora_training','停止训练 · '+job.id.slice(0,8),job.id));
  $('#jobs h2').textContent=`Job queue · ${running.length} running · ${pending.length} waiting`;
  $('#activity').hidden=!!screening&&(!active||active.kind==='direct');
}
function drawAssetStatus(jobs){
  for(const card of document.querySelectorAll('[data-asset]')){
    const job=jobs.find(j=>j.kind==='asset_image'&&j.payload.target===card.dataset.asset);
    const status=card.querySelector('[data-generation-status]');
    if(!status||!job)continue;
    status.className=job.status==='failed'?'error':'muted';
    let text=`Latest generation: ${job.status} · request ${job.id.slice(0,8)}.`;
    if(['queued','running'].includes(job.status))text+=' New design is not ready yet. Any image below is the previous candidate. You do not need to accept it.';
    if(job.status==='completed')text+=' New candidate ready for review; it has not been automatically accepted.';
    if(job.status==='failed')text+=job.error.includes('Project inputs changed')?' Answers or design inputs changed while generating, so the new result was not applied. Any image below is the previous candidate. Generate again to use the current saved inputs.':` ${job.error}`;
    status.textContent=text;
  }
}
async function refresh(force=false){
  checkConnection();
  if(!current){$('#chatToggle').hidden=true;toggleChat(false);return;}
  const requested=current;
  try{ const data=await api('/api/project?id='+current);
    if(requested!==current)return;
    trainingJobs=data.jobs.filter(j=>['train_lora','evaluate_lora'].includes(j.kind)&&['running','queued','uncertain'].includes(j.status));
    drawJobs(data.jobs,data.project.screening);
    const listening=[...document.querySelectorAll('audio,video')].some(player=>!player.paused&&!player.ended);
    const session=data.project.screening;
    const layout=s=>s?.id+'-'+(s?.status==='completed'||s?.status==='failed'?s.status:'active');
    if(force||(!listening&&(layout(renderedProject?.screening)!==layout(session)||
       (lastDrawn!==data.project.revision&&!document.activeElement?.matches('input,textarea,select')))))draw(data.project);
    else showScreening(data.project);
    const running=data.jobs.find(j=>j.kind==='direct'&&['queued','running','uncertain'].includes(j.status));
    const progress=running?.progress;
    if($('#directorProgress'))$('#directorProgress').textContent=running?(progress?`${shotText(progress.stage)} · ${progress.completed_shots} / ${progress.total_shots} clips passed`:running.status):'';
    for(const b of document.querySelectorAll('.director button[data-action]'))b.disabled=!!running&&b.dataset.action!=='resume_director';
    if($('#retake'))$('#retake').onchange=e=>{$('#directorFilm').currentTime=Number(e.target.selectedOptions[0].dataset.start);};
    drawAssetStatus(data.jobs);
    showTrainingQueue();
  }catch(error){notice(error.message,true);$('#activity').textContent='Connection lost: live job status is unavailable. '+error.message;}
}
$('#copyBible').onclick=async()=>{
  const response=await fetch('/ChatGPT-Project-Instructions.md');
  if(!response.ok)return notice('Could not load the project instructions.',true);
  const bibleInstructions=await response.text();
  try{await navigator.clipboard.writeText(bibleInstructions);notice('Bible instructions copied. Paste them into ChatGPT with your story and pictures.');}
  catch{
    const field=document.createElement('textarea');
    field.value=bibleInstructions;field.rows=12;field.readOnly=true;
    $('#copyBible').after(field);field.select();notice('Press Ctrl+C to copy the selected instructions.');
  }
};
let reviewedFile=null;
async function uploadBible(file,metadata){
  if(file.size>32*1024*1024)throw Error('Choose a bible under 32 MB.');
  const header=new TextEncoder().encode(metadata?JSON.stringify(metadata):'');
  const response=await fetch(metadata?'/api/create-bible':'/api/bible-preview',{
    method:'POST',body:new Blob([header,file]),headers:{'X-Studio-Token':token,'X-Metadata-Length':String(header.length)}
  });
  const result=await response.json();
  if(!response.ok)throw Error(result.error||'Could not import the bible.');
  return result;
}
function biblePreview(doc){
  const pictures=entry=>entry.images.map(src=>`<img src="${esc(src)}" alt="${esc(entry.name)}">`).join('');
  const planLines=plan=>{
    if(!plan)return '';
    return ['beat','camera','look','atmosphere','continuity'].filter(k=>plan[k]).map(k=>`<small><b>${k}:</b> ${esc(plan[k])}</small>`).join('<br>');
  };
  const scriptNote=doc.script?.chapters?.length?`<p class="success">Script detected: ${doc.script.chapters.length} chapter(s) · ${doc.script.text.length.toLocaleString()} characters · auto-splits into atomic scenes.</p>`:'';
  const continuityNote=doc.continuity?.continuity_note?`<p class="muted">Incoming continuity: ${esc(doc.continuity.continuity_note)}</p>`:'';
  return `<p>${esc(doc.style)}</p>${scriptNote}${continuityNote}<div class="bible-grid">
    ${Object.values(doc.assets).map(a=>`<article><b>${esc(a.name)}</b> · ${esc(a.form==='shadow'?'shadow':a.kind)}
      <div>${pictures(a)||'Text only · draft'}</div><p>${esc(a.description)}</p></article>`).join('')}
    ${Object.entries(doc.scenes).map(([number,s])=>`<article><b>Scene ${number} · ${esc(s.name)}</b>${s.timing?`<p>${s.timing.start.toFixed(2)}–${s.timing.end.toFixed(2)} s · ${s.timing.clips} clip(s)</p>`:""}<div>${pictures(s)}</div>
      ${s.images.length?(s.use==='start'?'Animate this still':'Guide the composition'):'Direction only'}<p>${esc(s.scene_plan?.story||s.fields.motion)}</p>${planLines(s.scene_plan)}</article>`).join('')}
    ${doc.titles.map(t=>`<article><b>${esc(t.text)}</b><p>${t.start}–${t.end} s · ${esc(t.look)}</p></article>`).join('')}
    </div>`;
}
$('#bibleFile').onchange=async event=>{
  const input=event.target,file=input.files[0],form=input.form;
  reviewedFile=null;$('#prepareViewsRow').hidden=true;$('#publishBible').hidden=true;$('#publishReferences').checked=false;
  $('#biblePreview').textContent=file?'Reading pictures and direction…':'';
  if(!file)return;
  try{
    const doc=await uploadBible(file);
    if(file!==input.files[0])return;
    for(const key of ['title','story','mode','lyrics','music_prompt'])form.elements[key].value=doc[key];
    if(doc.script?.text&&$('#scriptText'))$('#scriptText').value=doc.script.text;
    form.elements.lyrics_applicable.value=doc.lyrics?'yes':'no';
    $('#musicIntake').hidden=doc.mode!=='music';
    $('#biblePreview').innerHTML=biblePreview(doc);
    $('#publishBible').hidden=false;$('#prepareViewsRow').hidden=false;
    reviewedFile=file;
  }catch(error){if(file===input.files[0])$('#biblePreview').textContent=error.message;}
};
$('#scriptFile')?.addEventListener('change',async event=>{
  const file=event.target.files?.[0];if(!file)return;
  if(file.size>2*1024*1024)return notice('Choose a script or novel text file up to 2 MB.',true);
  const text=await file.text();
  if($('#scriptText'))$('#scriptText').value=text.slice(0,200000);
  notice(`Loaded ${file.name} (${text.length.toLocaleString()} characters).`);
});
$('#create').addEventListener('submit',async event=>{
  event.preventDefault();
  const form=event.currentTarget,f=new FormData(form),file=$('#bibleFile').files[0];
  if(file&&file!==reviewedFile)return notice('Wait for a valid bible preview before creating the production.',true);
  const story=String(f.get('story')||''), scriptText=String(f.get('script_text')||'').trim();
  if(!story.trim()&&!scriptText)return notice('Provide a story synopsis or paste a script / novel before creating the production.',true);
  const workflow=studioMode();
  const data={title:f.get('title'),story,script_text:scriptText,mode:f.get('mode'),workflow_mode:workflow,publish_references:$('#publishReferences').checked,prepare_views:workflow==='simple',preparation_required:workflow==='simple'||$('#prepRequired').checked,
    music:{source:f.get('music_source'),lyrics_applicable:f.get('lyrics_applicable')==='yes',lyrics:f.get('lyrics'),input_path:f.get('music_path'),generation_prompt:f.get('music_prompt')}};
  const submit=form.querySelector('[type=submit]');
  submit.disabled=true;
  try{
    const r=file?await uploadBible(file,data):await api('/api/create',data);
    current=r.project.id;globalThis.localStorage?.setItem('studio-project',current);$('#newProject').open=false;
    if(file){form.reset();$('#prepareViewsRow').hidden=true;reviewedFile=null;$('#biblePreview').textContent='';$('#publishBible').hidden=true;$('#musicIntake').hidden=true;}
    await projects();await refresh(true);notice('Production created.');
    if(workflow==='simple'&&!r.project.autobuild)await setStudioMode('simple');
  }catch(error){notice(error.message,true);}
  finally{submit.disabled=false;}
});
$('#create select[name=mode]').onchange=event=>{$('#musicIntake').hidden=event.target.value!=='music';};
$('#projects').onchange=async event=>{
  submittedJob=null;notice('');current=event.target.value;lastDrawn=0;
  globalThis.localStorage?.setItem('studio-project',current);
  $('#newProject').open=!current;
  for(const id of ['#activity','#production','#jobs'])$(id).innerHTML='';
  await refresh(true);
};
$('#refresh').onclick=()=>refresh(true);
const readScenePlan=card=>Object.fromEntries([...card.querySelectorAll('[data-plan]')].map(el=>[el.dataset.plan,el.value]));
document.addEventListener('click',async event=>{
  const b=event.target.closest('button');if(!b)return;
  if(b.hasAttribute('data-ask-director')||b.hasAttribute('data-confirm-director')){
    b.disabled=true;
    try{await askDirector(b.hasAttribute('data-confirm-director'));}finally{b.disabled=false;}
    return;
  }
  if(b.hasAttribute('data-retry-preview')){
    const img=b.parentElement.querySelector('img');
    img.dataset.attempt='0';
    retryPreview(img);
    return;
  }
  if(b.hasAttribute('data-start-set')){
    const target=b.closest('.training-queue').querySelector('[data-ready-sets]').value;
    if(studyPanel(target)?.querySelector('[data-action="train_lora"]')?.disabled)return reportQueue('Save your edits before training.');
    if(savedTargets(renderedProject,trainingJobs).some(it=>it.id===target))await trainingSequence([target]);
    return;
  }
  if(b.hasAttribute('data-hold-training')){
    return trainingSequence(trainingJobs.filter(j=>j.kind==='train_lora'&&j.status==='queued').map(j=>j.id),true);
  }
  if(b.dataset.guide){
    const area=b.dataset.guide;
    if(area==='design')openSection([...document.querySelectorAll('[data-asset]')].find(el=>el.dataset.asset===b.dataset.subject));
    else openSection($(({gallery:'#studyBoard',music:'#library',library:'#library',film:'.director'})[area]));
    return;
  }
  if(b.dataset.mode)return setStudioMode(b.dataset.mode);
  if(b.hasAttribute('data-train-saved'))return queueSaved();
  if(b.hasAttribute('data-save-gallery'))return saveGallery();
  if(b.dataset.galleryGroup){
    let count=0,sets=0;
    for(const panel of document.querySelectorAll('[data-study-panel]')){
      const id=panel.dataset.studyPanel;
      if(b.dataset.set?b.dataset.set!==id:renderedProject.assets[id].lora_training?.dataset_reviewed)continue;
      if(![...document.querySelectorAll('[data-gallery-count]')].some(el=>el.dataset.galleryCount===id))continue;
      selectTrainingGroup(panel,b.dataset.galleryGroup);
      count+=panel.querySelectorAll('[data-training-selected]:checked').length;
      sets++;
    }
    if(!b.dataset.set)for(const el of document.querySelectorAll('.gallery-actions [data-gallery-status]'))el.textContent=count+' selected across '+sets+' unsaved sets. Confirm and save the batch below.';
    return;
  }
  if(b.dataset.pick){
    selectTrainingGroup(b.closest('[data-study-panel]'),b.dataset.pick);
    return;
  }
  if(b.dataset.studyOpen){
    toggleChat(false);
    const panel=studyPanel(b.dataset.studyOpen);
    if(panel){
      for(let el=panel;el;el=el.parentElement)if(el.tagName==='DETAILS')el.open=true;
      panel.scrollIntoView({block:'start'});
    }
    return;
  }
  if(b.dataset.models){
    try{
      const names=(await api('/api/director-models'))[b.dataset.models]||[];
      const select=b.parentElement.querySelector('[data-model]');
      select.innerHTML='<option value="">Keep current model</option>'+names.map(n=>`<option>${esc(n)}</option>`).join('');
      const message=names.length>1?`${names.length} model files found. Choose one to use on resume.`:
        'No alternate model found. Retry with revised direction or install a compatible model and refresh the list.';
      b.parentElement.querySelector('[data-model-status]').textContent=message;
    }catch(error){notice(error.message,true);}
    return;
  }
  if(b.hasAttribute('data-copy-prompt')){
    const field=b.closest('details').querySelector('[data-handoff]');
    field.select();
    try{await navigator.clipboard.writeText(field.value);notice('Prompt copied.');}catch{notice('Press Ctrl+C to copy the selected prompt.');}
    return;
  }
  if(b.hasAttribute('data-seek')){
    const player=document.querySelector('[data-music-player] audio');
    if(player){
      const row=b.closest('[data-lyricid],[data-sectionid]');
      const start=Number(row?.querySelector('[data-start]')?.value??b.dataset.seek);
      try{
        if(!Number.isFinite(start)||start<0)throw Error('Enter a valid start time.');
        if(player.readyState===0)await new Promise((resolve,reject)=>{
          const cleanup=()=>{player.removeEventListener('loadedmetadata',loaded);player.removeEventListener('error',failed);};
          const loaded=()=>{cleanup();resolve();};
          const failed=()=>{cleanup();reject(Error('Could not load the song for playback.'));};
          player.addEventListener('loadedmetadata',loaded,{once:true});player.addEventListener('error',failed,{once:true});
          player.load();
        });
        player.currentTime=start;
        await player.play();
      }catch(error){notice(error.message,true);}
    }
    return;
  }
  if(b.hasAttribute('data-add-design')){const form=document.querySelector('[data-newasset]');form.open=true;form.scrollIntoView({behavior:'smooth',block:'start'});form.querySelector('[data-field=name]').focus();return;}
  if(b.hasAttribute('data-list-voices')){try{notice((await api('/api/voices')).voices.join('\n')||'No installed voices found.');}catch(e){notice(e.message,true);}return;}
  if(b.dataset.resolve){try{await api('/api/resolve',{job_id:b.dataset.resolve,confirmed_not_running:true});await refresh(true);}catch(e){notice(e.message,true);}return;}
  if(b.dataset.reconcile){try{await api('/api/reconcile',{job_id:b.dataset.reconcile});await refresh(true);}catch(e){notice(e.message,true);}return;}
  const action=b.dataset.action;if(!action)return;
  const target=b.dataset.target, container=b.closest('[data-asset],[data-shot],[data-newasset],[data-storyshot]');
  const field=name=>container?.querySelector(`[data-field="${name}"]`)?.value||'';
  let extra={};
  if(action==='preview_direction')extra={instruction:$('#cutInstruction').value.trim()};
  if(action==='set_preparation')extra={enabled:b.dataset.enabled==='true'};
  if(action==='apply_direction'&&$('#cutInstruction').value.trim()!==renderedProject.direction_preview?.instruction){
    notice('Preview your edited instruction before applying it.',true);return;
  }
  if(action==='set_script'){
    if(b.dataset.chapter)extra={active_chapter:Number(b.dataset.chapter)};
    else extra={script_text:$('#projectScriptText')?.value||''};
  }
  if(action==='create_next_chapter'&&b.dataset.chapter)extra={chapter_index:Number(b.dataset.chapter)};
  if(action==='save_series_vault')extra={series_name:$('#seriesVaultName')?.value.trim()||''};
  if(action==='import_series_vault')extra={series_id:$('#seriesVaultSelect')?.value||''};
  if(action==='save_ost_theme')extra={name:$('#ostNewName')?.value.trim()||'',mood:$('#ostNewMood')?.value.trim()||'cinematic',instruments:$('#ostNewInstruments')?.value.trim()||'',prompt:$('#ostNewPrompt')?.value.trim()||''};
  if(action==='import_ost_audio'){const card=b.closest('[data-ost]');extra={path:card?.querySelector('[data-ost-path]')?.value.trim()||''};}
  if(action==='set_singing_model'){const read=k=>container.querySelector(`[data-svc=${k}]`)?.value.trim()||'';extra={backend:read('backend')||'seed_vc',pitch_shift:read('pitch_shift')||'auto',model_path:read('model_path'),index_path:read('index_path'),reference_path:read('reference_path')};}
  if(action==='convert_song_vocals'){extra={female_character:$('#svcFemaleChar')?.value||'',male_character:$('#svcMaleChar')?.value||'',all_character:$('#svcAllChar')?.value||'',pitch_shift:$('#svcPitch')?.value||'auto'};}
  if(action==='direct'){
    extra={brief:$('#filmBrief').value,seconds:Number($('#filmSeconds')?.value||60),
      title_text:$('#titleText').value.trim(),title_start:Number($('#titleStart').value),title_end:Number($('#titleEnd').value),title_look:$('#titleLook').value};
    if(b.dataset.resume)extra={resume:renderedProject.director.job,notes:$('#takeNotes').value,new_opening:!!$('#newOpening')?.checked,retake:$('#retake')?.value,model:$('.director [data-model]')?.value};
    if(b.dataset.redraw&&!extra.new_opening&&!extra.model){notice('Select Render a new opening to confirm a full redraw.',true);return;}
    if(b.dataset.profiles)extra={resume:renderedProject.director.job,notes:$('#takeNotes').value,new_profiles:true};
  }
  if(action==='direct'||action==='export'){
    if(action==='direct')extra.sequence_size=Number($('#sequenceSize')?.value??10);
    const prefix=action==='direct'?'director':'release';
    extra.credit_language=$('#'+prefix+'CreditLanguage')?.value||'auto';
  }
  if(action==='sign_off')extra.reviewed=$('#filmReviewed').checked;
  if(action==='import_training_image')extra.path=field('training_path');
  if(action==='reference_views'&&b.dataset.look)extra={look:b.dataset.look};
  if(action==='save_lora_dataset'){
    const panel=b.closest('[data-study-panel]');
    if(studioMode()==='simple'){
      b.disabled=true;
      try{await saveGallery(panel);}finally{if(b.isConnected)updateSelection(panel);}
      return;
    }
    extra=datasetFields(panel);
  }
  if(['evaluate_lora','publish_lora'].includes(action)){const run=b.closest('[data-lora-run]');extra={run_id:run.dataset.loraRun};if(action==='publish_lora')extra={...extra,reviewed_identity:run.querySelector('[data-lora-review=identity]').checked,reviewed_anatomy:run.querySelector('[data-lora-review=anatomy]').checked,reviewed_consistency:run.querySelector('[data-lora-review=consistency]').checked};}
  if(action==='align_music')extra.language=$('#musicLanguage')?.value.trim()||'auto';
  if(['save_music_alignment','approve_music_alignment'].includes(action))extra={reviewed_flags:!!$('#reviewSongWarnings')?.checked,lines:[...document.querySelectorAll('[data-lyricid]')].map(row=>({id:row.dataset.lyricid,start:Number(row.querySelector('[data-start]').value),end:Number(row.querySelector('[data-end]').value),vocal_gender:row.querySelector('[data-vocal-gender]')?.value||'unknown'})),sections:[...document.querySelectorAll('[data-sectionid]')].map(row=>({id:row.dataset.sectionid,label:row.querySelector('[data-label]').value,start:Number(row.querySelector('[data-start]').value),end:Number(row.querySelector('[data-end]').value)}))};
  if(action==='add_asset')extra={name:field('name'),kind:field('kind'),identity_id:field('identity_id'),form:field('form'),description:field('description')};
  if(action==='edit_storyline_shot')extra={summary:field('summary'),location_id:field('location_id'),relation:field('relation'),cast:[...container.querySelector('[data-field=cast]').selectedOptions].map(o=>o.value),asset_ids:[...container.querySelector('[data-field=asset_ids]').selectedOptions].map(o=>o.value),scene_plan:readScenePlan(container)};
  if(action==='replace_storyline')extra.notes=field('notes');
  if(action==='edit_shot_prompts')extra={image_prompt:field('image_prompt'),motion_prompt:field('motion_prompt')};
  if(action==='pause')extra.paused=b.dataset.paused==='true';
  if(action==='answers')extra={answers:Object.fromEntries([...document.querySelectorAll('[data-answer]')].map(el=>[el.dataset.answer,el.value])),style:$('#worldStyle').value};
  if(action==='edit_asset'){
    extra={description:field('description'),design_notes:field('design_notes')};
    if(container.querySelector('[data-design]'))extra.design_spec=Object.fromEntries([...container.querySelectorAll('[data-design]')].map(el=>[el.dataset.design,el.value]));
    if(container.querySelector('[data-field=voice_engine]'))extra.voice={engine:field('voice_engine'),voice_id:field('voice_id'),reference_path:field('reference_path'),reference_transcript:field('reference_transcript'),language:field('language'),model_version:field('model_version'),seed:42,rate:0};
  }
  if(action==='import_reference')extra={path:field('path'),view:field('view')};
  if(action==='approve_asset_candidate'||action==='asset_image')extra.view=field('view');
  if(action==='asset_image')extra.correction=field('correction');
  if(b.dataset.assisted)Object.assign(extra,{assisted:true,local_only:container.querySelector('[data-field=localOnly]').checked,model:container.querySelector('[data-model]')?.value,replacement_path:field('replacement')});
  if(action==='asset_image'&&container.querySelector('[data-field=use_references]'))extra.use_references=container.querySelector('[data-field=use_references]').checked;
  if(action==='voice_sample')extra.text=field('audition');
  if(action==='save_plan'){try{extra.plan=JSON.parse($('#planJson').value);}catch(e){return notice('Shot plan JSON is invalid.',true);}}
  if(action==='adjust_timing'){try{extra={duration:Number(field('duration')),dialogue:JSON.parse(field('dialogue'))};}catch(e){return notice('Dialogue JSON is invalid.',true);}}
  if(action==='reject_video')extra.notes=field('notes');
  if(action==='approve_video')extra={notes:field('notes'),reviewed_identity:container.querySelector('[data-review=identity]').checked,reviewed_boundary:container.querySelector('[data-review=boundary]').checked,reviewed_audio:container.querySelector('[data-review=audio]').checked};
  if(action==='approve_image')extra.reviewed_image_quality=!!container.querySelector('[data-image-quality]')?.checked;
  if(['approve_storyline','approve_storyline_shot','replace_storyline'].includes(action)){
    const cards=action==='approve_storyline'?[...document.querySelectorAll('[data-storyshot]')]:[container];
    try{for(const card of cards){
      const original=renderedProject?.storyline?.find(row=>row.id===card.dataset.storyshot);if(!original)continue;
      const read=name=>card.querySelector(`[data-field="${name}"]`).value;
      const selected=name=>[...card.querySelector(`[data-field="${name}"]`).selectedOptions].map(option=>option.value);
      const sameSet=(a,b)=>JSON.stringify([...a].sort())===JSON.stringify([...b].sort());
      let cast=selected('cast'),assets=selected('asset_ids');
      if(sameSet(cast,original.cast))cast=original.cast;
      if(sameSet(assets,original.asset_ids))assets=original.asset_ids;
      const edits={summary:read('summary'),location_id:read('location_id'),relation:read('relation'),cast,asset_ids:assets,scene_plan:readScenePlan(card)};
      if(Object.entries(edits).some(([key,value])=>JSON.stringify(value)!==JSON.stringify(original[key]))){
        const result=await api('/api/command',{project_id:current,revision,action:'edit_storyline_shot',target:original.id,...edits});revision=result.project.revision;
      }
    }}catch(error){notice(error.message,true);return;}
  }
  b.disabled=true;await command(action,target,extra);b.disabled=false;
});
document.addEventListener('input',event=>{
  const form=event.target.closest('[data-newasset]');if(!form||!current)return;
  sessionStorage.setItem('design-draft-'+current,JSON.stringify(Object.fromEntries([...form.querySelectorAll('[data-field]')].map(el=>[el.dataset.field,el.value]))));
});
showMode();checkConnection();projects().then(()=>refresh(true)).catch(error=>notice(error.message,true));setInterval(()=>refresh(false),2000);
