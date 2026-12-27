const fs=require('node:fs');
const vm=require('node:vm');
const assert=require('node:assert/strict');
const elements=new Map();
const get=selector=>{
  if(!elements.has(selector))elements.set(selector,{content:'test-token',innerHTML:'',value:'',addEventListener(){},insertAdjacentHTML(){}});
  return elements.get(selector);
};
const context=vm.createContext({document:{querySelector:get,querySelectorAll:()=>[],addEventListener(){}},
  sessionStorage:{getItem:()=>null},setInterval(){},fetch:async()=>({ok:true,json:async()=>[]}),console});
vm.runInContext(fs.readFileSync('studio/web/app.js','utf8'),context);
const refs=Array.from({length:5},(_,i)=>({path:`C:/fixtures/view_${i}.png`,sha256:`fixture_${i}`,role:'full_body_front'}));
const character={id:'test_actor',kind:'character',name:'Test Actor',description:'A neutral reference.',evidence:[],suggestions:'',design_notes:'',images:refs,versions:[],version:1,approved:{version:1,images:refs}};
const p=process.argv[2]?JSON.parse(fs.readFileSync(process.argv[2],'utf8')):{id:'ui_fixture',title:'Training UI',revision:1,mode:'silent',paused:false,waiting:'',music:{},questions:[],answers:{},style:'',assets:{test_actor:character},shots:[],storyline:[],plan_history:[]};
p.trainer_status={ready:true,default_family:'flux3'};
context.projectFixture=p;
context.showCastViews({portrait_views:{test_actor:{profile:{source:refs[0].sha256,path:refs[1].path,status:'withdrawn'}}},
  profile_comparisons:{test_actor:{source:refs[0].sha256,cards:[{label:'flux2_wide',path:refs[2].path,
    selected:false,grades:[{passed:false,mark:{lower_face:{observation:'Different chin <test>'}}}]}]}}},{test_actor:character});
assert.match(get('#castViews').innerHTML,/Withdrawn/);
assert.match(get('#castViews').innerHTML,/flux2 wide · Unused/);
assert.match(get('#castViews').innerHTML,/Different chin &lt;test&gt;/);
context.showCastViews({},{});
assert.equal(get('#castViews').hidden,true);
vm.runInContext('draw(projectFixture)',context);
const html=get('#production').innerHTML;
for(const prefix of ['director','release']){
  assert(!html.includes(`id="${prefix}Credit"`));
  assert(html.includes(`id="${prefix}CreditLanguage"`));
}
assert(html.includes('Zen CHAN'));
assert(html.includes('id="sequenceSize"'));
assert(html.includes('Shots per group'));
const custom=vm.runInContext("softwareCreditFields('director',{studio_credit:false,credit_language:'en'})",context);
assert(custom.includes('value="en" selected'));
assert(custom.includes('Included in every export'));
assert(html.includes('data-action="save_lora_dataset"'));
assert(html.includes('data-action="train_lora"'));
assert(html.includes('value="flux3" selected'));
assert(html.includes('data-training-image='));
assert(html.includes('Confirm review &amp; save dataset'));
assert(html.includes('grid asset-grid'));
assert(html.includes('class="training-grid"'));
assert.match(html,/class="training-preview" target="_blank" rel="noopener"/);
assert.match(html,/M1 · full body front/);
assert.doesNotMatch(html,/data-training-selected checked/);
assert.match(html,/data-action="train_lora" data-target="test_actor" disabled/);
assert.match(context.selectionText(2,5),/3 more needed/);
assert.match(context.selectionText(4,4),/confirm below/);
assert.match(context.selectionText(101,4),/Maximum 100/);
assert(!html.includes('data-training-image="undefined"'));
console.log('LoRA dataset UI renders; Flux3 default and review controls verified.');
context.heldCut={current:true,reviews:[],issue:{id:'shot_008',family:'image',replacement:refs[0],
  direction:'Keep <the cup>',can_redraw:true}};
const held=vm.runInContext('directorPanel({...projectFixture,screening:null,director:heldCut})',context);
assert.match(held,/Saved direction · Keep &lt;the cup&gt;/);
assert.match(held,/Check replacement and continue/);
assert.match(held,/id="newOpening"/);
assert.doesNotMatch(held,/New notes or a model change/);
context.heldCut.issue.can_redraw=false;
const linked=vm.runInContext('directorPanel({...projectFixture,screening:null,director:heldCut})',context);
assert.doesNotMatch(linked,/id="newOpening"|data-models="image"/);
context.heldCut.issue={id:'shot_008',family:'image',can_redraw:true};
context.studySession={status:'completed',clips:[],images:[],held_profiles:[{actor:'test_actor',shot:'shot_008',side:'right',count:9}]};
const profileHold=vm.runInContext('directorPanel({...projectFixture,screening:studySession,director:heldCut})',context);
assert.match(profileHold,/Try fresh side profiles/);
assert.match(profileHold,/Review character views for LoRA/);
assert.doesNotMatch(profileHold,/Continue checks|Review and continue/);
const dog={...character,name:'旺财',id:'dog1',training_images:[
  {...refs[0],sha256:'new1',path:'dog1.jpg',angle:'front',source:'fixture_0',study_version:1},
  {...refs[1],sha256:'new2',path:'dog2.jpg',angle:'left',source:'fixture_0',study_version:1,excluded:'Wrong coat'},
  {...refs[2],sha256:'new3',path:'dog3.jpg',angle:'right',source:'fixture_0',study_version:1}
]};
const studio={...p,assets:{dog1:dog,test_actor:character},study_reviews:{dog1:{version:1,label:'Yellow dog',aliases:['Wang Cai','yellow dog'],views:{new1:{recommended:true},fixture_0:{recommended:true}}}}};
const dogGrid=context.studyBoard(studio);
assert.equal((dogGrid.match(/data-gallery-group="generated"/g)||[]).length,3);
assert.equal((dogGrid.match(/data-save-gallery/g)||[]).length,2);
assert.match(dogGrid,/data-batch-set="dog1" checked/);
assert.match(dogGrid,/data-hash="new1" checked/);
assert.match(dogGrid,/data-hash="new2" disabled/);
assert.match(dogGrid,/data-hash="new3" checked/);
assert.equal(context.trainingOptions(studio,dog).recommended,2);
assert.equal(context.trainingOptions(studio,dog).eligible,7);
assert.equal(context.directorRequest(studio,'Show me the yellow dog’s best views').target,'dog1');
assert.match(context.directorRequest(studio,'Start training Wang Cai').message,/blocked/);
assert.equal(context.directorRequest(studio,'Generate views for Wang Cai').action,'reference_views');
assert.equal(context.translatedRequest(studio,{action:'review',subject:'dog1'},'Which photos should I keep?').target,'dog1');
assert.equal(context.translatedRequest(studio,{action:'unknown',subject:'dog1'},'unknown').action,undefined);
assert.equal(context.directorRequest({...studio,preparation:[{id:'dog1',fixed_shadow:true}],shadow_designs:{dog1:{label:'test silhouette'}}},'Train Wang Cai').shadow,'dog1');
assert.equal(context.directorRequest({...studio,director:{current:true}},'Pan up slowly in Shot 23').preview,true);
dog.lora_training={images:[refs[0]],dataset_reviewed:true,steps:600,family:'flux3',asset_version:1};
assert.equal(context.trainingOptions(studio,dog).options.filter(v=>v.selected).length,1);
assert.equal(context.directorRequest(studio,'Can you train the yellow dog’s LoRA?').action,'train_lora');
assert.equal(context.directorRequest(studio,'Start training Wang Cai').action,'train_lora');
studio.preparation=[{id:'dog1',name:'旺财',stage:'train'},{id:'test_actor',stage:'review'}];
assert.equal(context.directorRequest(studio,'Train all saved sets').action,'train_saved');
assert.equal(context.directorRequest(studio,'Do not train all saved sets').action,undefined);
assert.equal(context.savedTargets(studio,[{status:'queued',payload:{target:'dog1'}}]).length,0);
assert.equal(context.savedTargets(studio,[]).length,1);
const shell=fs.readFileSync('studio/web/index.html','utf8');
assert.match(shell,/<header>.*data-mode="simple".*data-mode="advanced"/);
assert.match(shell,/id="chatToggle"/);
assert.match(get('#chatBody').innerHTML,/data-ask-director/);
assert.match(context.guide(studio),/class="simple-only"/);
assert.match(html,/data-start-set>Start now/);
assert.match(html,/data-train-saved>Queue all reviewed sets/);
for(const text of ['Is the yellow dog’s LoRA active?', 'Do not train 旺财','Train Wang Cai and test actor','Train everyone','How do I train Wang Cai?','Train Wang Cai later']){
  assert.equal(context.directorRequest(studio,text).action,undefined,text);
}
console.log('Gallery defaults, exclusions, recommendations, saved selections and training requests verified.');
const actorStudy={...character,training_images:[{...refs[1],angle:'front',source:refs[0].sha256,study_version:1,excluded:'<mismatch>'}]};
const tray=context.studyBoard({assets:{test_actor:actorStudy}});
assert.match(tray,/1 drafts/);
assert.match(tray,/&lt;mismatch&gt;/);
assert.match(tray,/data-study-open="test_actor"/);
assert.equal(context.studyImages({...actorStudy,approved:{...actorStudy.approved,version:2}}).length,0);
context.heldCut.issue={id:'shot_008',family:'transition',reason:'Unverified crossing.',direction:'Keep camera speed.'};
const transition=vm.runInContext('directorPanel({...projectFixture,screening:null,director:heldCut})',context);
assert.match(transition,/The image passed/);
assert.match(transition,/Saved transition direction/);
assert.match(transition,/Recheck cut and continue/);
assert.doesNotMatch(transition,/newOpening|data-models="image"/);
get('#screeningPlayer').querySelector=()=>null;
p.screening={id:'saved-director',status:'uncertain',saved:true,total:56,passed:0,
  progress:{stage:'shot_001 · video take 3/3'},
  clips:[1,2].map(attempt=>({id:'shot_001',attempt,decision:'repair',path:'take'+attempt+'.mp4'}))};
p.screening.plans={shot_001:{story:'Reach for door',duration:4,beat:'Resolve',camera:'85mm',look:'Warm sidelight',atmosphere:'Rain'}};
p.screening.clips[1].blocking={framing:'Eye level',camera_move:'Push slowly',movement:'Turn the handle',exit:'Open door'};
p.screening.clips[1].caption='Exact <script> prompt';
p.screening.clips[1].preserved=['framing','light','air'];
p.screening.production_bible={sets:{hall:{name:'Hall',layout:'North window'}},routes:{shot_001:{location:'hall',origin:'Door',path:'Two steps',destination:'Window'}},discoveries:{a:{name:'<Window>',kind:'landmark',source:'shot_001',location:'hall',detail:'Wood'}}};
vm.runInContext('draw(projectFixture)',context);
assert.match(get('#screeningStatus').innerHTML,/Resume saved take/);
assert.match(get('#screeningStatus').innerHTML,/video take 3 of 3/);
assert.match(get('#screeningTitle').textContent,/Take 2 · Needs repair/);
assert.match(get('#takePlanTitle').textContent,/Shot 1 · 4s/);
assert.match(get('#bibleNotes').innerHTML,/North window.*&lt;Window&gt;.*Door.*Two steps.*Window/);
assert.match(get('#takePlanBody').innerHTML,/Starting mark.*Door.*Two steps.*Window/);
assert.match(get('#takePlanBody').innerHTML,/Keep for retake.*framing, lighting, atmosphere/);
assert.match(get('#takePlanBody').innerHTML,/Reach for door.*Resolve.*Eye level.*Push slowly.*Warm sidelight.*Rain.*Open door.*Exact &lt;script&gt; prompt/s);
assert.match(get('#production').innerHTML,/<details id="library" *>/);
get('#screeningSelect').value='1';
get('#screeningSelect').onchange();
assert.match(get('#screeningPlayer').innerHTML,/take1.mp4/);
assert.doesNotMatch(get('#takePlanBody').innerHTML,/Push slowly|Exact LTX prompt|Keep for retake/);
assert.match(get('#takePlanBody').innerHTML,/85mm/);
p.screening.status='running';
vm.runInContext('showScreening(projectFixture)',context);
assert.doesNotMatch(get('#screeningStatus').innerHTML,/Resume saved take/);
assert.match(get('#screeningPlayer').innerHTML,/take1.mp4/);
get('#screeningLatest').onclick();
assert.match(get('#screeningPlayer').innerHTML,/take2.mp4/);
console.log('Director recovery, collapsed library and earlier take playback verified.');
p.screening.clips.unshift({id:'shot_000',attempt:1,decision:'pass',path:'accepted.mp4'});
p.screening.deferred=['shot_001'];
p.screening.progress.stage='shot_003 · automatic repair · video take 1/2';
vm.runInContext('showScreening(projectFixture)',context);
assert.match(get('#screeningStatus').innerHTML,/No action needed/);
assert.match(get('#screeningStatus').innerHTML,/take 1 of 2/);
assert.match(get('#screeningStatus').innerHTML,/Shot 1 · Set aside for repair/);
assert.match(get('#screeningPlayer').innerHTML,/accepted.mp4/);
get('#screeningLatest').onclick();
assert.match(get('#screeningTitle').textContent,/Rejected by director/);
p.waiting='Previous planner error';
p.director={job:'earlier',message:p.waiting};
vm.runInContext('draw(projectFixture)',context);
assert.doesNotMatch(get('#production').innerHTML,/Previous planner error/);
assert.match(vm.runInContext('takePlan(projectFixture.screening,{blocking:{midpoint:"Crosses the mark"}})',context),/Midpoint.*Crosses the mark/s);
const choicesPlan=vm.runInContext('takePlan(projectFixture.screening,{opening_selection:{options:[{sha256:"one",label:"A"},{sha256:"two",label:"B"}],selected:"two",reason:"Clear <path>"},opening_options:[{label:"B",sha256:"two",detail:"Open alley"}]})',context);
assert.match(choicesPlan,/B of 2 options.*Compare opening options.*Clear &lt;path&gt;.*B · Selected.*Open alley/s);
// Shot numbering and Bible scene numbering diverge as soon as a long scene spans shots.
p.screening.plans.shot_015_ext1={scene_number:'14',scene_label:'Scene 14 Extension 1',extension_index:1,scene_parts:2};
p.screening.production_bible.joins={shot_015:{next:'shot_015_ext1',mode:'continuous',bridge:'Keep pulling back.'}};
p.screening.clips.push({id:'shot_015_ext1',attempt:2,decision:'pass',path:'continuation.mp4'});
p.screening.progress.stage='Film edit · shot_015 → shot_015_ext1';
p.screening.batch=[{id:'shot_015_ext1',phase:'Review'}];
p.screening.plan_adaptations=[{kind:'split',shot_id:'shot_015',source_label:'Scene 14',
  new_ids:['shot_015','shot_015_ext1'],new_labels:['Scene 14','Scene 14 Extension 1']}];
vm.runInContext('showScreening(projectFixture)',context);
get('#screeningLatest').onclick();
assert.match(get('#screeningStatus').innerHTML,/Film edit · Shot 15 → Shot 15 · Continuation 1/);
assert.match(get('#screeningStatus').innerHTML,/Shot 15 · Continuation 1 · Review/);
assert.match(get('#screeningTitle').textContent,/Shot 15 · Continuation 1 · Bible scene 14 · Part 2 of 2 · Take 2/);
assert.match(get('#takePlanTitle').textContent,/Shot 15 · Continuation 1/);
assert.match(get('#takePlanBody').innerHTML,/Bible scene 14 · Part 2 of 2/);
assert.match(get('#takePlanBody').innerHTML,/From Shot 15.*Continuous movement · Keep pulling back/);
assert.match(vm.runInContext("takePlan({production_bible:{joins:{shot_001:{next:'shot_001_ext1',mode:'visual_echo'}}}},{id:'shot_001_ext1'})",context),
  /From Shot 1.*Cut · visual echo/);
assert.match(get('#planAdaptationsBody').innerHTML,/Split Shot 15 → Shot 15 \+ Shot 15 · Continuation 1/);
assert.equal(vm.runInContext("sceneHeading({id:'shot_007',scene_bible:{number:6,part:2,parts:2}})",context),
  'Shot 7 · Bible scene 6 · Part 2 of 2');
assert.equal(vm.runInContext("sceneHeading({id:'shot_015_ext2',scene_label:'Scene 14 Extension 2'})",context),
  'Shot 15 · Continuation 2 · Bible scene 14 · Part 3');
assert.equal(vm.runInContext("shotText('shot_001_ext1 → shot_002')",context),'Shot 1 · Continuation 1 → Shot 2');
console.log('Continuation labels, Bible parts, saved splits and live progress verified.');
const updateList=()=>vm.runInContext('showScreening(projectFixture)',context);
const filter=(name,value)=>{
  const control=get('#take'+name);
  control.value=value;
  control[name==='Search'?'oninput':'onchange']();
};
p.screening={id:'library',status:'running',plans:{shot_029:{scene_number:25,story:'A lantern goes dark'}},
  clips:['shot_029','shot_002_ext2','shot_010','shot_002'].map((id,i)=>({
    id,attempt:1,decision:i?'pass':'repair',path:id+'.mp4',order:i,starting_image:i?null:'original.png'})),
  images:[{id:'shot_029',attempt:2,decision:'pending',path:'new.png',order:4}]};
updateList();
const options=()=>get('#screeningSelect').innerHTML;
assert.match(options(),/Shot 2 · Take 1.*Shot 2 · Continuation 2.*Shot 10.*Shot 29/);
filter('Sort','desc');
assert.match(options(),/Shot 29.*Shot 10.*Shot 2 · Take 1/);
filter('Sort','latest');
assert.match(options(),/Shot 29 · Starting image 2.*Latest.*Shot 2 · Take 1/);
filter('Search','2');
assert.equal(get('#takeCount').textContent,'2 of 5');
filter('Search','shot_029');
filter('Media','image');
assert.match(get('#screeningPlayer').innerHTML,/new.png/);
filter('Status','pass');
assert.match(get('#screeningPlayer').innerHTML,/No matches/);
get('#takeClear').onclick();
filter('Search','scene 25');
filter('Status','repair');
assert.equal(get('#takeCount').textContent,'1 of 5');
filter('Search','lantern');
assert.match(get('#screeningPlayer').innerHTML,/shot_029.mp4/);
const video={pause(){this.paused=true;}},still={};
const player=get('#screeningPlayer');
player.querySelector=q=>q==='video'?video:still;
get('#takePreview').onclick();
assert(video.paused&&video.hidden&&!still.hidden);
p.screening.images.push({id:'shot_032',path:'another.png',decision:'pending',attempt:1,order:5});
updateList();
assert.equal(get('#takeSearch').value,'lantern');
assert(video.hidden&&!still.hidden);
get('#takePreview').onclick();
assert(!video.hidden&&still.hidden);
assert.equal(get('#takeCount').textContent,'1 of 6');
console.log('Take sorting, search, status, images and pinned preview verified.');
p.screening.plans.shot_023={scene_number:20,story:'Follow the <reflection> up to her face'};
p.screening.clips.push({id:'shot_023',path:'retired.mp4',earlier:true,decision:'pass',attempt:4,
  blocking:{opening:'Original two-shot'},caption:'Old caption',tail_repairs:[{start:27,prompt:'New <action>'}]});
updateList();
get('#takeClear').onclick();
filter('Search','23');
assert.match(player.innerHTML,/Current direction · Shot 23 · Bible scene 20.*&lt;reflection&gt;/);
assert.doesNotMatch(player.innerHTML,/retired.mp4|Original two-shot/);
filter('Status','earlier');
assert.match(get('#takePlanBody').innerHTML,/Current direction.*&lt;reflection&gt;.*Earlier version.*Original two-shot.*Continuation prompt from frame 27.*New &lt;action&gt;/);
assert.doesNotMatch(get('#takePlanBody').innerHTML,/Old caption/);
get('#takeClear').onclick();
p.screening.images.push({id:'shot_033',path:'edited.png',decision:'pending',attempt:1,order:6,
  original_image:'raw.png',caption:'Opening',qwen_edit:{model:'Qwen',prompt:'Correct the hand'},
  flux_profile:{id:'C',steps:32,cfg:1,unet_name:'Klein',category:'handoff',observations:1}});
updateList();
get('#takeClear').onclick();
filter('Search','shot_033');
assert.match(player.innerHTML,/edited.png/);
p.screening.images.push({id:'shot_008',path:'old.png',decision:'pass',attempt:4,order:7,earlier:true},
  {id:'shot_008',path:'held.png',decision:'repair',attempt:17,order:8});
updateList();
filter('Search','8');
assert.doesNotMatch(options(),/Starting image 4/);
assert.match(options(),/Starting image 17/);
filter('Status','pass');
assert.equal(options(),'');
filter('Status','earlier');
assert.match(options(),/Starting image 4 · Earlier version/);
assert.doesNotMatch(options(),/Passed|Starting image 17/);
assert.match(player.innerHTML,/old.png/);
filter('Status','all');
filter('Search','shot_033');
assert.match(get('#takePlanBody').innerHTML,/32 steps.*Correct the hand/);
assert.match(context.takePlan({},{still_profile:{name:'FLUX 2 Klein',rejections:2,faults:['face_match']}}),
  /2 rejected starting images.*face match.*FLUX 2 Klein/);
get('#takePreview').onclick();
assert.match(player.innerHTML,/raw.png/);
get('#takePreview').onclick();
assert.match(player.innerHTML,/edited.png/);
p.screening.production_bible={};
p.screening.production_bible.opening_preview={signature:'full',path:'intro.mp4',duration:36.75,
  cues:[{text:'饕餮',start:22},{text:'Zen <credits>',start:27.25}]};
updateList();
assert.match(get('#openingPreview').innerHTML,/intro.mp4/);
assert.match(get('#openingPreview').innerHTML,/22.00 s · 饕餮/);
assert.match(get('#openingPreview').innerHTML,/Zen &lt;credits&gt;/);
assert.equal(get('#openingPreview').hidden,false);
delete p.screening.production_bible.opening_preview;
updateList();
assert.equal(get('#openingPreview').hidden,true);
p.screening.production_bible.portrait_trials={shot_008:{seed:818,choice:null,
  results:{v20:{path:'v20.png'},v10:{path:'v10.png'}},
  actors:[{name:'小玉',preferred:'v20',convincing:[],reviews:[{reviewer:'Gemma',ratings:{
    v20:{quality:'natural',likeness:'similar',evidence:'<eyes>'}}}]}]}};
updateList();
assert.match(get('#portraitTrials').innerHTML,/v10.png.*v20.png/);
assert.match(get('#portraitTrials').innerHTML,/No checkpoint cleared the full cast/);
assert.match(get('#portraitTrials').innerHTML,/小玉 · Closer · v20/);
assert.match(get('#portraitTrials').innerHTML,/&lt;eyes&gt;/);
delete p.screening.production_bible.portrait_trials;
updateList();
assert.equal(get('#portraitTrials').hidden,true);
