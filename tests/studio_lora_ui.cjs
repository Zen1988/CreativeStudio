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
vm.runInContext('draw(projectFixture)',context);
const html=get('#production').innerHTML;
assert(html.includes('data-action="save_lora_dataset"'));
assert(html.includes('data-action="train_lora"'));
assert(html.includes('value="flux3" selected'));
assert(html.includes('data-training-image='));
assert(html.includes('data-training-reviewed'));
assert(!html.includes('data-training-image="undefined"'));
console.log('LoRA dataset UI renders; Flux3 default and review controls verified.');
get('#screeningPlayer').querySelector=()=>null;
p.screening={id:'saved-director',status:'uncertain',saved:true,total:56,passed:0,
  progress:{stage:'shot_001 · video take 3/3'},
  clips:[1,2].map(attempt=>({id:'shot_001',attempt,decision:'repair',path:'take'+attempt+'.mp4'}))};
vm.runInContext('draw(projectFixture)',context);
assert.match(get('#screeningStatus').innerHTML,/Resume saved take/);
assert.match(get('#screeningStatus').innerHTML,/video take 3 of 3/);
assert.match(get('#screeningTitle').textContent,/Take 2 · Needs repair/);
assert.match(get('#production').innerHTML,/<details id="library" *>/);
get('#screeningSelect').value='1';
get('#screeningSelect').onchange();
assert.match(get('#screeningPlayer').innerHTML,/take1.mp4/);
p.screening.status='running';
vm.runInContext('showScreening(projectFixture)',context);
assert.doesNotMatch(get('#screeningStatus').innerHTML,/Resume saved take/);
assert.match(get('#screeningPlayer').innerHTML,/take1.mp4/);
get('#screeningLatest').onclick();
assert.match(get('#screeningPlayer').innerHTML,/take2.mp4/);
console.log('Director recovery, collapsed library and earlier take playback verified.');
