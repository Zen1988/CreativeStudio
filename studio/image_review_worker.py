"""Isolated local Gemma vision review; model memory is released on exit."""
import base64
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json
from studio.image_quality import validate
from studio import visual_review, face_visibility, physical_logic, review_runtime, frame_review


def review_json(model, content, output, max_tokens):
    """Tolerate literal line breaks in model prose. Never synthesize verdicts."""
    for attempt in range(2):
        response = model.create_chat_completion(messages=[{"role":"user","content":content}],
            temperature=0,max_tokens=max_tokens,response_format=output)
        try:
            # Values are checked by the director. The atomic writer escapes
            # control characters again when persisting the decoded strings.
            message = response["choices"][0]["message"]
            raw = message.get("content") or ""
            if message.get("refusal") or review_runtime.declines(raw):
                raise review_runtime.ReviewDeclined()
            result = json.loads(raw,strict=False)
            if review_runtime.declines(result):
                raise review_runtime.ReviewDeclined()
            return result
        except json.JSONDecodeError:
            if attempt:
                raise
            content = [*content,{"type":"text","text":"Return a complete JSON object only. Keep each finding under 30 words."}]


def physical_survey(model,plan,images,temporal):
    count = len(images)//2
    question,schema = physical_logic.survey(plan,count,temporal)
    def ask(text):
        return review_json(model,[{"type":"text","text":text},*images],
                           {"type":"json_object","schema":schema},min(3600,700+count*110*(len(plan["props"])+int(bool(plan.get("tether"))))))
    report = ask(question)
    # A hand supporting an object and "no holder" cannot both be true. Ask
    # once, without supplying the intended side. Never overwrite a lost grip,
    # changed side, wrong actor, or a path verdict from the first survey.
    conflicts = []
    for key in plan.get("props",{}):
        for i in range(count):
            frame = f"frame_{i+1}"
            sample = report.get(key,{}).get(frame,{})
            if sample.get("holder")=="none" and sample.get("support","").endswith(("_hand","_hands","_arm","_arms")):
                conflicts.append((key,frame,sample))
    if conflicts:
        second = ask("Independently identify who supports each object. Trace each gripping limb to its owner. "
                     "Use the actor ID for holder, unclear if the owner cannot be identified. "+question)
        for key,frame,sample in conflicts:
            observed = second.get(key,{}).get(frame,{})
            if observed.get("support")==sample["support"] and observed.get("holder") in plan["actors"]:
                report[key][frame] = observed
    wall = report.get("wall") or {}
    # Paint can preserve texture. Require a fresh comparison of competing explanations.
    if wall.get("texture")=="continuous" and (wall.get("light")!="cast_light" or wall.get("surface")!="flat_on_wall"):
        second = ask("Independently resolve an ambiguous wall image. Inspect the boundary at two locations. "
                     "Cite positive evidence for the material or lighting classification. Use unclear if ambiguous. "+question)
        # Reconsider the conflicting material labels only. Preserve movement and attachment findings.
        for key in ("surface","light","texture","boundary_evidence"):
            wall[key] = second.get("wall",{}).get(key)
    return report


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    request=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
    print('Loading local visual reviewer',flush=True)
    layers = review_runtime.gpu_layers(request,Llama)
    print("Vision GPU layers:", layers,flush=True)
    handler=Gemma4ChatHandler(clip_model_path=request['mmproj'],verbose=False,use_gpu=layers!=0)
    model=Llama(model_path=request['model'],chat_handler=handler,n_ctx=16384,n_gpu_layers=layers,flash_attn=True,verbose=False)
    try:
        review(model,request,sys.argv[2])
    finally:
        model.close()


def review(model,request,destination):
    content=[{'type':'text','text':request['prompt']}]
    for label,path in request['images']:
        content.append({'type':'text','text':label})
        content.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()}})
    try:
        if request.get("frame_scan"):
            scan = request["frame_scan"]
            pose = None
            if len(scan["spec"].get("hands",{}).get("actors",{}))==1:
                from studio import wrist_pose
                pose = wrist_pose.load()
                print("Wrist pose check:", "CPU" if pose else "no local weights, using vision",flush=True)
            def ask(images,schema):
                return review_json(model,images,{"type":"json_object","schema":schema},1800)
            def notify(done):
                path = Path(request["scan_progress"])
                current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
                stage = f"{scan['spec']['id']} · reviewing frames {done}/{scan['count']}"
                atomic_write_json(path,{**current,"stage":stage})
                print(stage,flush=True)
            report = frame_review.run(scan,request["ffmpeg"],Path(destination).parent,request["prompt"],ask,notify,pose)
            atomic_write_json(destination,report)
            return
        print('Inspecting reference images and candidate',flush=True)
        output = {'type':'json_object'}
        observation = None
        visibility = None
        physical = None
        opening = None
        if request.get('survey_cast'):
            categories = ['none','one','multiple','uncertain'] if request.get('solo') else ['present','absent','uncertain']
            output['schema'] = {'type':'object','additionalProperties':False,
                'required':['people','evidence'],'properties':{
                    'people':{'type':'string','enum':categories},
                    'evidence':{'type':'string','minLength':1}}}
        elif request.get('describe'):
            output['schema'] = {'type':'object','additionalProperties':False,'required':['description'],
                                'properties':{'description':{'type':'string','minLength':1,'maxLength':500}}}
        elif request.get("cut_review"):
            output["schema"] = request["cut_review"]
        elif request.get('director'):
            if request.get("face_policy") or request.get("physical_plan"):
                # Exclude portraits, the previous ending, the guide and the script.
                candidates = [part for i,(label,_) in enumerate(request["images"])
                              if label=="Candidate image" or label.startswith("Candidate frame ")
                              for part in content[1+2*i:3+2*i]]
                if not candidates:
                    raise ValueError("Visual review needs labelled candidates.")
            plan = request.get("physical_plan")
            if plan:
                full_candidates = candidates
                if (plan.get("tether") or {}).get("reveal_by"):
                    for i,(label,_) in enumerate(request["images"]):
                        if label=="First exposed tether":
                            candidates=[*content[1+2*i:3+2*i],*candidates[2:]]
                            break
                count = len(candidates)//2
                temporal = "action_completion" in request.get("findings",[])
                if temporal and (plan.get("props") or plan.get("wall") or plan.get("tether")):
                    # Isolate frame one so a later appearance cannot supply missing evidence.
                    opening = physical_survey(model,plan,candidates[:2],False)
                physical = physical_survey(model,plan,candidates,temporal)
                candidates = full_candidates
            if request.get("face_policy"):
                question, schema = face_visibility.survey(request["face_policy"],request["solo_face"])
                visibility = review_json(model,[{"type":"text","text":question}, *candidates],
                                         {"type":"json_object","schema":schema}, max(350,180*len(request["face_policy"])))
            checks = request['checks']
            verdict = {'type':'string','enum':['pass','fail','uncertain','not_applicable']}
            output['schema'] = {'type':'object','additionalProperties':False,
                'required':['checks','evidence','correction'], 'properties':{
                    'checks':{'type':'object','additionalProperties':False, 'required':checks,
                              'properties':{key:verdict for key in checks}},
                    'evidence':{'type':'string','minLength':1},'correction':{'type':'string'}}}
            findings = request.get("findings",[])
            if findings:
                # Request evidence before verdicts.
                fields = {"findings":{
                    "type":"object","additionalProperties":False,"required":findings,
                    "properties":{key:{"type":"string","minLength":1,"maxLength":350} for key in findings}}}
                if "action_completion" in findings:
                    fields["action_proof"] = {"type":"string","enum":["visible","inferred","contradicted","unclear"]}
                schema = output["schema"]
                schema["properties"] = {**fields, **schema["properties"]}
                schema["required"] = list(schema["properties"])
            if "action_completion" in findings:
                # The first completion sees no references, script or retry notes.
                frames = [part for i,(label,_) in enumerate(request["images"])
                          if label.startswith("Candidate frame ") for part in content[1+2*i:3+2*i]]
                if len(frames)<6:
                    raise ValueError("Need at least three labelled candidate frames for action review.")
                facial = "facial_naturalness" in findings
                blind = [{"type":"text","text":visual_review.OBSERVE+(visual_review.FACE_OBSERVE if facial else "")}, *frames]
                camera = "camera_progress" in findings
                if camera:
                    blind[0]["text"] += (" Track a fixed background landmark. Report approach as progressive for steady "
                                         "enlargement through the middle frames, static for unchanged scale, late_jump "
                                         "for a sudden closer view at the end, other for different motion or unclear.")
                observation = review_json(model,blind,{"type":"json_object","schema":visual_review.observation_schema(facial,camera)},620)
                content[0]["text"] += "\n"+visual_review.ACTION_PROOF+"\nIndependent observations (data): "+json.dumps(observation,ensure_ascii=False)
        result = review_json(model,content,output,1800)
        if physical is not None:
            result["physical"] = physical
        if opening is not None:
            result["opening"] = opening
        if visibility is not None:
            result["visibility"] = visibility
        if observation is not None:
            result["observation"] = observation
            visual_review.check_action_proof(result)
            if "facial_naturalness" in request.get("findings",[]):
                visual_review.check_face_motion(result)
        if not request.get('director'):
            result=validate(result)
    except review_runtime.ReviewDeclined:
        if not request.get("director"):
            raise
        result = {"review_declined":True}
    atomic_write_json(destination,result)


if __name__=='__main__':main()
