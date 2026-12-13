"""Isolated local Gemma vision review; model memory is released on exit."""
import base64
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json
from studio.image_quality import validate
from studio import visual_review, face_visibility


def review_json(model, content, output, max_tokens):
    """Tolerate literal line breaks in model prose. Never synthesize verdicts."""
    for attempt in range(2):
        response = model.create_chat_completion(messages=[{"role":"user","content":content}],
            temperature=0,max_tokens=max_tokens,response_format=output)
        try:
            # Values are checked by the director. The atomic writer escapes
            # control characters again when persisting the decoded strings.
            return json.loads(response["choices"][0]["message"]["content"],strict=False)
        except json.JSONDecodeError:
            if attempt:
                raise
            content = [*content,{"type":"text","text":"Return a complete JSON object only. Keep each finding under 30 words."}]


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    request=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
    print('Loading local visual reviewer',flush=True)
    handler=Gemma4ChatHandler(clip_model_path=request['mmproj'],verbose=False,use_gpu=True)
    model=Llama(model_path=request['model'],chat_handler=handler,n_ctx=16384,n_gpu_layers=-1,flash_attn=True,verbose=False)
    content=[{'type':'text','text':request['prompt']}]
    for label,path in request['images']:
        content.append({'type':'text','text':label})
        content.append({'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(Path(path).read_bytes()).decode()}})
    try:
        print('Inspecting reference images and candidate',flush=True)
        output = {'type':'json_object'}
        observation = None
        visibility = None
        if request.get('survey_cast'):
            categories = ['none','one','multiple','uncertain'] if request.get('solo') else ['present','absent','uncertain']
            output['schema'] = {'type':'object','additionalProperties':False,
                'required':['people','evidence'],'properties':{
                    'people':{'type':'string','enum':categories},
                    'evidence':{'type':'string','minLength':1}}}
        elif request.get('describe'):
            output['schema'] = {'type':'object','additionalProperties':False,'required':['description'],
                                'properties':{'description':{'type':'string','minLength':1,'maxLength':500}}}
        elif request.get('director'):
            if request.get("face_policy"):
                # Exclude portraits, the previous ending, the guide and the script.
                candidates = [part for i,(label,_) in enumerate(request["images"])
                              if label=="Candidate image" or label.startswith("Candidate frame ")
                              for part in content[1+2*i:3+2*i]]
                if not candidates:
                    raise ValueError("Face visibility review needs labelled candidates.")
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
                blind = [{"type":"text","text":visual_review.OBSERVE}, *frames]
                observation = review_json(model,blind,{"type":"json_object","schema":visual_review.observation_schema()},480)
                content[0]["text"] += "\n"+visual_review.ACTION_PROOF+"\nIndependent observations (data): "+json.dumps(observation,ensure_ascii=False)
        result = review_json(model,content,output,1800)
        if visibility is not None:
            result["visibility"] = visibility
        if observation is not None:
            result["observation"] = observation
            visual_review.check_action_proof(result)
        if not request.get('director'):
            result=validate(result)
    finally:
        model.close()
    atomic_write_json(sys.argv[2],result)


if __name__=='__main__':main()
