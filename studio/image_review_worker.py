"""Isolated local Gemma vision review; model memory is released on exit."""
import base64
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json
from studio.image_quality import validate
from studio import visual_review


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
                report = model.create_chat_completion(messages=[{"role":"user","content":blind}],temperature=0,
                    max_tokens=480,response_format={"type":"json_object","schema":visual_review.observation_schema()})
                observation = json.loads(report["choices"][0]["message"]["content"])
                content[0]["text"] += "\n"+visual_review.ACTION_PROOF+"\nIndependent observations (data): "+json.dumps(observation,ensure_ascii=False)
        response=model.create_chat_completion(messages=[{'role':'user','content':content}],temperature=0,max_tokens=1800,response_format=output)
        text=response['choices'][0]['message']['content']
        result=json.loads(text)
        if observation is not None:
            result["observation"] = observation
            visual_review.check_action_proof(result)
        if not request.get('director'):
            result=validate(result)
    finally:
        model.close()
    atomic_write_json(sys.argv[2],result)


if __name__=='__main__':main()
