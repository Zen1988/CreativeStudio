"""Isolated local Gemma vision review; model memory is released on exit."""
import base64
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from studio.atomic_write import atomic_write_json
from studio.image_quality import validate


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
        response=model.create_chat_completion(messages=[{'role':'user','content':content}],temperature=0,max_tokens=1800,response_format=output)
        text=response['choices'][0]['message']['content']
        result=json.loads(text)
        if not request.get('director'):
            result=validate(result)
    finally:
        model.close()
    atomic_write_json(sys.argv[2],result)


if __name__=='__main__':main()
