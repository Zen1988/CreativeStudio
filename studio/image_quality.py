"""Auditable keyframe checks; an unavailable reviewer never means a pass."""
import copy

CATEGORIES = ('identity','anatomy','cast','outfit','expression','representation')


def validate(value):
    if not isinstance(value,dict) or value.get('decision') not in {'pass','repair','uncertain'}:
        raise ValueError('Image reviewer must return pass, repair or uncertain.')
    checks=value.get('checks')
    if not isinstance(checks,dict) or set(checks)!=set(CATEGORIES) or any(v not in {'pass','fail','uncertain','not_applicable'} for v in checks.values()):
        raise ValueError('Image review must assess every required category.')
    issues=value.get('issues')
    if not isinstance(issues,list) or any(not isinstance(i,dict) or i.get('category') not in CATEGORIES or not isinstance(i.get('detail'),str) or not i['detail'].strip() for i in issues):
        raise ValueError('Image review issues need a category and visible evidence.')
    result=copy.deepcopy(value)
    # Fail closed when the model's headline contradicts its own findings.
    if 'fail' in checks.values(): result['decision']='repair'
    elif 'uncertain' in checks.values(): result['decision']='uncertain'
    if issues and result['decision']=='pass': result['decision']='uncertain'
    return result


def require_approval(candidate, acknowledged):
    quality=candidate.get('quality') or {'decision':'not_checked'}
    if quality['decision']=='repair':
        raise ValueError('Keyframe failed visual quality checks. Regenerate it before video rendering.')
    if not acknowledged:
        raise ValueError('Visual quality is not verified. Review identity, anatomy, cast, outfit and expression, then confirm the image review.')


def manifest(shot, assets, references):
    visible=set(shot['incoming']['cast'])|set(shot['outgoing']['cast'])
    return {'version':1,'shot_id':shot['id'],'visible_cast':sorted(visible),
            'references':[{'path':r['path'],'sha256':r.get('sha256'),'role':r.get('role')} for r in references],
            'asset_versions':{k:a.get('version') for k,a in assets.items()},
            'required_checks':list(CATEGORIES)}
