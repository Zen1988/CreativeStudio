"""Review evidence bound to exact media and shot inputs, checked before export."""
import time
from . import contracts


def shot_basis(shot):
    return contracts.digest({key:shot.get(key) for key in ('id','duration','relation','asset_ids','image_prompt','motion_prompt','dialogue','incoming','outgoing')})


def record(shot,candidate,checks):
    return {'version':1,'reviewer':'user','reviewed_at':time.time(),
            'media_sha256':candidate.get('sha256'),'shot_basis':shot_basis(shot),
            'keyframe_sha256':(shot.get('keyframe') or {}).get('sha256'),
            'audio_sha256':(shot.get('audio') or {}).get('sha256'),'checks':checks}


def require_keyframe(shot):
    frame=shot.get('keyframe') or {}
    review=frame.get('quality_review') or {}
    if not frame.get('human_quality_reviewed') or not frame.get('sha256') or review.get('media_sha256')!=frame.get('sha256') or review.get('shot_basis')!=shot_basis(shot):
        raise ValueError('Keyframe quality review is missing or stale. Review the current image and shot before rendering.')


def audit(project):
    issues=[]
    if not project.get('shots'):
        issues.append({'shot_id':'','reason':'No planned clips.'})
    for shot in project.get('shots',[]):
        accepted=shot.get('accepted') or {}
        review=accepted.get('quality_review') or {}
        reason=''
        if not accepted: reason='Clip has not been accepted.'
        elif not review or review.get('reviewer')!='user': reason='Clip has no recorded quality review.'
        elif review.get('media_sha256')!=accepted.get('sha256') or not accepted.get('sha256'): reason='Review does not match this media file.'
        elif review.get('shot_basis')!=shot_basis(shot): reason='Shot changed after review.'
        elif review.get('keyframe_sha256')!=(shot.get('keyframe') or {}).get('sha256') or review.get('audio_sha256')!=(shot.get('audio') or {}).get('sha256'): reason='Keyframe or audio changed after review.'
        elif set(review.get('checks',{}))!={'identity','boundary','audio'} or not all(value is True for value in review['checks'].values()): reason='Required review checks are incomplete.'
        elif (accepted.get('machine_review') or {}).get('decision')=='repair': reason='Automated review identified a failed clip.'
        elif ((shot.get('keyframe') or {}).get('quality') or {}).get('decision')=='repair': reason='Keyframe failed quality review.'
        if not reason and accepted:
            try: require_keyframe(shot)
            except ValueError as exc: reason=str(exc)
        if reason: issues.append({'shot_id':shot['id'],'reason':reason})
    return {'version':1,'ready':not issues,'checked_at':time.time(),'clip_count':len(project.get('shots',[])),'issues':issues}


def require_ready(project):
    report=audit(project)
    if not report['ready']:
        first=report['issues'][0]
        raise ValueError(f"Release quality gate: {first['shot_id']} {first['reason']}")
    return report
