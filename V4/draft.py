"""Keep V3's observed-only draft and expose the raw Wan and spatial paths separately."""
from unittest.mock import patch
import torch
from V3 import bridge,codec
from V3.common import digest,stamp
from V3.continuity import source,exact,transport
from V3.memory import motion
from V3.reentry import anchor
from .control import features

@torch.no_grad()
def build(engine,driver,shot,arm,head=None,flip=False):
    # Same geometry and retrieval calls as V3.continuity.source. Stop at the
    # raw video encoder. No old linear projection or feature blend is evaluated.
    im,expanded,times,speed,history=source.observations(shot,flip)
    f=shot.feature
    shared=shot.driver['shared']
    assert f.data_ptr()==shot.history_feature[-1:].data_ptr() and digest(f)==shared['sha256']
    grid,c,v=bridge.observation_grid(shot.depth_m,shot.K,shot.poses_m)
    wide=torch.as_tensor(shot.history_wide_rgb,device=grid.device).permute(0,3,1,2).float()/127.5-1
    raw,outside=source.proposal(wide,grid)
    start=stamp()
    raw,current,retrieved,meta=source.lookup(driver.encoder,shot,wide,grid,raw,outside)
    raw,added=source.fill(raw,outside&~(current|retrieved),grid,expanded)
    current=current|added
    unresolved=outside&~(retrieved|current)
    raw,ids=source.extend(shot,driver.encoder,im,times,speed,wide,raw,unresolved,history)
    assert not ((ids>=0)&~unresolved).any()
    if (ids>=0).any():raw=source.diffuse(unresolved&(ids<0),raw)
    retrieved=retrieved|(ids>=0)
    if arm=='track':
        raw,tracking=motion.compensate(shot,raw,wide,grid,meta,flip)
    else:
        assert arm=='identity'
        raw,tracking,_=transport.project(shot,raw,wide,grid,meta,head)
    elapsed=stamp()-start
    meta.update(bank=history,tracking=tracking)
    masks=dict(outside=outside,current=current,retrieved=retrieved,void=outside&~(retrieved|current))
    draft=torch.cat((wide[-1:,:,:,192:-192],raw),0)
    z=codec.encode(engine.vae,draft)
    spatial=features(f,shot.depth_m,shot.poses_m,grid,c,v,masks)
    info=dict(call=shared['call'],same_storage=True,shared_sha256=shared['sha256'],feature_used=digest(f),
        depth_sha256=digest(shot.depth_m),source_initial_sha=digest(z),retrieval=meta,
        visual_sha256=digest(spatial[0]),geometry_sha256=digest(spatial[1]),
        mask_counts={n:m.sum((1,2)).tolist() for n,m in masks.items()})
    return z,info,draft,masks,elapsed,ids,spatial

@torch.no_grad()
def replay(ctx,shot):
    # Reuse both frozen motion policies. V3's small-turn entry has an import alias.
    with patch.object(source,'build',build),patch.object(exact,'build',build):
        return anchor.condition(ctx.engine,ctx.driver,shot,ctx.tracks)
