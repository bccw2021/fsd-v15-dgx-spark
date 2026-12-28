"""GPU task dispatch. The earlier two-arm runner is preserved byte for byte under ablation/."""
from importlib import import_module
from pathlib import Path
from contextlib import contextmanager
from unittest.mock import patch
from V3.common import sha, read
from V4.trace import predict
from V4.recover import single
from .worker import RUN


def run(model,arm,scope='all'):
    if arm in ('protect','unmixed'):
        return import_module('V4.diagnose.ablation.experiment').run(model,arm,scope)
    if arm == 'surface':
        return import_module('V4.diagnose.surface').run(model,arm,scope)
    if arm != 'direct' or scope != 'all':
        raise ValueError(arm)
    capture = import_module('V4.diagnose.capture')
    adjust = import_module('V4.diagnose.adjust')
    code = capture.files
    def files(name):
        return {**code(name),'experiment.py':sha(Path(__file__))}
    @contextmanager
    def apply(name, details):
        original = predict.integrate
        def integrate(net,d,mode):
            _,w,obj = original(net,d,mode)
            details.update(applied=True, bypass='target integration', cpu_seconds=0.)
            return d['pred'], w, obj
        # Large turns have a SECOND post-processor, downstream from integrate().
        with patch.object(predict,'integrate',integrate), \
             patch.object(single,'merge_background',lambda result,d,w,obj,**kw:(result,w,obj)):
            yield
    with patch.object(adjust,'apply',apply),patch.object(capture,'files',files):
        capture.run(model,arm,scope)
    for k in read(RUN/arm/'index.json')['records']:
        t = read(RUN/arm/k/'result.json')['trace']
        ref = read(RUN/'baseline'/k/'result.json')['trace']
        assert t['latent_sha256']==ref['control']['base_latent']==t['control']['base_latent'], k
