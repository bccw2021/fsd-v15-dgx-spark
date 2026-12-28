"""Isolate the frozen renderer and test a smaller target correction on supported drafts."""
from contextlib import contextmanager
from unittest.mock import patch
from pathlib import Path
import torch
from V3.common import digest, sha
from V4.trace import predict
from importlib import import_module
capture = import_module('V4.diagnose.capture')
adjust = import_module('V4.diagnose.adjust')


def protect(result, source, amount):
    if not 0 <= amount < 1:
        raise ValueError('keep renderer active')
    future = torch.lerp(result[:,:,1:].float(), source[:,:,1:].float(), amount)
    return torch.cat((result[:,:,:1],future.to(result)),2)


def run(model, arm, scope='all'):
    if arm not in ('protect', 'unmixed'):
        raise ValueError(arm)
    old_apply = adjust.apply
    old_files = capture.files
    def files(name):
        return {**old_files(name),'experiment.py':sha(Path(__file__))}
    @contextmanager
    def apply(name, details):
        original = predict.integrate
        def integrate(net, data, mode):
            result,w,obj = original(net,data,mode)
            if name == 'unmixed':
                # After FlashRender + regional control, before target integration.
                details.update(applied=True, bypass='target integration', cpu_seconds=0.)
                return data['pred'], w, obj
            if details['applied']:
                details.update(prior_target_sha256=digest(result), source_lerp=.75)
                result = protect(result, data['z'], .75)
            return result, w, obj
        with patch.object(predict,'integrate',integrate):
            if name == 'unmixed':
                yield
            else:
                with old_apply('flow',details):
                    yield
    with patch.object(adjust,'apply',apply), patch.object(capture,'files',files):
        capture.run(model,arm,scope)
