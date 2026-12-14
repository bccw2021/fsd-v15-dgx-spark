"""Entry point for a fresh experiment in a separate copy. Leave the sealed trainer byte-identical."""
import json
from unittest.mock import patch
from . import train,launch

def native_log(history):
    # Metadata is the same as steps.json. Avoid numpy scalar objects in torch pickle metadata.
    return json.loads(json.dumps(history,allow_nan=False))


def main():
    import sys
    if sys.argv[1:]!=['train'] or any((train.DIR/f).exists() for f in ('resume.pt','adapter.pt')):
        raise RuntimeError('Only run a fresh fit in a separate copy with an empty fit directory')
    snapshot=train.snapshot
    def write(path,rank,opt,cfg,step,history):
        return snapshot(path,rank,opt,cfg,step,native_log(history))
    with patch.object(train,'snapshot',write):
        launch.main()

if __name__=='__main__':main()
