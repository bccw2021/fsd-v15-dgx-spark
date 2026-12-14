"""Offline attribution only. No outputs from this script enter forecast, selection or training."""
import numpy as np
import torch
from V3.codec import codec,encode,decode
from V3.common import read,save,digest,stamp
from V3.evaluate import JOINT
from .paths import RUN
from .gate import LIMIT

@torch.no_grad()
def run():
    assert (RUN/'guard-complete.json').is_file()
    root=RUN/'diagnostics'
    root.mkdir(exist_ok=True)
    from types import SimpleNamespace
    from V3.drive import Drive
    from V3.flash import load_projection
    from .source import build
    torch.manual_seed(17)
    model=codec()
    driver=Drive()
    engine=SimpleNamespace(vae=model,weight=load_projection()[0])
    windows=[w for w in read(RUN/'focus/metrics.json')['windows'] if abs(w['request_deg'][-1])>LIMIT]
    assert len(windows)==7
    record={}
    for w in windows:
        key=w['key']
        folder=RUN/'guard'/key
        record[key]={}
        # Recreate the unquantized draft exclusively from observations and confirm both latent hashes.
        record_meta=read(folder/'result.json')['trace']
        shot=driver.predict(w['source'],seed=17)
        corrected,info,draft,_,_,_=build(engine,driver,shot,'focus')
        z_initial=encode(model,draft)
        assert digest(z_initial)==record_meta['shared']['source_initial_sha']
        assert digest(corrected)==record_meta['source_sha256']
        fixed=decode(model,corrected)
        assert np.array_equal(fixed,np.load(folder/'condition.npy'))
        uncorrected=decode(model,z_initial)
        unrounded=(((draft.permute(0,2,3,1)+1)*127.5).round().byte().cpu().numpy())
        assert np.array_equal(unrounded,np.load(folder/'draft.npy'))
        path0=root/(key+'-exact.npy')
        if path0.exists():assert np.array_equal(np.load(path0),uncorrected)
        else:np.save(path0,uncorrected)
        record[key]['exact']=dict(initial_sha=digest(z_initial),corrected_sha=digest(corrected),
            delta_mae=float(np.abs(uncorrected[1:].astype(float)-fixed[1:]).mean()),
            decode_mae=float(np.abs(uncorrected[1:].astype(float)-unrounded[1:]).mean()))
        for name,path in [('real',JOINT/'truth'/(key+'.npy')),('draft',folder/'draft.npy')]:
            rgb=np.load(path)
            assert digest(rgb)==(w['truth_sha256'] if name=='real' else read(folder/'result.json')['draft_sha256'])
            x=torch.as_tensor(rgb,device='cuda').float().permute(0,3,1,2)/127.5-1
            z=encode(model,x)
            output=decode(model,z)
            dest=root/(key+'-'+name+'.npy')
            if dest.exists():assert np.array_equal(np.load(dest),output)
            else:np.save(dest,output)
            record[key][name]=dict(input_sha=digest(rgb),latent_sha=digest(z),decoded_sha=digest(output),
                mae=float(np.abs(output[1:].astype(float)-rgb[1:]).mean()))
        print(key,record[key]['draft']['mae'],record[key]['real']['mae'])
    index=root/'codec.json'
    if index.exists():assert read(index)==record
    else:save(index,record)
if __name__=='__main__':run()
