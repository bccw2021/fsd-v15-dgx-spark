"""Read-only verification of the upstream snapshot, conditioning and matched controls."""
from pathlib import Path
import argparse, hashlib, json, subprocess
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
U=ROOT/'runs/v3-official-20261214'
ANCHOR=U.parent/'v3-reentry-20261214/anchor'
def read(p):
    return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def raw(p):
    return hashlib.sha256(np.ascontiguousarray(np.load(p,allow_pickle=False))).hexdigest()
def source():
    ref=read(U/'upstream.json')
    src=ROOT/ref['source']
    git=lambda *args:subprocess.check_output(['git','-C',str(src),*args],text=True).strip()
    assert git('rev-parse','HEAD')==ref['commit'] and not git('status','--porcelain')
    for k,r in ref['files'].items():
        assert git('rev-parse','HEAD:'+r['path'])==r['git_blob']
        assert sha(src/r['path'])==sha(ROOT/'V3/vendor'/k)==r['sha256']
    for f,h in ref['entry'].items():assert sha(src/f)==h
    hf=Path.home()/'.cache/huggingface/hub/models--byeongjun-park--FlashRender/snapshots'/ref['hf']
    for name,w in ref['checkpoints'].items():
        f=hf/name
        assert f.stat().st_size==w['bytes'] and sha(f)==w['sha256']==f.resolve().name
        if w['v3_copy_verified']:assert sha(ROOT/'weights/FlashRender/adapter'/name)==w['sha256']
    loaded=read(U/'loaded.json')
    assert loaded['commit']==ref['commit'] and loaded['sha256']==ref['checkpoints']['onpolicy_epoch_5.safetensors']['sha256']
    assert loaded['overlay']+loaded['retained']==loaded['matched_to_bare_v3']==1117
    assert sha(HERE/'PLAN.md')==(U/'plan.sha256').read_text().split()[0]
    print('Checked',len(ref['files']),'vendor files,',len(ref['checkpoints']),'HF weights. Runtime equality count from loaded.json.')
    return loaded

def verify(arm,n,loaded):
    trace=read(U/f'{arm}-{n}.json')
    assert len(set(trace['keys']))==n and set(trace['keys'])==set(trace['records'])
    assert all(sha(HERE/name)==value for name,value in trace['code'].items())
    for key in trace['keys']:
        p=U/arm/key
        q=ANCHOR/key
        m=read(p/'result.json')
        orig=read(q/'result.json')
        t=orig['trace']
        assert sha(p/'result.json')==trace['records'][key] and m['code']==trace['code']
        assert m['rgb_sha256']==raw(p/'rgb.npy')
        assert m['noncausal']==(arm in ('real','high','retake','adapted'))
        assert m['input_sha256']==orig['input_sha256']==raw(q/'input.npy') and m['seed']==17
        assert m['target_c2w_m']==t['target_c2w_m']
        if 'diagnostic_sha' in m:
            assert arm=='bypass'
            f=U/'diagnostics'/arm/key
            x=read(f/'result.json')
            assert sha(f/'result.json')==m['diagnostic_sha'] and sha(f/'rgb.npy')==sha(p/'rgb.npy')
            assert x['tuning']==orig['tuning'] and x['history']==orig['history']
            assert m['denoiser_source']==t['shared']['source_initial_sha']!=t['source_sha256']==m['readout_source']
            assert x['trace']['prior_latent_sha']!=t['prior_latent_sha']
            for name in ('source_sha256','method','noise_sha256','clip_sha256','camera_hashes'):
                assert x['trace'][name]==t[name]
        elif 'frozen_sha' in m:
            f=U/'frozen'/arm/key
            x=read(f/'result.json')
            assert sha(f/'result.json')==m['frozen_sha'] and sha(f/'rgb.npy')==sha(p/'rgb.npy')
            assert x['tuning']==orig['tuning'] and x['history']==orig['history']
            for name in ('source_sha256','prior_latent_sha','noise_sha256','clip_sha256','camera_hashes'):
                assert x['trace'][name]==t[name]
            if not t['gate_applied']:assert m['rgb_sha256']==orig['rgb_sha256']
        else:
            assert m['checkpoint']==loaded['sha256'] and m['steps']==(t['method']['steps'] if arm=='matched' else 4)
            if m['noncausal']:
                name='retake' if arm=='adapted' else arm
                expected=raw(U/'observed'/key/(name+'.npy'))
            elif arm=='still':
                expected=hashlib.sha256(np.repeat(np.load(q/'input.npy')[None],9,axis=0)).hexdigest()
            else:
                assert m['source_c2w_m']==m['target_c2w_m']
                expected=raw(q/'draft.npy')
            assert m['source_rgb_sha256']==expected
            if arm not in ('high','native'):
                assert m['hashes']['latents']==t['noise_sha256']
                assert m['hashes']['clip_feature']==t['clip_sha256']
                assert m['hashes']['control_camera_latents_input']==t['camera_hashes']['control_camera_latents_input']
            if arm in ('camera','adapted'):
                other=read(U/('draft' if arm=='camera' else 'retake')/key/'result.json')
                assert all(v==other['hashes'][k] for k,v in m['hashes'].items() if k!='out')
    print(arm,n,'paired',flush=True)

if __name__=='__main__':
    if not __debug__:raise SystemExit('Requires Python assertions enabled')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',nargs='+',default=[])
    args=p.parse_args()
    loaded=source()
    for f in sorted(U.glob('*-7.json')):verify(f.name[:-7],7,loaded)
    for arm in args.full:verify(arm,47,loaded)
