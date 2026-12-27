"""Read-only replay provenance. Re-decode observed wide frames before checking the future."""
from __future__ import annotations
import hashlib, argparse, io, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from V3.occlusion.evidence import ROOT, WIDE, HEAD, TRUTH, REVIEW, read, sha, native
from V3.visibility.visual import font

RUN=ROOT/'runs/v3-reentry-20261214'
PREV=ROOT/'runs/v3-occlusion-20261214'

def causal(folder,key,row):
    m=read(folder/key/'result.json')
    driver=read(folder/key/'driver.json')
    t=m['trace']
    info=t['shared']
    assert info['shared_sha256']==info['feature_used']==driver['shared']['sha256']
    assert info['same_storage'] and info['delta_uve_rms']>0
    r=info['retrieval']
    ids=m['history']
    last=row['anchor']
    assert last==driver['cutoff_frame']==ids[-1] and len(ids)==16 and np.min(np.diff(ids))>0
    assert row['sha256']==sha(WIDE/(key+'.npz'))
    with np.load(WIDE/(key+'.npz'),allow_pickle=False) as f:
        assert f['ids'].tolist()==ids[-4:] and hashlib.sha256(f['rgb'][-1].tobytes()).hexdigest()==m['wide_sha256']
        assert np.array_equal(f['rgb'][-1,:,192:640],np.load(folder/key/'input.npy'))
        cutoff=float(f['times'][-1])
    bank=r.get('bank',{})
    assert all(i<=last for i in bank.get('ids',[]))
    assert all(t<=cutoff for t in [*bank.get('times',[]),*bank.get('speed_times',[]),*r.get('observed_times',[])])
    for item in r.get('arrivals',[]):
        assert item['past_frames']==ids[-2:]
    before=read(PREV/'daylight'/key/'result.json')
    assert all(before[v]==m[v] for v in ['wide_sha256','input_sha256','tuning','history','projection','seed'])
    assert all(before['trace'][v]==t[v] for v in ('noise_sha256','camera_hashes','target_c2w_m','clip_sha256','method'))
    return dict(cutoff=last,wide=ids[-4:],bank=bank.get('ids',[]),same_rgb=m['rgb_sha256']==before['rgb_sha256'],
                arrivals=r.get('arrivals',[]),ground=info.get('ground'),uve_call=info['call'],feature_sha=info['feature_used'])

def decode(key,geom,raw,row,record,canvas):
    from V2.atlas_factor.prepare import av,cv2
    file=raw/row['folder']/'video.hevc'
    assert sha(file)==row['video_sha256']
    observed=record['wide']
    imgs=[]
    matrix=np.array(geom['native'])@np.linalg.inv(np.array(geom['Kwide']))
    with av.open(str(file),format='hevc') as stream:
        stream.streams.video[0].thread_count=2
        for i,f in enumerate(stream.decode(video=0)):
            if i in observed:
                imgs.append(cv2.warpPerspective(f.to_ndarray(format='rgb24'),matrix,(832,256),
                            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE))
            if i==observed[-1]:break
    a=np.stack(imgs)
    assert np.array_equal(a,np.load(WIDE/(key+'.npz'))['rgb'])
    for ent in record['arrivals']:
        # Recompute the two-frame correlation with OpenCV on the original registered pixels.
        q=ent['match']
        l,y,r,b=map(round,ent['box'][:4])
        assert l>416 and (b-y)*6==q['support_px']
        g=a[-2:].mean(-1,dtype=np.float32)
        x0=l+q['dx'];y0=y+q['dy']
        patch=g[1,y:b,l:l+6]
        match=cv2.matchTemplate(g[0,y-6:b+6,l+12:],patch,cv2.TM_CCOEFF_NORMED)
        iy,ix=np.unravel_index(match.argmax(),match.shape)
        assert [int(ix)+12,int(iy)-6]==[q['dx'],q['dy']]
        back=cv2.matchTemplate(g[1,y-6:b+6,l-96:],g[0,y0:y0+b-y,x0:x0+6],cv2.TM_CCOEFF_NORMED)
        v,u=np.unravel_index(back.argmax(),back.shape)
        assert [int(u)-96,int(v)-6]==q['fb']
        record['opencv_match']=dict(score=float(match.max()),reverse=float(back.max()),dx=int(ix)+12,dy=int(iy)-6)
        for j,(im,x,top,width) in enumerate(((imgs[-2],x0,y0,6),(imgs[-1],l,y,r-l))):
            tile=Image.fromarray(im[60:172,672:]).resize((640,448),Image.Resampling.NEAREST)
            draw=ImageDraw.Draw(tile)
            draw.rectangle((4*(x-672)-1,4*(top-60)-1,min(639,4*(x+width-672)),4*(top+b-y-60)),outline='#7cf5c6',width=2)
            canvas.paste(tile,(20+j*660,94))
    return dict(raw_rgb_sha256=hashlib.sha256(a.tobytes()).hexdigest(),history_frame_ids=observed)

def main(arm,check):
    folder=RUN/arm
    result=read(folder/'metrics.json')
    old={w['key']:w for w in read(WIDE/'index.json') if w['split']=='replay'}
    geom=read(WIDE/'geometry.json')
    raw=Path.home()/'.cache/huggingface/hub/datasets--commaai--comma2k19/snapshots'/geom['raw_snapshot']/'raw_data'
    segments={s['folder']:s for s in read(HEAD/'segments.json')}
    records={key:causal(folder,key,old[key]) for key in result['keys']}
    assert len(records)==47
    canvas=Image.new('RGB',(1340,594),'#101d29')
    pen=ImageDraw.Draw(canvas)
    pen.text((20,10),'同一台前视相机的右边缘   ·   预测之前和截止时刻',font=font(27,True),fill='#ffffff')
    pen.text((20,55),'原帧 218    只用 6 × 19 像素做反向核对',font=font(21,False),fill='#bde8fa')
    pen.text((680,55),'原帧 220    截止帧能看见完整车框',font=font(21,False),fill='#bde8fa')
    pen.text((20,554),'来源   comma2k19   ·   curve-05   ·   宽裁剪右侧 160 × 112 像素放大 4 倍   ·   绿色框只标记输入证据',font=font(19,False),fill='#bde8fa')
    for key in REVIEW:
        w=old[key]
        records[key].update(decode(key,geom,raw,w,records[key],canvas))
        records[key]['target']=native(w,geom,raw,np.load(TRUTH/(key+'.npy')),segments[w['folder']])
    assert 'opencv_match' in records['curve-05']
    buf=io.BytesIO()
    canvas.save(buf,format='PNG')
    for file,body in [('observed.png',buf.getvalue()),('trace.json',(json.dumps(records,ensure_ascii=False,indent=2)+'\n').encode())]:
        path=folder/file
        if check or path.exists():assert path.read_bytes()==body
        else:path.write_bytes(body)
    print('changed', [k for k,r in records.items() if not r['same_rgb']],records['curve-05']['opencv_match'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('arm')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    main(a.arm,a.check)
