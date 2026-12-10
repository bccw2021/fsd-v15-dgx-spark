from .runtime import *
with torch.no_grad():
    engine=Engine()
    for s in ['day','night','nuscenes']:
        obs=observations(s)
        z,e,f,d=engine.encode(obs)
        print(s,z.shape,e.shape,f.shape,d.shape,flush=True)
