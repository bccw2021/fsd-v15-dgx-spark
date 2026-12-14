from .layers import render,count,sample,readout
dependencies=['layers.py']
def identity(t,p,z,meta,k,pose):return p,z
def condition(engine,driver,shot,extra):
    return render(engine,driver,shot,extra,identity)
