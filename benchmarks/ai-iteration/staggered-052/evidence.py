"""Read-only queries over a pair of independent SPH trajectories, using physical coordinates."""
import numpy as np
from protocol import CASE, digest, load
from physicalai_engine.trajectory import Trajectory
from physicalai_engine.detail import AXES, SHAPE, occupancy

TIMES=np.arange(33)*.025
REGION=np.array(CASE['objective_region_m'],float)
DOMAIN=np.array(CASE['domain_m'],float)
X,Y,Z=np.ix_(*AXES)
SOLID=np.zeros(SHAPE,dtype=bool)
for lo,hi in CASE['boxes_m']:
    SOLID|=(X>=lo[0])&(X<hi[0])&(Y>=lo[1])&(Y<hi[1])&(Z>=lo[2])&(Z<hi[2])

def inside(points,box):
    return ((points>=box[0])&(points<box[1])).all(axis=1)

class Run:
    def __init__(self,folder,name):
        path=folder/(name+'.npz')
        self.meta=load(path.with_suffix('.json'))
        if digest(path)!=self.meta['sha256']: raise ValueError('Trajectory checksum mismatch')
        with Trajectory(path) as tr:
            np.testing.assert_array_equal(tr.time,TIMES)
            assert tr.height==CASE['height_m'] and str(tr.data['backend'])=='cuda'
            self.litres=tr.volume*1000
            self.xyz=[tr.frame(i) for i in range(len(TIMES))]
        self.masks={}

    def wet(self,i):
        if i not in self.masks:
            field=occupancy(self.xyz[i],.03667,self.litres/1000,obstacle=SOLID)
            self.masks[i]=field>=.50
        return self.masks[i]

def frame_ids(window):
    return np.flatnonzero((TIMES>=window[0]-1e-8)&(TIMES<=window[1]+1e-8))

def scores(run,ref,box=REGION,window=(.5,.8)):
    idx=frame_ids(window)
    select=np.ix_(*[(axis>=box[0,k])&(axis<box[1,k]) for k,axis in enumerate(AXES)])
    hits=union=0
    vol=[]
    for i in idx:
        a,b=run.wet(i)[select],ref.wet(i)[select]
        hits+=int((a&b).sum());union+=int((a|b).sum())
        av=inside(run.xyz[i],box).sum()*run.litres
        bv=inside(ref.xyz[i],box).sum()*ref.litres
        vol.append([float(av),float(bv)])
    d=np.diff(vol,axis=1)
    return dict(iou=hits/union if union else None,volume_mae_L=float(np.abs(d).mean()),
                mean_test_L=float(np.mean(vol,axis=0)[0]),mean_reference_L=float(np.mean(vol,axis=0)[1]),
                wet_intersection=hits,wet_union=union,frames=len(idx),solve_s=run.meta['solve_s'])

def exchange(run,box,ids):
    was=inside(run.xyz[ids[0]],box)
    start=int(was.sum())
    inc=out=0
    for i in ids[1:]:
        wet=inside(run.xyz[i],box)
        inc+=int((~was&wet).sum());out+=int((was&~wet).sum());was=wet
    assert start+inc-out==int(was.sum())
    return dict(initial_L=start*run.litres,arrived_L=inc*run.litres,left_L=out*run.litres,final_L=int(was.sum())*run.litres)

def motion(run,box,ids):
    total=np.zeros(3);count=0
    for i in ids[1:]:
        before,after=run.xyz[i-1],run.xyz[i]
        keep=inside((before+after)/2,box)
        total+=((after[keep]-before[keep])/.025).sum(axis=0,dtype=float)
        count+=int(keep.sum())
    return dict(particle_intervals=count,mean_vxyz_m_s=(total/count).tolist() if count else None)

def query(cmd,run,ref):
    name=cmd['tool']
    names={'metrics','timeseries','partition','exchange','velocity'}
    if name not in names: raise ValueError('Unknown evidence tool')
    args=cmd.get('args',{})
    if not isinstance(args,dict) or set(args)-({'region','window','axis','bins'} if name=='partition' else {'region','window'}):
        raise ValueError('Unsupported query arguments')
    box=np.asarray(args.get('region',REGION),float)
    window=np.asarray(args.get('window',CASE['t_window_s']),float)
    if box.shape!=(2,3) or not np.isfinite(box).all() or not ((box[0]>=DOMAIN[0])&(box[1]<=DOMAIN[1])&(box[1]>box[0])).all():
        raise ValueError('region must be two valid XYZ corners inside tank')
    if window.shape!=(2,) or not np.isfinite(window).all() or not 0<=window[0]<window[1]<=.80:
        raise ValueError('window must be a physical time interval in [0,.80]')
    ids=frame_ids(window)
    if len(ids)<2: raise ValueError('Need at least two saved timestamps')
    if name=='metrics': value=scores(run,ref,box,window)
    elif name=='timeseries':
        value=[dict(t_s=round(float(TIMES[i]),3),**scores(run,ref,box,[TIMES[i],TIMES[i]])) for i in ids]
    elif name=='partition':
        axis=args.get('axis','x');bins=args.get('bins',3)
        if axis not in ('x','y','z') or type(bins)!=int or not 2<=bins<=6: raise ValueError('axis=x/y/z, bins=2..6')
        k='xyz'.index(axis);edges=np.linspace(box[0,k],box[1,k],bins+1)
        value=[]
        for low,high in zip(edges,edges[1:]):
            region=box.copy();region[:,k]=[low,high]
            value.append(dict(axis=axis,extent_m=[low,high],**scores(run,ref,region,window)))
    else:
        fn=exchange if name=='exchange' else motion
        value={label:fn(tr,box,ids) for label,tr in [('test',run),('reference',ref)]}
    return dict(tool=name,region_m=box.tolist(),time_s=window.tolist(),value=value)
