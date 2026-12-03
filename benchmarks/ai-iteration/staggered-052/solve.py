"""Time synchronized GPU stepping and export particle coordinates from the same restart."""
import argparse
import time
from pathlib import Path
import numpy as np
from protocol import CASE, digest, load, save_new
from card import verify_card

def main():
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('name')
    p.add_argument('settings',type=Path)
    a=p.parse_args()
    run=load(a.settings)
    a.out.mkdir(parents=True,exist_ok=True)
    target=a.out/(a.name+'.npz')
    if target.exists():
        raise FileExistsError(target)
    card=verify_card()
    import taichi as ti
    from physicalai_engine.solver import Tank
    from physicalai_engine.trajectory import record
    ti.init(arch=ti.cuda,enable_fallback=False,default_fp=ti.f32)
    if ti.lang.impl.current_cfg().arch!=ti.cuda:
        raise RuntimeError('CUDA required')
    sub=run['steps_per_frame']
    interval=CASE['output_interval_s']
    times=np.arange(1+round(CASE['duration_s']/interval))*interval
    tank=Tank(run['fluid_mm']/1000,CASE['height_m'],interval/sub,CASE['boxes_m'],obstacle_spacing=run['solid_mm']/1000)
    initial=tank.x.to_numpy()
    n=tank.nwater
    assert np.isclose(tank.volume*n,1.228*CASE['height_m'])
    for _ in range(12):
        tank.step()
    ti.sync()
    tank.x.from_numpy(initial)
    tank.v.fill(0)
    tank.acceleration.fill(0)
    tank.pressure.fill(0)
    tank.density.fill(1000)
    ti.sync()
    np.testing.assert_array_equal(tank.x.to_numpy(),initial)
    segments=[]
    started=time.perf_counter()
    with record(target,times,tank,run['fluid_mm']/1000,CASE['height_m'],'cuda') as emit:
        emit(0,initial[:n])
        for i in range(1,len(times)):
            begin=time.perf_counter()
            for _ in range(sub):
                tank.step()
            ti.sync()
            segments.append(time.perf_counter()-begin)
            xyz=tank.x.to_numpy()[:n]
            if not np.isfinite(xyz).all(): raise ValueError('Nonfinite coordinates')
            emit(i,xyz)
    wall=time.perf_counter()-started
    meta=dict(settings=run,solve_s=sum(segments),segments_s=segments,warm_with_particle_export_s=wall,
              particle_count=n,particle_litres=tank.volume*1000,card=card,sha256=digest(target),taichi=ti.__version__)
    save_new(target.with_suffix('.json'),meta)
    print(a.name,'%.3f s'%meta['solve_s'],flush=True)
if __name__=='__main__':main()
