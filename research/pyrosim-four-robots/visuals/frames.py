"""Render every recorded checkpoint frame once to the local film cache."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from stage import Stage,series,TASKS,ROOT
from concurrent.futures import ProcessPoolExecutor
import time

W=800
H=474
def capture(t):
    seed,shots=series(t)
    cache=ROOT/'cache'/t
    cache.mkdir(exist_ok=True,parents=True)
    start=time.time()
    count=0
    for i,shot in enumerate(shots):
        scene=shot['scene']
        s=Stage(t,scene)
        try:
            for j in range(len(scene['frames'])):
                im=s.render(j,W,H)
                im.save(cache/f'{i}_{j:03}.jpg',quality=96,subsampling=0)
                count+=1
        finally:s.close()
        print(t,i,count,round(time.time()-start,1),flush=True)
    return count
if __name__=='__main__':
    chosen=sys.argv[1:] or ['acrobat','burrower','scavenger','amphibian']
    assert all(t in TASKS for t in chosen)
    with ProcessPoolExecutor(max_workers=2) as e:print(list(e.map(capture,chosen)))
