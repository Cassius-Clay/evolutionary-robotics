"""Rebuild the 004 bodies using Pyrosim. Run directly in the project root."""
from pathlib import Path
from hashlib import sha256
import sys, importlib, importlib.metadata, json, os, math
from datetime import datetime, timezone

import numpy as np
import course
from evolve import ROOT,TASKS,read,write

def start():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def evaluate(m,subject,case=0):
    genes=np.array(subject['genes'],dtype=float)
    score,metrics,scene=m.simulate(genes,case,True)
    repeat,stats,_=m.simulate(genes,case,False)
    assert abs(repeat-score)<1e-8 and metrics.keys()==stats.keys()
    assert all(abs(float(metrics[k])-float(stats[k]))<1e-8 for k in metrics)
    assert len(scene['frames'])==len(scene['focus'])==1+math.ceil(scene['duration']*m.FPS-1e-8)
    assert all(len(a)>0 for a in scene['frames'])
    assert np.isfinite(np.array(scene['focus'])).all()
    row=dict(id=subject['id'],birth=subject['birth'],traits=m.phenotype(genes),score=score,metrics=metrics)
    return dict(score=score,metrics=metrics,scene=scene,row=row,case=case)

def run(t):
    assert t in TASKS
    m=importlib.import_module(t)
    start_time=start()
    subject=read(ROOT/'prior'/f'{t}.json')
    dest=ROOT/'results'/t
    dest.mkdir(parents=True,exist_ok=True)
    files=['code/course.py','code/replay.py','code/evolve.py',f'code/{t}.py',f'code/original_{t}.py',f'prior/{t}.json','requirements.txt']
    hashes={s:digest(ROOT/s) for s in files}
    libs={f.name:digest(f) for f in (course.LIB/'pyrosim').glob('*.py')}
    assert 'pyrosim.py' in libs
    results=[]
    for group in subject['runs']:
        seed=group['seed']
        shots=[evaluate(m,design) for design in group['shots']]
        tests=[evaluate(m,group['shots'][-1],i) for i in (1,2)]
        write(dest/f'{seed}-scenes.json.gz',dict(shots=shots,tests=tests))
        if seed==subject['featured_seed']:
            scenery=[s for s in shots[-1]['scene']['frames'][0] if s[0]=='box' and s[-1] in ('wall','ground','platform','goal','water')]
            if scenery:
                course.scenery(t+'_display',scenery)
        prior=group['shots']+group['tests']
        checks=[]
        for old,new in zip(prior,shots+tests,strict=True):
            checks.append(dict(birth=new['row']['birth'],id=new['row']['id'],case=new['case'],
                               score=new['score'],metrics=new['metrics'],
                               score_delta=new['score']-old['score'],
                               same_finish=bool(new['metrics']['success']==old['metrics']['success'])))
        results.append(dict(seed=seed,trials=checks))
        print(t,seed,'training success',checks[5]['metrics']['success'],
              'same outcome',sum(c['same_finish'] for c in checks),'/8',
              'max score delta',max(abs(c['score_delta']) for c in checks),flush=True)
    course.save_assets(dest/'models.zip')
    info={'task':t,'featured_seed':subject['featured_seed'],'start':start_time,'end':start(),
          'source_commit':os.getenv('GITHUB_SHA'),'github_run_id':os.getenv('GITHUB_RUN_ID'),
          'pybullet':importlib.metadata.version('pybullet'),'pyrosim_hashes':libs,'hashes':hashes,
          'assets':sorted(course.FILES),'runs':results}
    write(dest/'summary.json',info)
    outputs=[x for x in dest.iterdir() if x.name!='SHA256SUMS' and x.is_file()]
    (dest/'SHA256SUMS').write_text(''.join(digest(f)+'  '+f.name+'\n' for f in sorted(outputs)))
    assert any(s.endswith('.urdf') for s in course.FILES)
    print('Pyrosim verified',len(course.FILES),'files',len(results)*8,'scored pairs')
if __name__=='__main__':
    run(sys.argv[1])

