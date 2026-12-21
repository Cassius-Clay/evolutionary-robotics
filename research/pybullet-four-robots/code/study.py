"""Run one of the four matched PyBullet studies. All saved poses are from the scoring simulator."""
import importlib
import importlib.metadata
import hashlib
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import sys
import os

import numpy as np
from evolve import ROOT, TASKS, SEEDS, run_seed, read, write, test

def clock():
    return datetime.now(timezone.utc).isoformat()

def manifest(task):
    paths=['code/evolve.py','code/study.py','code/checked.py',f'code/{task}.py',
           f'code/original_{task}.py','protocols/series.md',f'protocols/{task}.md',
           'requirements.txt','prior/frozen.json']
    return {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in paths}

def motion(module, g, reference, case=0):
    score,metrics,scene=module.simulate(np.asarray(g),case,True)
    assert abs(score-reference['score']) < 1e-8 and metrics==reference['metrics']
    return dict(score=score,metrics=metrics,scene=scene)

def worker(task, seed):
    new=importlib.import_module(task)
    old=importlib.import_module('original_'+task)
    folder=ROOT/'results'/task
    fixed=read(ROOT/'prior/frozen.json')[task][str(seed)]
    start=clock()
    prior={key:[test(new,np.array(g),case) for case in (0,1,2)] for key,g in fixed.items()}
    print(task,seed,'previous champion completion in PyBullet', [int(v['metrics']['success']) for v in prior['champion']],flush=True)
    res,run=run_seed(new,seed)
    write(folder/f'{seed}.json.gz',res)
    chain=run['lineage']
    ix=np.linspace(0,len(chain)-1,min(len(chain),6)).round().astype(int)
    chosen=[chain[i] for i in ix]
    def vector(row):
        return res['evolved'][row['id']]['genes']
    shots=[dict(row=row,**motion(new,vector(row),row)) for row in chosen]
    g=fixed['champion']
    classic=motion(old,g,test(old,np.array(g)))
    transfer=motion(new,g,prior['champion'][0])
    tests=[motion(new,vector(chain[-1]),v,i+1) for i,v in enumerate(run['tests']['evolved'])]
    write(folder/f'{seed}-scenes.json.gz',dict(shots=shots,classic=classic,transfer=transfer,tests=tests))
    run['previous_in_pybullet']=prior
    run['started']=start
    run['finished']=clock()
    run['process']=os.getpid()
    write(folder/f'{seed}-summary.json',run)
    print(task,seed,'new winner',run['champion']['metrics'],'uniform',run['random']['metrics'],flush=True)
    return run

def main(task):
    assert task in TASKS
    start=clock()
    hashes=manifest(task)
    print('PyBullet',importlib.metadata.version('pybullet'),task,'start',start,flush=True)
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        runs=list(pool.map(worker,[task]*len(SEEDS),SEEDS))
    median=sorted(runs,key=lambda r:(r['champion']['score'],r['seed']))[2]
    assert hashes==manifest(task)
    summary={'task':task,'start_utc':start,'end_utc':clock(),'hashes':hashes,'runs':runs,
             'featured_seed':median['seed'],'worker':os.getpid(),
             'pybullet':importlib.metadata.version('pybullet'),'github_run_id':os.getenv('GITHUB_RUN_ID')}
    folder=ROOT/'results'/task
    write(folder/'summary.json',summary)
    for method in ('initial','champion','random'):
        print(method,'training',sum(r[method]['metrics']['success'] for r in runs),'/5',flush=True)
    print('Featured',median['seed'],'births',[k['birth'] for k in median['lineage']],flush=True)
    import checked
    check,comparisons,lineages=checked.verify_task(task)
    write(folder/'verification.json',check)
    checked.publish(task+'/runs.csv',comparisons)
    checked.publish(task+'/lineages.csv',lineages)
    paths=sorted(p for p in folder.iterdir() if p.name!='SHA256SUMS')
    (folder/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in paths))

if __name__=='__main__':
    main(sys.argv[1])
