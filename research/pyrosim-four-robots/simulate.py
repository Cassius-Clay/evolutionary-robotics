"""View one Pyrosim family member with an orbitable course camera."""
from pathlib import Path
import argparse,sys,time,importlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'code'))
sys.path.insert(0,str(ROOT/'visuals'))
from evolve import read,TASKS,SEEDS

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('task',choices=TASKS)
    a.add_argument('--seed',type=int,choices=SEEDS)
    a.add_argument('--shot',type=int,choices=range(1,9),default=6,help='1 founder, 2–5 ancestors, 6 winner, 7 and 8 changed courses')
    a.add_argument('--resimulate',action='store_true',help='Compute and verify this trial before playback')
    a.add_argument('--headless',action='store_true',help='Report measurements without opening the GUI')
    a.add_argument('--speed',type=float,choices=(.25,.5,1,2),default=1)
    args=a.parse_args()
    info=read(ROOT/'prior'/f'{args.task}.json')
    seed=args.seed or info['featured_seed']
    idx=args.shot-1
    group=next(s for s in info['runs'] if s['seed']==seed)
    subject=group['shots'][min(idx,5)]
    ref=subject if idx<6 else group['tests'][idx-6]
    if args.resimulate:
        from replay import evaluate
        m=importlib.import_module(args.task)
        trial=evaluate(m,subject,max(0,idx-5))
        assert all(abs(float(v)-float(ref['metrics'][k]))<1e-8 for k,v in trial['metrics'].items())
        assert abs(ref['score']-trial['score'])<1e-8
    else:
        doc=read(ROOT/'results'/args.task/f'{seed}-scenes.json.gz')
        trial=(doc['shots']+doc['tests'])[idx]
    print(args.task,seed,'generation',trial['row']['birth'],trial['row']['traits'],trial['metrics'])
    if args.headless:return
    from stage import Stage,p
    film=Stage(args.task,trial['scene'],gui=True)
    frames=trial['scene']['frames']
    print('Space pauses or resumes. C toggles automatic tracking. R restarts. Escape closes.')
    t=0
    paused=False
    auto=True
    last=time.monotonic()
    try:
        while p.isConnected(film.c):
            keys=p.getKeyboardEvents(physicsClientId=film.c)
            def pressed(code):return keys.get(code,0)&p.KEY_WAS_TRIGGERED
            if pressed(27) or pressed(ord('q')):break
            if pressed(ord(' ')):paused=not paused
            if pressed(ord('c')):auto=not auto
            if pressed(ord('r')):t=0.
            now=time.monotonic()
            if not paused:t+=args.speed*(now-last)
            last=now
            if t>trial['scene']['duration']+1.25:t=0.
            k=min(int(t*24),len(frames)-1)
            film.update(k)
            if auto:
                pos,d,yaw,pitch=film.moves[k]
                p.resetDebugVisualizerCamera(d,yaw,pitch,pos,physicsClientId=film.c)
            time.sleep(1./60)
    finally:film.close()
if __name__=='__main__':main()
