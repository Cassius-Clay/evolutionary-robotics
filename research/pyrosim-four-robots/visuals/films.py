"""Two real-time course cameras and synchronized traces from the same Pyrosim runs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import json,math,subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from PIL import Image,ImageDraw,ImageFont
import imageio_ffmpeg
import numpy as np
from evolve import ROOT,TASKS,read
W,H,FPS=1600,900,24
BG='#f4f7fa'
INK='#172e43'
MUTED='#50687b'
LINE='#cedae4'
WHITE='#ffffff'
GREEN='#057657'
OCHRE='#ab4a20'
BLUE='#146595'
DARK='#11273a'
LABELS={
'burrower':['Pull the tail through two narrow passages. Orange sleeves press against the walls.',
            'The shorter crawler pulses faster. Its leftmost sleeve must cross the green line.',
            'A longer stroke pulls the rear sleeve through sooner.',
            'The final stroke reaches 29 cm. The crawler covers the tunnel in 3.63 seconds.',
            'The same crawler faces two new tunnels. The first opening on the right is just 21 cm.'],
'acrobat':['Clear three gaps. The white stripe marks the center of each landing.',
           'The founder misses the first platform. Generation 4 clears all three gaps.',
           'Generation 8 loses the last jump. The wider foot in generation 15 lands safely.',
           'The winner stops an average of 3.75 mm from the center of the platforms.',
           'The same hopper faces wider gaps on the left and less grip on the right.'],
'scavenger':['Carry four yellow discs to the green nest on a single charge.',
             'The founder runs out of energy with the fourth disc aboard. Generation 12 gets home.',
             'The fingers grow longer while the opening between the tips narrows.',
             'The winner takes slightly longer but spends 2.62 fewer joules.',
             'On the right, the 32.6 cm disc is too wide for the 30.3 cm opening.'],
'amphibian':['Walk down the bank, then swim to the green flag. Blue shading marks the water.',
             'The shorter paddles on the right reach the shore 2.5 seconds sooner.',
             'Longer legs and smaller blades bring the crossing below 5.5 seconds.',
             'The walking and swimming rhythms differ by just 0.02 Hz.',
             'The same robot faces a slippery bank on the left and an opposing current on the right.']}
TESTS={'acrobat':('Wider gaps','Higher, less grip'),'scavenger':('Moved discs','Moved, larger discs'),
       'burrower':('Tight second opening','Tight first opening'),'amphibian':('Slippery bank','Opposing current')}
@lru_cache(None)
def font(size,bold):
    try:return ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial'+(' Bold' if bold else '')+'.ttf',size)
    except OSError:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family='DejaVu Sans',weight='bold' if bold else 'normal')),size)
def write(d,xy,s,size,fill=INK,bold=False,anc='lm',width=None):
    f=font(size,bold)
    while width and f.getlength(s)>width and size>12:
        size-=1
        f=font(size,bold)
    d.text(xy,s,font=f,fill=fill,anchor=anc)
def traits(t,row):
    a,b,c,d,e,f=row['traits'].values()
    return {'acrobat':f'Foot  {b*100:.1f} cm      Tilt  {f:.1f}°      Spring  {c:.0f} N/m',
            'burrower':f'{a} sleeves      Stroke  {d*100:.1f} cm      Pulse  {e:.2f} Hz',
            'amphibian':f'{a} legs      Leg  {b:.1f} cm      Blade  {c:.1f} cm',
            'scavenger':f'Fingers  {100*b:.1f} cm      Opening  {100*c:.1f} cm'}[t]
def trace(t,a):
    sc=a['scene']
    if t=='acrobat':return [next(g[1][2] for g in frame if g[-1]=='body') for frame in sc['frames']]
    if t=='amphibian':return [g[0] for g in sc['focus']]
    if t=='burrower':return [min(v[1][0] for v in f if v[-1] in ('accent','body')) for f in sc['frames']]
    return [sum(v[-1]=='delivered' for v in frame) for frame in sc['frames']]
def live(t,n,shot,k):
    met=shot['metrics']
    if k==len(shot['scene']['frames'])-1:
        done=met['success']
        if t=='scavenger':return f"{met['delivered']}/4 home   ·   {met['energy_used_J']:.1f} J"
        if t=='acrobat':return f"{met['gaps_cleared']}/3 landed"+(f"   ·   {met['mean_error_m']*1000:.1f} mm error" if done else '')
        return ('Finished' if done else 'Short')+f'   ·   {n:.2f} m'
    if t=='scavenger':return f'{n} / 4 home'
    if t=='acrobat':return f'Head height   {n:.2f} m'
    return ('Tail' if t=='burrower' else 'Hull')+f'   {n:.2f} m'
def pair(t,seed,series,i):
    two=series[2*i:2*i+2]
    traces=list(map(lambda a:trace(t,a),two))
    high={'acrobat':max(1.5,math.ceil(max(map(max,traces))*2)/2),'burrower':2.6,'scavenger':4,'amphibian':4.75}[t]
    low={'acrobat':min(0,math.floor(min(map(min,traces))*2)/2),'burrower':-1.65,'scavenger':0,'amphibian':0}[t]
    times=[s['scene']['duration'] for s in two]
    end=math.ceil(max(times))
    label={'acrobat':'Head height (m)','burrower':'Tail position (m)','scavenger':'Discs home','amphibian':'Hull position (m)'}[t]
    base=Image.new('RGB',(W,H),BG)
    d=ImageDraw.Draw(base)
    d.rectangle((0,0,W,113),INK)
    what=('First changes','Middle generations','Final selection','New courses')[i]
    write(d,(38,37),f'{t.title()}   /   {what}',38,WHITE,True)
    write(d,(38,83),LABELS[t][i+1],24,'#e2eaf3',False,'lm',1290)
    write(d,(1561,36),'PYROSIM    /    LUDOBOTS',21,'#b4dfec',True,'rm')
    write(d,(1561,83),f'Seed {seed}     •     {i+1} / 4',21,WHITE,False,'rm')
    d.line((800,588,800,H),LINE,2)
    xx=[]
    for j,shot in enumerate(two):
        offset=j*800
        row=shot['row']
        gen=row['birth']
        sn=(('Founder' if gen==0 else 'Winner' if 2*i+j==5 else 'Ancestor')+f'   /   G{gen:02}') if i<3 else f'G{gen:02}   /   '+TESTS[t][j]
        write(d,(offset+36,626),sn,30,INK,True,'lm',395)
        write(d,(offset+36,672),traits(t,row),23,MUTED,False,'lm',730)
        x1,x2=offset+77,offset+756
        top,bot=749,840
        write(d,(x1,717),label,20,MUTED,True)
        for level,value in ((top,high),(bot,low)):
            write(d,(x1-12,level),f'{value:g}',17,MUTED,False,'rm')
        for level in (top,(top+bot)//2,bot):d.line((x1,level,x2,level),LINE,2)
        for unit in range(0,end+1,2 if end>6 else 1):
            u=x1+round(unit/end*(x2-x1))
            d.line((u,top,u,bot),LINE,1)
            write(d,(u,865),str(unit)+'s',17,MUTED,False,'mm')
        if low<0:
            zero=bot-(bot-top)*(0-low)/(high-low)
            d.line((x1,zero,x2,zero),'#a6b9c8',2)
        curve=[]
        for k,n in enumerate(traces[j]):
            tm=min(k/24,times[j])
            curve.append((x1+round((x2-x1)*tm/end),bot-round((bot-top)*(n-low)/(high-low))))
        xx.append(curve)
    return base,traces,xx,times
def draw(t,series,i,pair_data,tick,source):
    base,traces,xx,times=pair_data
    im=base.copy()
    d=ImageDraw.Draw(im)
    for j in (0,1):
        off=j*800
        key=2*i+j
        shot=series[key]
        k=min(tick,len(traces[j])-1)
        done=k==len(traces[j])-1
        secs=min(tick/FPS,times[j])
        colour=OCHRE if not j else BLUE
        result=GREEN if shot['metrics']['success'] else OCHRE
        write(d,(off+762,626),live(t,traces[j][k],shot,k),24,result if done else INK,True,'rm',340)
        write(d,(off+760,717),f'{secs:.2f} s',21,colour,True,'rm')
        line=xx[j][:k+1]
        if len(line)>1:d.line(line,colour,5,joint='curve')
        x,y=line[-1]
        d.ellipse((x-7,y-7,x+7,y+7),colour)
        im.paste(source(key,k),(off,114))
    d.rectangle((798,114,801,587),INK)
    return im
def film(t,preview=False):
    folder=ROOT/'results'/t
    seed=read(folder/'summary.json')['featured_seed']
    d=read(folder/f'{seed}-scenes.json.gz')
    series=d['shots']+d['tests']
    target=ROOT/'movies'
    target.mkdir(exist_ok=True)
    path=target/(t.title()+'-Pyrosim.mp4')
    @lru_cache(maxsize=8)
    def source(key,k):
        p=ROOT/'cache'/t/f'{key}_{k:03}.jpg'
        with Image.open(p) as image:return image.convert('RGB')
    if not preview:
        cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
             '-s',f'{W}x{H}','-framerate',str(FPS),'-i','pipe:0','-c:v','libx264','-preset','veryfast',
             '-threads','2','-crf','16','-pix_fmt','yuv420p','-movflags','+faststart','-metadata',
             'title=Pyrosim | '+t.title(),str(path)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    info={'task':t,'seed':seed,'fps':FPS,'frames':0,'starts':[],'births':[shot['row']['birth'] for shot in series]}
    try:
        for i in range(4):
            data=pair(t,seed,series,i)
            total=max(map(len,data[1]))
            info['starts'].append(info['frames'])
            if preview:
                idx=int(total*.62)
                draw(t,series,i,data,idx,source).resize((1024,576),Image.Resampling.LANCZOS).save(ROOT/'qa'/f'{t}-{i}.jpg',quality=91)
                continue
            for tick in range(total):
                im=draw(t,series,i,data,tick,source)
                b=im.tobytes()
                n=1+(11 if tick==0 else 34 if tick==total-1 else 0)
                for _ in range(n):proc.stdin.write(b)
                info['frames']+=n
    finally:
        if not preview:
            proc.stdin.close()
            if proc.wait():raise RuntimeError(t+' encoder failed')
    if not preview:
        (target/(t+'.json')).write_text(json.dumps(info))
        print(info,flush=True)
if __name__=='__main__':
    names=[arg for arg in sys.argv[1:] if arg in TASKS] or list(TASKS)
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(film,names,['--preview' in sys.argv]*len(names)))

