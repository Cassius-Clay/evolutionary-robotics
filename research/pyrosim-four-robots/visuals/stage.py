"""Ludobots 3D replay stage. Reads the GitHub poses. No physics is advanced."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import numpy as np
import pybullet as p
import pybullet_data
from PIL import Image
import course
from evolve import ROOT,TASKS,read

ID=(0,0,0,1)
FLOOR={'acrobat':-.957,'scavenger':-.002,'burrower':-.31,'amphibian':-1.04}
COLORS={'body':'274566','metal':'8299ad','dark':'26374e','joint':'536eb0',
        'accent':'22a8ae','gold':'ffb025','platform':'8192a4','wall':'627d9b',
        'ground':'a8b1ba','goal':'49ae92','nest':'137664','cargo':'ed8b1f',
        'delivered':'24bd89','water':'32a3c1','stripe':'fff9ef','orange':'ff8b24',
        'deep':'26799a','lagoon':'93ddeb','marker':'d34f3d','grip':'bc536f'}
def color(key):
    rgb=COLORS[key]
    return tuple(int(rgb[i:i+2],16)/255 for i in (0,2,4))+(1.,)

def series(task,seed=None):
    folder=ROOT/'results'/task
    if seed==None:seed=read(folder/'summary.json')['featured_seed']
    s=read(folder/f'{seed}-scenes.json.gz')
    return seed,s['shots']+s['tests']

def points(task,frame):
    for i,(kind,pos,q,size,role) in enumerate(frame):
        x,y,z=pos
        if task=='scavenger' and role=='ground':continue
        if task=='amphibian' and role=='water':continue
        if task=='burrower' and role=='wall':
            role='platform' if z>0 else 'wall'
        if task=='scavenger' and role=='body' and kind=='box':
            role='accent'
        if task=='burrower' and role in ('body','accent'):
            role='orange' if role=='accent' else 'accent'
        if task=='acrobat' and role=='body':role='orange'
        if task=='amphibian' and role=='accent' and i%10==2:role='grip'
        if task=='amphibian' and role=='ground' and i==2:role='deep'
        if task=='amphibian' and role=='goal':
            pos=(x,.515,.007)
            size=(.037,.315,.012)
        yield kind,pos,q,size,role

def set_dressing(task,scene):
    frame=scene['frames'][0]
    def box(pos,size,role):return ('box',pos,ID,size,role)
    if task=='acrobat':
        for i,(_,center,q,dims,role) in enumerate(frame[:4]):
            x,y,z=center
            w,b,h=dims
            yield box((x,y,z+h/2+.0005),(w,b,.002),'goal' if i==3 else 'body')
            yield box((x,y,z+h/2+.002),(.024,b,.002),'stripe')
            for s in (-1,1):
                yield box((x+s*(w/2-.023),0,z+h/2+.002),(.038,b,.002),'orange')
    if task=='burrower':
        for j in range(-15,34):
            x=j/5
            yield box((x,-.305,-.306),(.009,.105 if j%5==0 else .055,.005),'dark')
        yield box((2.44,-.355,-.301),(.037,.33,.01),'goal')
    if task=='amphibian':
        yield box((4.625,.662,-.48),(4.75,.024,.943),'lagoon')
        yield box((4.625,.66,.004),(4.75,.036,.018),'deep')
        yield box((4.625,-.675,-.023),(4.75,.018,.041),'water')
        yield box((2.25,0,.001),(.028,1.35,.003),'orange')
        yield box((4.55,.63,.105),(.024,.024,.21),'dark')
        yield box((4.65,.63,.173),(.19,.018,.095),'goal')
    if task=='scavenger':
        for s in (-1,1):
            yield box((3.8*s,0,0),(.02,4.51,.01),'metal')
            yield box((0,2.25*s,0),(7.6,.02,.01),'metal')

def camera(task,scene):
    centers=np.asarray(scene['focus'],float)
    w={'acrobat':5,'scavenger':5,'amphibian':3,'burrower':3}[task]
    if task=='scavenger':
        # Center the two tips and the hub together.
        for j,frame in enumerate(scene['frames']):
            centers[j,:2]=.69*centers[j,:2]+.155*(np.array(frame[-1][1][:2])+np.array(frame[-6][1][:2]))
    kernel=np.exp(-.5*(np.arange(-2*w,2*w+1)/w)**2)
    arr=np.apply_along_axis(lambda v:np.convolve(np.pad(v,2*w,mode='edge'),kernel/kernel.sum(),mode='valid'),0,centers)
    if task=='burrower':
        span=max(max(v[1][0] for v in f if v[-1] in ('accent','body'))-min(v[1][0] for v in f if v[-1] in ('accent','body')) for f in scene['frames'])
        d=max(1.62,(span+.69)/1.22)
        return [([x+.04,0.,-.04],d,15,-17) for x,y,z in arr]
    if task=='acrobat':return [([x+.185,0,z-.03],2.47,20,-26) for x,y,z in arr]
    if task=='scavenger':return [([x,y,.04],2.38,26,-56) for x,y,z in arr]
    return [([x+.075,0,z-.11],1.70,20,-20) for x,y,z in arr]

class Stage:
    """One independent camera. Pyrosim writes URDF solids for the rigid pieces.
    Variable-length actuator covers are visual-only Bullet primitives."""
    def __init__(self,task,scene,gui=False):
        self.task=task
        self.scene=scene
        self.c=p.connect(p.GUI if gui else p.DIRECT)
        c=self.c
        if gui:p.configureDebugVisualizer(p.COV_ENABLE_GUI,0,physicsClientId=c)
        self.moves=camera(task,scene)
        self.colors={}
        self.prev={}
        p.setAdditionalSearchPath(pybullet_data.getDataPath(),physicsClientId=c)
        scale={'acrobat':.59,'burrower':.35,'scavenger':.49,'amphibian':.39}[task]
        p.loadURDF('plane.urdf',(0,0,FLOOR[task]),globalScaling=scale,useFixedBase=True,physicsClientId=c)
        self.fixed=list(set_dressing(task,scene))
        parts=list(points(task,scene['frames'][0]))+self.fixed
        self.standard={tuple(a[3]) for a in parts}
        self.parts=[None]*len(parts)
        self.update(0)
    def shape(self,kind,dims):
        if dims in self.standard:
            fn=course.model('Replay',[('Section',kind,dims,0,None,None)])
            return p.loadURDF(str(fn),useFixedBase=True,physicsClientId=self.c)
        if kind=='cylinder':
            geom=p.createVisualShape(p.GEOM_CYLINDER,radius=dims[0],length=dims[1],physicsClientId=self.c)
        elif kind=='box':
            geom=p.createVisualShape(p.GEOM_BOX,halfExtents=[x/2 for x in dims],physicsClientId=self.c)
        elif kind=='sphere':
            geom=p.createVisualShape(p.GEOM_SPHERE,radius=dims[0],physicsClientId=self.c)
        return p.createMultiBody(baseMass=0,baseVisualShapeIndex=geom,physicsClientId=self.c)
    def update(self,idx):
        c=self.c
        for i,(kind,pos,q,dims,role) in enumerate([*points(self.task,self.scene['frames'][idx]),*self.fixed]):
            dims=tuple(dims)
            hold=self.parts[i]
            if hold and hold[0]==dims and hold[1]==kind:
                uid=hold[2]
            else:
                if hold:
                    p.removeBody(hold[2],physicsClientId=c)
                    self.prev.pop(hold[2],None)
                    self.colors.pop(hold[2],None)
                uid=self.shape(kind,dims)
                self.parts[i]=(dims,kind,uid)
            if self.colors.get(uid)!=role:
                p.changeVisualShape(uid,-1,rgbaColor=color(role),physicsClientId=c)
                self.colors[uid]=role
            if self.prev.get(uid)!=(pos,q):
                p.resetBasePositionAndOrientation(uid,pos,q,physicsClientId=c)
                self.prev[uid]=(pos,q)
    def render(self,idx,width=720,height=454):
        self.update(idx)
        target,d,yaw,pitch=self.moves[idx]
        view=p.computeViewMatrixFromYawPitchRoll(target,d,yaw,pitch,0,2)
        proj=p.computeProjectionMatrixFOV(44,width/height,.028,35)
        raw=p.getCameraImage(width,height,viewMatrix=view,projectionMatrix=proj,lightDirection=[-3,-4,8],
          lightColor=[1.,1.,1.],lightAmbientCoeff=.55,lightDiffuseCoeff=.57,lightSpecularCoeff=.06,
          shadow=1,renderer=p.ER_TINY_RENDERER,flags=p.ER_NO_SEGMENTATION_MASK,physicsClientId=self.c)
        rgb=np.asarray(raw[2],dtype=np.uint8).reshape(height,width,4)[:,:,:3]
        if self.task=='amphibian':
            # Tint the actual pixels below the water line for a transparent cutaway.
            depth=np.asarray(raw[3]).reshape(height,width)
            inv=np.linalg.inv(np.array(proj).reshape(4,4).T@np.array(view).reshape(4,4).T).astype(np.float32)
            xx,yy=np.linspace(-1,1,width,dtype='f')[None,:],np.linspace(1,-1,height,dtype='f')[:,None]
            zz=2*depth-1
            def unproj(r):return r[0]*xx+r[1]*yy+r[2]*zz+r[3]
            w=unproj(inv[3])
            inside=(unproj(inv[0])>=2.25*w)&(np.abs(unproj(inv[1]))<.68*w)&(unproj(inv[2])<0)
            rgb=rgb.copy()
            rgb[inside]=np.minimum(rgb[inside]*.66+np.array([2,55,77]),255).astype(np.uint8)
        return Image.fromarray(rgb)
    def close(self):
        if p.isConnected(self.c):p.disconnect(self.c)

def preview(task):
    seed,a=series(task)
    image=Image.new('RGB',(1440,908))
    for i,(j,fraction) in enumerate([(0,.21),(5,.44),(5,.78),(7,.96)]):
        scene=a[j]['scene']
        v=Stage(task,scene)
        frame=v.render(round((len(scene['frames'])-1)*fraction))
        image.paste(frame,((i%2)*720,(i//2)*454))
        v.close()
    image.thumbnail((1000,670))
    image.save(ROOT/'qa'/f'{task}-stage.jpg',quality=91)
if __name__=='__main__':
    for t in sys.argv[1:] or TASKS:preview(t)

