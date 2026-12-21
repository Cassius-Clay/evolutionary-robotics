"""Build dynamics models using the Ludobots Pyrosim shipped with the project.

The course writer supplies links, origins, prismatic joints, models and files.
Fill in dimensions, inertia, collision primitives and limits beyond its unit
box defaults. Source files in pyrosim/ remain unmodified.
"""
import hashlib
from pathlib import Path
import math
import sys
from tempfile import TemporaryDirectory
from xml.etree import ElementTree as ET
import zipfile

import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT if (ROOT/'pyrosim'/'pyrosim.py').exists() else ROOT.parents[1]
sys.path.insert(0, str(LIB))
import pyrosim.pyrosim as pyrosim

CACHE = TemporaryDirectory(prefix='ludobots-models-')
STORE = Path(CACHE.name)
FILES = {}


def _asset(name, kind, values):
    key = hashlib.sha256(repr(values).encode()).hexdigest()[:20]
    path = STORE/f'{name}-{key}.{kind}'
    FILES[path.name] = path
    return path


def _inertia(shape, size, mass):
    if shape == 'sphere':
        return (0.4*mass*size[0]**2,)*3
    if shape == 'cylinder':
        r, h = size
        return (mass*(3*r*r+h*h)/12,)*2 + (mass*r*r/2,)
    if shape == 'empty':
        return 0., 0., 0.
    x,y,z = size
    return (mass*(y*y+z*z)/12, mass*(x*x+z*z)/12, mass*(x*x+y*y)/12)


def model(name, links):
    path = _asset(name, 'urdf', links)
    if path.is_file():
        return path
    pyrosim.Start_URDF(str(path))
    for label, shape, size, mass, parent, axis in links:
        if parent is not None:
            pyrosim.Send_Joint(name=parent+'_'+label, parent=parent, child=label,
                               type='prismatic', position=(0.,0.,0.), axis=axis)
        pyrosim.Send_Cube(name=label, pos=(0.,0.,0.),
                          size=size if shape=='box' else (1.,1.,1.))
    pyrosim.End()
    xml = ET.parse(path)
    root = xml.getroot()
    root.set('name',name)
    for link, row in zip(root.findall('link'),links,strict=True):
        label,shape,size,mass,parent,axis = row
        assert label == link.get('name')
        assert all(math.isfinite(v) and v>0 for v in size)
        assert mass>=0 and math.isfinite(mass)
        link.find('inertial/mass').set('value',str(mass))
        inertia=link.find('inertial/inertia')
        for attr, val in zip(('ixx','iyy','izz'),_inertia(shape,size,mass)):
            inertia.set(attr,str(val))
        for tag in ('collision','visual'):
            part=link.find(tag)
            if shape=='empty':
                link.remove(part)
            elif shape!='box':
                geom=part.find('geometry')
                geom.clear()
                if shape=='sphere':
                    ET.SubElement(geom,'sphere',radius=str(size[0]))
                elif shape=='cylinder':
                    ET.SubElement(geom,'cylinder',radius=str(size[0]),length=str(size[1]))
                else:
                    raise ValueError(shape)
        if shape!='empty':
            material=link.find('visual/material')
            material.set('name',label+'Color')
            material.find('color').set('rgba','0.17 0.59 0.63 1' if parent else '0.16 0.25 0.37 1')
    for limit in root.iter('limit'):
        limit.attrib.update(lower='-32',upper='32',effort='200',velocity='100')
    ET.indent(xml)
    xml.write(path,encoding='utf-8',xml_declaration=True)
    return path


def assembly(client,name,links,pos=(0.,0.,0.),fixed=False):
    path=model(name,links)
    body=p.loadURDF(str(path),basePosition=pos,useFixedBase=fixed,
                    flags=p.URDF_MAINTAIN_LINK_ORDER,physicsClientId=client)
    if client==0:
        pyrosim.Prepare_To_Simulate(body)
        assert len(pyrosim.jointNamesToIndices)==len(links)-1
    assert p.getNumJoints(body,physicsClientId=client)==len(links)-1
    for i,row in enumerate(links):
        actual=p.getDynamicsInfo(body,i-1,physicsClientId=client)[0]
        assert math.isclose(actual,float(row[3]),rel_tol=1e-6,abs_tol=1e-10),(row,actual)
    return body


def scenery(name,shapes):
    path=_asset(name,'sdf',shapes)
    if path.is_file():
        return path
    pyrosim.Start_SDF(str(path))
    for i,(kind,xyz,quat,size,role) in enumerate(shapes):
        assert kind=='box'
        pyrosim.Send_Cube(name=f'{role}{i}',pos=xyz,size=size)
    pyrosim.End()
    xml=ET.parse(path)
    for node,(_,xyz,q,ds,_) in zip(xml.findall('world/model'),shapes,strict=True):
        node.find('pose').text=' '.join(map(str,(*xyz,*p.getEulerFromQuaternion(q))))
        ET.SubElement(node,'static').text='1'
        node.find('link/inertial/mass').text='0'
        for key in ('ixx','iyy','izz'):
            node.find('link/inertial/inertia/'+key).text='0'
    ET.indent(xml)
    xml.write(path,encoding='utf-8',xml_declaration=True)
    return path


def world(client,name,shapes):
    ids=p.loadSDF(str(scenery(name,shapes)),physicsClientId=client)
    for uid,(_,xyz,q,_,_) in zip(ids,shapes,strict=True):
        # Restore double-precision initial poses if the SDF reader rounded them.
        p.resetBasePositionAndOrientation(uid,xyz,q,physicsClientId=client)
        p.changeDynamics(uid,-1,mass=0.,physicsClientId=client)
    return list(ids)


def save_assets(path):
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for key,src in sorted(FILES.items()):
            z.write(src,key)

