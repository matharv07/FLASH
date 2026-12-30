"""Sideways sliding ballast: one passive lateral joint with physical end stops."""
import hashlib
import math
import sys
import numpy as np
from .heavy_payload import PayloadTrial
from .horizontal_pushes import ensure_scene as flat_scene
from .steep_ramps import ROOT,XMLS

SLIDE_JOINT='eval_payload_slide_y'
DAMPING_NS_M=5.
LIMIT_SOLREF=(.002,1.)
LIMIT_SOLIMP=(.99,.999,.001)

def ensure_scene(spec,travel_m):
    import xml.etree.ElementTree as ET
    import re
    if not math.isfinite(travel_m) or travel_m<=0:raise ValueError('Travel must be finite and positive')
    # Edit original MJCF text structurally; avoid round-tripping compiled robot
    # parameters through MuJoCo's lower-precision XML serializer.
    robot=ET.fromstring(re.sub(r'<!--.*?-->','',(XMLS/'dhav1w.xml').read_text(),flags=re.S))
    base=robot.find("./worldbody/body[@name='base']")
    if base is None:raise RuntimeError('Robot base not found')
    body=ET.SubElement(base,'body',name='eval_payload',pos='0 0 .20')
    ET.SubElement(body,'joint',name=SLIDE_JOINT,type='slide',axis='0 1 0',
        range=f'{-travel_m:.17g} {travel_m:.17g}',limited='true',stiffness='0',damping=str(DAMPING_NS_M),frictionloss='0',
        solreflimit=' '.join(map(str,LIMIT_SOLREF)),solimplimit=' '.join(map(str,LIMIT_SOLIMP)))
    ET.SubElement(body,'geom',name='eval_payload_geom',type='box',size='.20 .15 .10',
        mass=str(spec.payload_kg),contype='0',conaffinity='0',rgba='.9 .4 .1 1')
    for x,name in ((-.23,'rear'),(.23,'front')):
        ET.SubElement(base,'geom',name=f'payload_rail_{name}',type='box',pos=f'{x} 0 .09',
            size=f'.015 {travel_m+.17:.17g} .012',mass='0',contype='0',conaffinity='0',rgba='.3 .7 .9 1')
    for key in robot.findall('./keyframe/key'):
        for field in ('qpos','qvel'):
            if key.get(field):key.set(field,key.get(field)+' 0')
    robot_xml=ET.tostring(robot,encoding='unicode')
    robot_path=XMLS/f'scene_regrous_payload_robot_{hashlib.sha256(robot_xml.encode()).hexdigest()[:12]}.xml'
    if not robot_path.exists():robot_path.write_text(robot_xml,encoding='utf-8')
    scene=ET.fromstring(flat_scene(spec).read_text())
    scene.find('include').set('file',robot_path.name)
    scene.set('model',f'regrous_sliding_{spec.payload_kg:g}kg_{travel_m*100:g}cm')
    xml=ET.tostring(scene,encoding='unicode')
    path=XMLS/f'scene_regrous_sliding_{spec.payload_kg:g}kg_{travel_m*100:g}cm_{hashlib.sha256(xml.encode()).hexdigest()[:12]}.xml'
    if not path.exists():path.write_text(xml,encoding='utf-8')
    return path

class SlidingPayloadTrial(PayloadTrial):
    def __init__(self,context,spec,out,travel_m):
        super().__init__(context,spec,out)
        joint=context.model.joint(SLIDE_JOINT)
        self.slide_qpos=int(joint.qposadr[0]);self.slide_dof=int(joint.dofadr[0]);self.travel_m=travel_m
        self.min_slide=self.max_slide=0.;self.max_slide_speed=0.;self.endstop_steps=0;self.max_limit_overshoot=0.
        self.max_actuator_force_on_slide=0.
    def sample(self):
        old=len(self.rows);stop=super().sample();d=self.ctx.data
        q=float(d.qpos[self.slide_qpos]);v=float(d.qvel[self.slide_dof])
        self.min_slide=min(self.min_slide,q);self.max_slide=max(self.max_slide,q)
        self.max_slide_speed=max(self.max_slide_speed,abs(v))
        endstop=abs(q)>=self.travel_m-.001
        self.endstop_steps+=int(endstop)
        self.max_limit_overshoot=max(self.max_limit_overshoot,abs(q)-self.travel_m)
        self.max_actuator_force_on_slide=max(self.max_actuator_force_on_slide,abs(float(d.qfrc_actuator[self.slide_dof])))
        if len(self.rows)>old:self.rows[-1].update(payload_y_m=q,payload_vy_mps=v,payload_at_endstop=int(endstop))
        return stop
    def result(self):
        result=super().result()
        result.update(travel_limit_m=self.travel_m,min_payload_y_m=self.min_slide,max_payload_y_m=self.max_slide,
            max_payload_slide_speed_mps=self.max_slide_speed,endstop_duration_s=self.endstop_steps*self.spec.sim_dt,
            max_joint_limit_overshoot_m=self.max_limit_overshoot,max_actuator_force_on_slide_n=self.max_actuator_force_on_slide,
            payload_damping_ns_m=DAMPING_NS_M,payload_spring_stiffness_n_m=0.,
            endstop_solref=list(LIMIT_SOLREF),endstop_solimp=list(LIMIT_SOLIMP),
            note='One passive lateral slide; forward/vertical motion and payload rotation constrained. Soft joint limits may overshoot; overshoot is reported.')
        if self.max_actuator_force_on_slide>1e-9:result.update(valid=False,status='INVALID_POWERED_PAYLOAD')
        return result
