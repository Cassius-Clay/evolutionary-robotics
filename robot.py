import pybullet as p

from generate import body_path
from motors import JOINT_NAMES, JointMotor, command_motors
from pyrosim.neuralNetwork import NEURAL_NETWORK
from sensors import TouchSensor


class Robot:
    def __init__(self, client, body, brain_file=None, filename=None):
        self.client = client
        model = body_path(body) if filename is None else filename
        self.body_id = p.loadURDF(str(model), physicsClientId=client)
        count = p.getNumJoints(self.body_id, physicsClientId=client)
        p.setJointMotorControlArray(
            self.body_id, list(range(count)), p.VELOCITY_CONTROL,
            forces=[0.0] * count, physicsClientId=client,
        )

        root = p.getBodyInfo(self.body_id, physicsClientId=client)[0].decode()
        self.sensors = {root: TouchSensor(client, self.body_id, -1)}
        self.motors = {}
        for index in range(count):
            joint = p.getJointInfo(self.body_id, index, physicsClientId=client)
            self.sensors[joint[12].decode()] = TouchSensor(client, self.body_id, index)
            self.motors[joint[1].decode()] = JointMotor(client, self.body_id, index)
        self.brain = NEURAL_NETWORK(brain_file) if brain_file is not None else None

    def sense(self):
        return {name: sensor.read() for name, sensor in self.sensors.items()}

    def think(self, contacts, probe_angle):
        self.brain.Update(contacts, probe_angle)
        targets = self.brain.Motor_Targets()
        return tuple(targets[name] for name in JOINT_NAMES)

    def act(self, targets, forces):
        joints = tuple(self.motors[name].index for name in JOINT_NAMES)
        command_motors(self.client, self.body_id, joints, targets, forces)

    def angles(self):
        return tuple(self.motors[name].angle() for name in JOINT_NAMES)

    def position(self):
        return p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client)[0]
