import pybullet as p

from generate import body_path
from motors import JOINT_NAMES, JointMotor, command_motors
from sensors import TouchSensor


class Robot:
    def __init__(self, client, body):
        self.client = client
        self.body_id = p.loadURDF(str(body_path(body)), physicsClientId=client)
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

    def sense(self):
        return {name: sensor.read() for name, sensor in self.sensors.items()}

    def act(self, targets, forces):
        joints = tuple(self.motors[name].index for name in JOINT_NAMES)
        command_motors(self.client, self.body_id, joints, targets, forces)

    def angles(self):
        return tuple(self.motors[name].angle() for name in JOINT_NAMES)

    def position(self):
        return p.getBasePositionAndOrientation(self.body_id, physicsClientId=self.client)[0]
