"""Three rising jumps with a course Pyrosim hopper and platform world.

Pyrosim supplies the loaded URDF, SDF and named actuator map. PyBullet applies
the same guided spring impulse, servo gains and rigid-body contact model.
"""

from math import cos, exp, radians, sin, sqrt
import os

import pybullet as p

from course import assembly, world
import pyrosim.pyrosim as pyrosim
from original_acrobat import COURSES, DURATION, GRIP_FACTORS, MAX_SPRING_WORK, TRAITS, _decode, phenotype


TITLE = "Acrobat"
VIEW = "side"
DIM = 7
FPS = 24
HZ = 192
DT = 1.0 / HZ
GRAVITY = 9.81
PAD_DEPTH = 0.32
PAD_HEIGHT = 0.090
PLATFORM_DEPTH = 1.20
PLATFORM_BOTTOM = -0.95
HEAD_RADIUS = 0.11
HEAD_MASS_FRACTION = 0.115
LOAD_STEPS = round(0.42 * HZ)
HOLD_STEPS = round(0.15 * HZ)
LAND_LIMIT = round(0.80 * HZ)
MAX_STEPS = DURATION * HZ
IDENTITY = (0.0, 0.0, 0.0, 1.0)
_worker = None


def _world():
    """One DIRECT connection per process. Start with a clean contact solver."""
    global _worker
    if _worker is None or _worker[0] != os.getpid() or not p.isConnected(_worker[1]):
        _worker = (os.getpid(), p.connect(p.DIRECT))
    client = _worker[1]
    p.resetSimulation(physicsClientId=client)
    p.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=18,
                                deterministicOverlappingPairs=1, physicsClientId=client)
    p.setGravity(0, 0, -GRAVITY, physicsClientId=client)
    return client


def _build(c, platforms, length, width, mass, grip):
    geometry = []
    for left, right, top in platforms:
        size = (right - left, PLATFORM_DEPTH, top - PLATFORM_BOTTOM)
        xyz = ((left + right) / 2, 0.0, (top + PLATFORM_BOTTOM) / 2)
        geometry.append(("box", xyz, IDENTITY, size, "platform"))
    blocks = world(c, "acrobat_platforms", geometry)
    for block in blocks:
        p.changeDynamics(block, -1, lateralFriction=1.0, restitution=0.0, physicsClientId=c)

    center = sum(platforms[0][:2]) / 2
    links = [
        ("Foot", "box", (width, PAD_DEPTH, PAD_HEIGHT), mass * (1.0 - HEAD_MASS_FRACTION), None, None),
        ("Head", "sphere", (HEAD_RADIUS,), mass * HEAD_MASS_FRACTION, "Foot", (0, 0, 1)),
    ]
    hopper = assembly(c, "acrobat", links, pos=(center, 0, PAD_HEIGHT / 2))
    if c == 0:
        spring = pyrosim.jointNamesToIndices[b"Foot_Head"]
    else:
        # The original course map is tied to Bullet's default connection.
        joint = p.getJointInfo(hopper, 0, physicsClientId=c)
        if joint[1] != b"Foot_Head" or joint[2] != p.JOINT_PRISMATIC:
            raise ValueError("Expected the Foot_Head prismatic joint")
        spring = joint[0]
    p.resetJointState(hopper, spring, targetValue=0.84 * length, physicsClientId=c)
    for link in (-1, spring):
        p.changeDynamics(hopper, link, lateralFriction=grip, restitution=0.0, linearDamping=0.0,
                         angularDamping=0.05, physicsClientId=c)
    return geometry, blocks, hopper, spring


class _Movie:
    """Render collision solids and expose the prismatic coordinate as a sliding strut."""

    def __init__(self, geometry, width):
        self.geometry = geometry
        self.width = width
        self.frames = []
        self.events = []
        self.focus = []
        self.step = -1

    def event(self, step, event, gap):
        self.events.append({"time_s": step / HZ, "event": event, "gap": gap})

    def sample(self, step, c, robot):
        if self.step == step:
            return
        self.step = step
        foot, rot = p.getBasePositionAndOrientation(robot, physicsClientId=c)
        head, head_rot = p.getLinkState(robot, 0, computeForwardKinematics=1, physicsClientId=c)[:2]
        shaft = p.getJointState(robot, 0, physicsClientId=c)[0]
        center = tuple((a + b) / 2 for a, b in zip(foot, head))
        frame = self.geometry + [
            ("box", foot, rot, (self.width, PAD_DEPTH, PAD_HEIGHT), "dark"),
            ("cylinder", center, rot, (0.036, shaft), "metal"),
            ("sphere", head, head_rot, (HEAD_RADIUS,), "body"),
        ]
        # The two end collars mark the mounting points of the internal piston.
        for ratio, role in ((0.16, "accent"), (0.71, "joint")):
            collar = tuple(a + ratio * (b - a) for a, b in zip(foot, head))
            frame.append(("cylinder", collar, rot, (0.059, 0.067), role))
        self.focus.append(center)
        self.frames.append(frame)

    def scene(self):
        return {"frames": self.frames, "events": self.events, "focus": self.focus, "duration": self.step / HZ}


def _servo(c, robot, spring, height):
    p.setJointMotorControl2(robot, spring, p.POSITION_CONTROL, targetPosition=height, force=85,
                            positionGain=0.12, velocityGain=1.0, maxVelocity=2.5, physicsClientId=c)


def _supported(position, rotation, width, left, right):
    """Test the entire projected pad against both dimensions of the landing."""
    matrix = p.getMatrixFromQuaternion(rotation)
    sizes = width, PAD_DEPTH, PAD_HEIGHT
    extent_x = sum(abs(matrix[i]) * sizes[i] for i in range(3)) / 2.0
    extent_y = sum(abs(matrix[3+i]) * sizes[i] for i in range(3)) / 2.0
    return (left + extent_x <= position[0] <= right - extent_x
            and abs(position[1]) + extent_y <= PLATFORM_DEPTH / 2.0)


def _impulse(c, robot, mass, launch_speed, angle):
    # A one-tick spring impulse, distributed by mass to avoid introducing torque.
    direction = (sin(angle), 0.0, cos(angle))
    foot = p.getBasePositionAndOrientation(robot, physicsClientId=c)[0]
    head = p.getLinkState(robot, 0, computeForwardKinematics=1, physicsClientId=c)[0]
    for link, center, fraction in ((-1, foot, 1.0 - HEAD_MASS_FRACTION), (0, head, HEAD_MASS_FRACTION)):
        force = tuple(mass * fraction * launch_speed * d / DT for d in direction)
        p.applyExternalForce(robot, link, force, center, p.WORLD_FRAME, physicsClientId=c)


def simulate(genes, case=0, record=False):
    """Evaluate seven normalized morphology and control genes in a new Bullet world."""
    platforms = COURSES[case]
    length, width, k, charge, gain, tilt, steering = _decode(genes)
    mass = 0.42 + 0.43 * length + 0.51 * width
    grip = GRIP_FACTORS[case] * (0.64 + 1.75 * width)
    c = _world()
    geometry, blocks, robot, spring = _build(c, platforms, length, width, mass, grip)
    movie = _Movie(geometry, width) if record else None
    step = completed = 0
    accuracy = spring_work = partial = 0.0
    errors = []
    if movie:
        movie.sample(0, c, robot)

    def advance():
        nonlocal step
        p.stepSimulation(physicsClientId=c)
        step += 1
        if movie and step % (HZ // FPS) == 0:
            movie.sample(step, c, robot)

    for gap, (left, right, height) in enumerate(platforms[1:], 1):
        target = (left + right) / 2.0
        start = p.getBasePositionAndOrientation(robot, physicsClientId=c)[0]
        delta = target - start[0] - 2.35
        ratio = max(0.13, min(0.56, charge + gain * delta))
        compression = min(length * ratio, sqrt(2.0 * MAX_SPRING_WORK / k))
        angle = radians(max(18.0, min(58.0, tilt + steering * delta)))
        spring_work += 0.5 * k * compression ** 2
        if movie:
            movie.event(step, "load", gap)
        _servo(c, robot, spring, length - compression)
        for _ in range(min(LOAD_STEPS, MAX_STEPS - step)):
            advance()
        position, rotation = p.getBasePositionAndOrientation(robot, physicsClientId=c)
        prior = platforms[gap - 1]
        grounded = p.getContactPoints(robot, blocks[gap - 1], linkIndexA=-1, physicsClientId=c)
        available = k * compression ** 2 / mass - 2.0 * GRAVITY * compression * cos(angle)
        if (step >= MAX_STEPS or available <= 0.0 or not grounded
                or not _supported(position, rotation, width, prior[0], prior[1])):
            if movie:
                movie.event(step, "stall", gap)
            errors.append(abs(position[0] - target))
            break

        if movie:
            movie.event(step, "launch", gap)
        _impulse(c, robot, mass, sqrt(available), angle)
        advance()
        _servo(c, robot, spring, length * 0.84)
        impact = None
        status = "timeout"
        while step < MAX_STEPS:
            advance()
            position, rotation = p.getBasePositionAndOrientation(robot, physicsClientId=c)
            if position[2] < -0.75:
                status = "fall"
                break
            contacts = p.getContactPoints(robot, physicsClientId=c)
            if not contacts:
                continue
            impact = step
            if any(cp[7][2] < 0.70 for cp in contacts):
                status = "wall"
            elif any(cp[2] != blocks[gap] or cp[3] != -1 for cp in contacts):
                status = "miss"
            elif not _supported(position, rotation, width, left, right):
                status = "edge"
            else:
                status = "touchdown"
            break

        if movie:
            movie.event(step, status, gap)
        error = abs(position[0] - target)
        partial = 0.60 * exp(-error / 0.75)
        if status != "touchdown":
            errors.append(error)
            break

        # A stable landing needs 0.15 seconds of uninterrupted, nearly static support.
        stable = 0
        status = "unstable"
        while step < min(MAX_STEPS, impact + LAND_LIMIT):
            advance()
            position, rotation = p.getBasePositionAndOrientation(robot, physicsClientId=c)
            if not _supported(position, rotation, width, left, right):
                status = "skid"
                break
            up = p.getMatrixFromQuaternion(rotation)[8]
            if up < 0.80:
                status = "tipped"
                break
            contacts = p.getContactPoints(robot, blocks[gap], linkIndexA=-1, physicsClientId=c)
            velocity, angular = p.getBaseVelocity(robot, physicsClientId=c)
            quiet = max(map(abs, velocity)) < 0.10 and max(map(abs, angular)) < 0.35
            stable = stable + 1 if contacts and quiet and up > 0.995 else 0
            if stable >= HOLD_STEPS:
                status = "landed"
                break
        if movie:
            movie.event(step, status, gap)
        error = abs(position[0] - target)
        errors.append(error)
        if status != "landed":
            partial = 0.62 + 0.15 * exp(-error)
            break
        completed += 1
        partial = 0.0
        accuracy += 1.0 - error / ((right - left - width) / 2.0)

    success = completed == len(platforms) - 1
    if movie:
        if success:
            movie.event(step, "finish", completed)
        movie.sample(step, c, robot)
    score = 1.25 * completed + partial + 0.13 * accuracy - 0.001 * spring_work
    metrics = {"success": success, "gaps_cleared": completed, "rise_m": platforms[completed][2],
               "spring_work_j": spring_work, "mean_error_m": sum(errors) / len(errors)}
    return score, metrics, movie.scene() if movie else None
