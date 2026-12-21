"""Paddle walker. Bullet integrates the free hull under compliant leg and water forces."""
import atexit
from math import asin, atan2, cos, pi, sin, sqrt, tanh

import numpy as np
import pybullet as p
from numba import njit

from original_amphibian import (
    TITLE, VIEW, DURATION, DIM, TRAITS, FPS, BANK, FINISH, DEPTH, RAMP, ANKLE_R,
    PADDLE_R, CONDITIONS, _decode, phenotype,
)

SUBSTEPS = 5
DT = 1. / (FPS * SUBSTEPS)
GRAVITY = 9.81
HULL_H = .14
HULL_W = .18
ATTACH = -.032
N_CELLS = 6
ZERO = (0., 0., 0., 1.)
CLIENT = None
HULL_SHAPES = {}


def _rotation(angle):
    return 0., sin(angle * .5), 0., cos(angle * .5)


def _course():
    slope = atan2(DEPTH, RAMP)
    thickness = .12
    width = 1.35
    # Top surfaces meet at the toe and crown of the slope.
    return [
        ("box", ((BANK - 4.) / 2., 0., -.5 * thickness), ZERO,
         (BANK + 4., width, thickness), "ground"),
        ("box", (BANK + .5 * RAMP - .5 * thickness * sin(slope), 0.,
                 -.5 * DEPTH - .5 * thickness * cos(slope)),
         _rotation(slope), (sqrt(RAMP * RAMP + DEPTH * DEPTH), width, thickness), "ground"),
        ("box", ((BANK + RAMP + 7.) / 2., 0., -DEPTH - .5 * thickness), ZERO,
         (7. - BANK - RAMP, width, thickness), "ground"),
        ("box", ((BANK + 7.) / 2., 0., -.008), ZERO, (7. - BANK, width, .016), "water"),
        ("box", (FINISH, 0., .005), ZERO, (.037, width, .012), "goal"),
    ]


COURSE = _course()


def _shutdown():
    global CLIENT
    if CLIENT is not None and p.isConnected(CLIENT):
        p.disconnect(CLIENT)
    CLIENT = None
    HULL_SHAPES.clear()


atexit.register(_shutdown)


def _hull_length(count):
    return .29 * (count - 1) + .23


def _world():
    global CLIENT
    if CLIENT is None or not p.isConnected(CLIENT):
        CLIENT = p.connect(p.DIRECT)
        if CLIENT < 0:
            raise RuntimeError("PyBullet DIRECT connection failed")
        p.setTimeStep(DT, physicsClientId=CLIENT)
        p.setGravity(0., 0., -GRAVITY, physicsClientId=CLIENT)
        p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, numSolverIterations=25,
                                    warmStartingFactor=0., physicsClientId=CLIENT)
        for _, pos, quat, size, role in COURSE:
            if role == "ground":
                box = p.createCollisionShape(p.GEOM_BOX, halfExtents=[v * .5 for v in size],
                                             physicsClientId=CLIENT)
                p.createMultiBody(baseMass=0., baseCollisionShapeIndex=box, basePosition=pos,
                                  baseOrientation=quat, physicsClientId=CLIENT)
        for count in (2, 3, 4):
            HULL_SHAPES[count] = p.createCollisionShape(
                p.GEOM_BOX, halfExtents=(_hull_length(count) * .5, .5 * HULL_W, .5 * HULL_H),
                physicsClientId=CLIENT)
    return CLIENT


@njit(cache=True)
def _clip(x):
    return min(1., max(0., x))


@njit(cache=True)
def _bed(x):
    return -DEPTH * _clip((x - BANK) / RAMP)


@njit(cache=True)
def _loads(design, conditions, mass, x, z, c, s, speed, heave, pitch_rate, phase, lag, lag_shift,
           points, record):
    count, length, blade, swing, land_hz, swim_hz, land_lag, _, offset, fan, lift = design
    traction, current, hull_drag = conditions
    span = .29 * (count - 1)
    hull_length = span + .23
    # Six buoyancy cells model an open frame with 22% sealed volume.
    buoyancy = 1000. * GRAVITY * hull_length * HULL_W * HULL_H * .22 / N_CELLS
    support = 0.
    vertical = 0.
    torque = 0.
    for k in range(N_CELLS):
        along = hull_length * ((k + .5) / N_CELLS - .5)
        arm = along * c
        if x + arm <= BANK:
            continue
        fraction = _clip(.5 - (z - along * s) / HULL_H)
        cell_vz = heave - pitch_rate * arm
        damping = min(1., 5. * fraction) * 30. / N_CELLS
        up = buoyancy * fraction - damping * cell_vz
        vertical += up
        torque -= arm * up
        support += buoyancy * fraction
    wet = _clip(support / (mass * GRAVITY))
    water_speed = speed - current
    forward = -wet * hull_drag * water_speed * abs(water_speed)
    forward -= (1. - wet) * (.023 * mass * GRAVITY * tanh(speed / .04) + .4 * speed * abs(speed))
    torque -= (.04 + .20 * wet) * pitch_rate

    hz = land_hz + wet * (swim_hz - land_hz)
    omega = 2. * pi * hz
    lag_limit = .65 * omega / (count - 1)
    lag_rate = max(-lag_limit, min(lag_limit, 6. * (land_lag + wet * lag_shift - lag)))
    force_limit = 1.20 * (1. - hz / 3.65) / (length + .6 * blade)
    power = 0.
    for i in range(count):
        angle = phase + lag * i
        rate = omega + lag_rate * i
        shoulder = -.5 * span + .29 * i
        local_x = shoulder + length * swing * sin(angle)
        local_z = ATTACH - length * (.77 - lift * cos(angle))
        rx = local_x * c + local_z * s
        rz = local_z * c - local_x * s
        ankle_x = x + rx
        floor = _bed(ankle_x)
        ankle_z = max(z + rz, floor + ANKLE_R)
        compression = ankle_z - (z + rz)
        dx = rate * length * swing * cos(angle)
        dz = -rate * length * lift * sin(angle)
        foot_vx = dx * c + dz * s
        foot_vz = dz * c - dx * s
        vx = speed + pitch_rate * rz + foot_vx
        vz = heave - pitch_rate * rx + foot_vz
        if compression > 0.:
            slope = -DEPTH / RAMP if BANK < ankle_x < BANK + RAMP else 0.
            tangent = 1. / sqrt(1. + slope * slope)
            normal_speed = (vz - slope * vx) * tangent
            load = max(0., min(1.45 * mass * GRAVITY, 860. * compression * tangent - 21. * normal_speed))
            slip = (vx + slope * vz) * tangent
            thrust = -min(force_limit, traction * load) * tanh(slip / .115)
            fx = (thrust - slope * load) * tangent
            fz = (load + slope * thrust) * tangent
            forward += fx
            vertical += fz
            torque += (ankle_z - z) * fx - rx * fz
            power += abs(fx * foot_vx + fz * foot_vz)

        # A gravity-referenced hinge folds the blade flat against the land.
        clearance = _clip((ankle_z - PADDLE_R - _bed(ankle_x - blade)) / blade)
        beta = wet * fan * .5 * (1. - cos(angle + offset))
        beta_dot = wet * fan * .5 * rate * sin(angle + offset)
        if sin(beta) > clearance:
            beta = asin(clearance)
            beta_dot = 0.
        sine, cosine = sin(beta), cos(beta)
        blade_rx = rx - .5 * blade * cosine
        blade_rz = ankle_z - z - .5 * blade * sine
        if x + blade_rx > BANK:
            immersion = _clip((-(z + blade_rz) + PADDLE_R) / (2. * PADDLE_R))
            normal_v = (vx - current) * sine - vz * cosine + .5 * blade * beta_dot
            water = -.5 * 1000. * 1.24 * .075 * blade * immersion * abs(normal_v) * normal_v
            water = min(force_limit, max(-force_limit, water))
            fx = water * sine
            fz = -water * cosine
            forward += fx
            vertical += fz
            torque += blade_rz * fx - blade_rx * fz
            power += abs(water * (foot_vx * sine - foot_vz * cosine + .5 * blade * beta_dot))
        power += .11 * (length / .30) ** 2 * (blade / .12) * hz ** 2
        if record:
            points[i, 0] = x + shoulder * c + ATTACH * s
            points[i, 1] = z + ATTACH * c - shoulder * s
            points[i, 2] = ankle_x
            points[i, 3] = ankle_z
            points[i, 4] = ankle_x - blade * cosine
            points[i, 5] = ankle_z - blade * sine
    return forward, vertical, torque, power, omega, lag_rate, wet


def _segment(a, b, radius, role, paddle=False):
    dx = b[0] - a[0]
    dz = b[2] - a[2]
    distance = sqrt(dx * dx + dz * dz)
    quat = _rotation(atan2(dx, dz))
    center = tuple(.5 * (v + w) for v, w in zip(a, b))
    if paddle:
        return "box", center, quat, (2. * radius, .075, distance), role
    return "cylinder", center, quat, (radius, distance), role


def _frame(design, pos, quat, points):
    n, leg = design[:2]
    frame = list(COURSE)
    frame.append(("box", pos, quat, (_hull_length(n), HULL_W, HULL_H), "body"))
    nose, _ = p.multiplyTransforms(pos, quat, (_hull_length(n) * .5, 0., .03), ZERO)
    frame.append(("sphere", nose, ZERO, (.055,), "gold"))
    for sx, sz, ax, az, tx, tz in points:
        dx, dz = ax - sx, az - sz
        reach_sq = dx * dx + dz * dz
        bow = .5 * sqrt(max(0., leg * leg / max(reach_sq, 1.e-8) - 1.))
        shoulder = sx, pos[1], sz
        knee = sx + .5 * dx - bow * dz, pos[1], sz + .5 * dz + bow * dx
        ankle = ax, pos[1], az
        tip = tx, pos[1], tz
        frame.extend([_segment(shoulder, knee, .026, "accent"),
                      ("sphere", knee, ZERO, (.034,), "joint"),
                      _segment(knee, ankle, .019, "metal"),
                      ("sphere", ankle, ZERO, (ANKLE_R,), "joint"),
                      _segment(ankle, tip, PADDLE_R, "gold", paddle=True)])
    return frame


def simulate(genes, case=0, record=False):
    if case not in (0, 1, 2):
        raise ValueError("Unknown course")
    design = _decode(genes)
    count, length, blade = design[:3]
    mass = .96 + count * (.075 + .34 * length + .48 * blade)
    client = _world()
    # A new rigid body per trial discards contact manifolds and cached velocities.
    body = p.createMultiBody(baseMass=mass, baseCollisionShapeIndex=HULL_SHAPES[count],
                             basePosition=(0., 0., .82 * length + ANKLE_R - ATTACH),
                             physicsClientId=client)
    p.changeDynamics(body, -1, linearDamping=0., angularDamping=0.,
                     lateralFriction=CONDITIONS[case][0], physicsClientId=client)
    phase, work = 0., 0.
    lag = design[6]
    lag_shift = (design[7] - lag + pi) % (2. * pi) - pi
    crossing, finish = -1., -1.
    steps = DURATION * FPS * SUBSTEPS
    points = np.empty((count, 6))
    frames, focus, events = [], [], []
    try:
        for step in range(steps + 1):
            pos, quat = p.getBasePositionAndOrientation(body, physicsClientId=client)
            vel, rate = p.getBaseVelocity(body, physicsClientId=client)
            x, _, z = pos
            c = 1. - 2. * (quat[1] ** 2 + quat[0] ** 2)
            s = 2. * (quat[0] * quat[2] + quat[3] * quat[1])
            elapsed = step * DT
            if x >= BANK and crossing < 0.:
                crossing = elapsed
                events.append({"time": elapsed, "label": "Shoreline"})
            # Loads are sagittal. Stop if a hull strike takes the robot out
            # of this plane, or if the vessel overturns or submerges.
            unstable = c < .4 or z < -.38 or quat[0] ** 2 + quat[2] ** 2 > .0001
            if x >= FINISH and not unstable:
                finish = elapsed
                events.append({"time": elapsed, "label": "Finish"})
            stop = step == steps or finish >= 0. or unstable
            sample = record and (step % SUBSTEPS == 0 or stop)
            fx, fz, torque, power, omega, lag_rate, _ = _loads(
                design, CONDITIONS[case], mass, x, z, c, s, vel[0], vel[2], rate[1],
                phase, lag, lag_shift, points, sample)
            if sample:
                frames.append(_frame(design, pos, quat, points))
                focus.append(pos)
            if stop:
                if finish < 0. and step < steps:
                    events.append({"time": elapsed, "label": "Lost stability"})
                break
            p.applyExternalForce(body, -1, (fx, 0., fz), pos, p.WORLD_FRAME, physicsClientId=client)
            p.applyExternalTorque(body, -1, (0., torque, 0.), p.WORLD_FRAME, physicsClientId=client)
            p.stepSimulation(physicsClientId=client)
            phase += omega * DT
            lag += lag_rate * DT
            work += power * DT
    finally:
        p.removeBody(body, physicsClientId=client)
    success = finish >= 0.
    score = min(x, FINISH) + (.40 * (DURATION - finish) if success else 0.) - .002 * work
    metrics = {"success": success, "distance_m": min(x, FINISH), "bank_s": crossing,
               "finish_s": finish, "work_J": work}
    scene = {"frames": frames, "focus": focus, "events": events, "duration": elapsed} if record else None
    return score, metrics, scene
