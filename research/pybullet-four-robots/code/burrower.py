"""PyBullet dynamics for a guided crawler with pneumatic sleeves.

Each mechanical module is an independent prismatic link on a fixed horizontal
rail. The sleeves use a compliant contact law because they inflate and deflate.
PyBullet integrates the body, including actuator loads and friction constraints.
"""

from functools import lru_cache
from math import atan2, cos, hypot, pi, sin, sqrt
import os

import numpy as np
from numba import njit
import pybullet as p

from original_burrower import (
    COURSES, DIM, DURATION, FINISH, FPS, TITLE, TRAITS, VIEW, _decode, _wall, phenotype,
)


TICKS = 240
STEPS = TICKS * DURATION
MASS = .16
HUB_RADIUS = .048
IDENTITY = (0., 0., 0., 1.)
Z_TO_X = (0., sqrt(.5), 0., sqrt(.5))
Z_TO_Y = (-sqrt(.5), 0., 0., sqrt(.5))


class Guide:
    """World with no rigid impacts. The sleeves handle all external contacts."""

    def __init__(self):
        self.client = p.connect(p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Unable to connect to PyBullet DIRECT")
        p.setGravity(0., 0., -9.81, physicsClientId=self.client)
        p.setPhysicsEngineParameter(
            fixedTimeStep=1. / TICKS, numSolverIterations=6, warmStartingFactor=0.,
            deterministicOverlappingPairs=1, physicsClientId=self.client,
        )
        self.hub = p.createCollisionShape(p.GEOM_SPHERE, radius=HUB_RADIUS,
                                          physicsClientId=self.client)
        self.body = None
        self.axes = ()

    def reset(self, initial_positions):
        n = len(initial_positions)
        if n != len(self.axes):
            if self.body is not None:
                p.removeBody(self.body, physicsClientId=self.client)
            self.axes = tuple(range(n))
            self.body = p.createMultiBody(
                baseMass=0., linkMasses=[MASS] * n, linkCollisionShapeIndices=[self.hub] * n,
                linkVisualShapeIndices=[-1] * n, linkPositions=[(0., 0., 0.)] * n,
                linkOrientations=[IDENTITY] * n, linkInertialFramePositions=[(0., 0., 0.)] * n,
                linkInertialFrameOrientations=[IDENTITY] * n, linkParentIndices=[0] * n,
                linkJointTypes=[p.JOINT_PRISMATIC] * n, linkJointAxis=[(1., 0., 0.)] * n,
                physicsClientId=self.client,
            )
            for link in range(-1, n):
                p.changeDynamics(self.body, link, linearDamping=0., angularDamping=0.,
                                 jointDamping=0., physicsClientId=self.client)
        # Each DOF starts at rest. Both applied force and the zero-speed motor
        # cap are set on every step. There are no rigid contact manifolds.
        for i in self.axes:
            p.resetJointState(self.body, i, float(initial_positions[i]), 0.,
                              physicsClientId=self.client)


@lru_cache(maxsize=1)
def _worker_guide(pid):
    return Guide()


@njit(cache=True)
def _loads(tick, params, profile, x, velocity, radii, loads, caps, pressures):
    """Return pad overlap while filling joint loads and friction force caps."""
    n, pitch, base_r, expansion, amplitude, hz, lag, offset, phase0 = params
    time_s = tick / TICKS
    phase = 2. * pi * hz * time_s + phase0
    ramp = min(1., time_s / .32)
    for i in range(n):
        clearance, nx = _wall(x[i], profile)
        uncompressed = base_r + .5 * expansion * ramp * (1. + cos(phase - lag * i))
        radii[i] = min(uncompressed, clearance)
        normal = min(13., max(0., 270. * (uncompressed - clearance)))
        pressures[i] = normal
        loads[i] = 2. * nx * normal - 1.7 * velocity[i]
        caps[i] = .22 + .80 * 2. * normal * sqrt(max(0., 1. - nx * nx))

    biggest_overlap = 0.
    for i in range(n - 1):
        rest_length = pitch + amplitude * ramp * cos(phase - lag * (i + .5) + offset)
        length = x[i + 1] - x[i]
        speed = velocity[i + 1] - velocity[i]
        pull = min(14., max(-14., 165. * (length - rest_length) + 4. * speed))
        compression = radii[i] + radii[i + 1] - length
        if compression > 0.:
            biggest_overlap = max(biggest_overlap, compression)
            pull -= max(0., 1800. * compression - 9. * speed)
        loads[i] += pull
        loads[i + 1] -= pull
    return biggest_overlap


def _course_shapes(profile):
    boxes = []
    for sign in (-1., 1.):
        thickness = .082
        width = .50 if sign < 0 else .23
        center_y = 0. if sign < 0 else .075
        for (x0, h0), (x1, h1) in zip(profile, profile[1:]):
            x0 = max(x0, -9.)
            x1 = min(x1, 7.5)
            incline = atan2(sign * (h1 - h0), x1 - x0)
            center = ((x0 + x1) * .5 - sign * thickness * .5 * sin(incline),
                      center_y, sign * ((h0 + h1) * .5 + thickness * .5 * cos(incline)))
            q = (0., -sin(incline / 2), 0., cos(incline / 2))
            boxes.append(("box", center, q, (hypot(x1 - x0, h1 - h0), width, thickness), "wall"))
            if x0 <= FINISH < x1:
                height = h0 + (FINISH - x0) * (h1 - h0) / (x1 - x0)
                boxes.append(("box", (FINISH, center_y, sign * (height + thickness * .5)),
                              q, (.045, width + .015, thickness + .005), "goal"))
    return boxes


def _record_pose(scene, static_shapes, x, radii, pressures):
    frame = list(static_shapes)
    for i in range(len(x) - 1):
        distance = float(x[i + 1] - x[i])
        midpoint = float(x[i] + .5 * distance)
        frame.append(("cylinder", (midpoint, 0., 0.), Z_TO_X, (.034, distance), "metal"))
        frame.append(("cylinder", (float(x[i]) + .27 * distance, 0., 0.), Z_TO_X,
                      (.047, .50 * distance), "dark"))
    for i, position in enumerate(x):
        center = (float(position), 0., 0.)
        role = "accent" if pressures[i] > 0. else "body"
        frame.append(("cylinder", center, Z_TO_Y, (float(radii[i]), .158), role))
        frame.append(("cylinder", center, Z_TO_Y, (HUB_RADIUS, .179), "metal"))
        frame.append(("cylinder", center, Z_TO_Y, (.028, .19), "gold" if i == len(x) - 1 else "dark"))
    scene["frames"].append(frame)
    scene["focus"].append((float(np.mean(x)), 0., 0.))


def simulate(genes, case=0, record=False):
    genome = np.asarray(genes, dtype=np.float64)
    if genome.shape != (DIM,) or not np.all((genome >= 0.) & (genome <= 1.)):
        raise ValueError("Expected nine normalized crawler genes")
    if case not in (0, 1, 2):
        raise ValueError("Unknown tunnel")
    profile = np.asarray(COURSES[case], dtype=np.float64)
    params = _decode(genome)
    n, pitch = params[:2]
    guide = _worker_guide(os.getpid())
    initial = np.arange(1 - n, 1, dtype=np.float64) * pitch
    guide.reset(initial)
    body, axes, cid = guide.body, guide.axes, guide.client
    velocities = np.zeros(n)
    positions = initial.copy()
    zero_speeds = [0.] * n
    loads, caps, radii, pressures = np.empty((4, n))
    max_overlap = 0.
    scene = None
    if record:
        scene = {"frames": [], "focus": [], "events": []}
        static_shapes = _course_shapes(COURSES[case])

    for tick in range(STEPS + 1):
        if tick > 0:
            states = p.getJointStates(body, axes, physicsClientId=cid)
            for i, state in enumerate(states):
                positions[i] = state[0]
                velocities[i] = state[1]
        overlap = _loads(tick, params, profile, positions, velocities, radii, loads, caps, pressures)
        max_overlap = max(max_overlap, overlap)
        crossed = positions[0] >= FINISH
        terminal = crossed or tick == STEPS
        if record and (tick % (TICKS // FPS) == 0 or terminal):
            _record_pose(scene, static_shapes, positions, radii, pressures)
        if terminal:
            break

        # Zero-speed motors supply static or sliding friction. External normal
        # loads, viscous drag and equal/opposite pulls enter as generalized forces.
        p.setJointMotorControlArray(body, axes, p.VELOCITY_CONTROL, targetVelocities=zero_speeds,
                                    forces=caps.tolist(), physicsClientId=cid)
        p.setJointMotorControlArray(body, axes, p.TORQUE_CONTROL,
                                    forces=loads.tolist(), physicsClientId=cid)
        p.stepSimulation(physicsClientId=cid)

    elapsed = tick / TICKS
    score = min(float(positions[0]), FINISH) + (DURATION - elapsed) * .55
    metrics = {"success": bool(crossed), "tail_x_m": float(positions[0]),
               "travel_m": float(np.mean(positions - initial)), "elapsed_s": elapsed,
               "pad_compression_m": max_overlap}
    if record:
        scene["duration"] = elapsed
        if crossed:
            scene["events"].append({"time": elapsed, "label": "Tail cleared the second throat"})
    return score, metrics, scene
