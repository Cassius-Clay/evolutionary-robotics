"""Pyrosim-built collector with planar PyBullet drive and constrained cargo dynamics."""

import atexit
from math import atan2, cos, hypot, sin

import numpy as np
import pybullet as p

import original_scavenger as original
from course import assembly
from original_scavenger import (APPROACH, BAR, BATTERY, BOUNDS, CLOSE, DIM, DURATION,
                                FPS, HZ, LAYOUTS, LIP, NEST, REOPEN, RETURN, TITLE,
                                TRAITS, VIEW, phenotype)


DT = 1. / HZ
UP = (0., 0., 0., 1.)
HEIGHT = .092
DISC_H = .18
LOAD_MASS = .071
FIT_MARGIN = .003
_client = None


def _disconnect():
    if _client is not None and p.isConnected(_client):
        p.disconnect(_client)


atexit.register(_disconnect)


def _world(hub, mass, axle):
    """Start with a clean constraint solver on a worker-local DIRECT connection."""
    global _client
    if _client is None or not p.isConnected(_client):
        _client = p.connect(p.DIRECT)
        if _client < 0:
            raise RuntimeError("Could not initialize PyBullet")
    c = _client
    p.resetSimulation(physicsClientId=c)
    p.setPhysicsEngineParameter(fixedTimeStep=DT, numSolverIterations=12,
                                deterministicOverlappingPairs=1, physicsClientId=c)
    p.setGravity(0., 0., 0., physicsClientId=c)
    # Pyrosim generates the three contact geometries. Bullet advances the
    # chassis and payload, and the controller prescribes the jaw positions.
    robot = assembly(c, "Scavenger", [("Rover", "cylinder", (hub, .16), mass, None, None)],
                     pos=(0., 0., HEIGHT))
    yaw_inertia = mass * axle * axle
    p.changeDynamics(robot, -1, linearDamping=0., angularDamping=0.,
                     localInertiaDiagonal=(yaw_inertia, yaw_inertia, yaw_inertia), physicsClientId=c)
    return c, robot, yaw_inertia


def _start_grasp(c, disc, radius, length):
    """Use the disc's circular cross-section in the planar jaw contact solver."""
    cargo = assembly(c, "Payload", [("Disc", "sphere", (radius,), LOAD_MASS, None, None)],
                     pos=(disc[0], disc[1], HEIGHT))
    p.changeDynamics(cargo, -1, linearDamping=0., angularDamping=0., lateralFriction=0., physicsClientId=c)
    finger = [("Finger", "box", (length, 2*BAR, .70), 0., None, None)]
    jaws = [assembly(c, "Gripper", finger, fixed=True) for _ in range(2)]
    return cargo, jaws


def _latch(c, robot, cargo, jaws, axial):
    for jaw in jaws:
        p.removeBody(jaw, physicsClientId=c)
    # The locked jaws enforce a common yaw and a fixed grip point. Center the
    # target through the constraint solver, leaving drive response load-dependent.
    q = p.getBasePositionAndOrientation(robot, physicsClientId=c)[1]
    cid = p.createConstraint(robot, -1, cargo, -1, p.JOINT_FIXED, (0., 0., 0.),
                             (axial, 0., 0.), (0., 0., 0.), childFrameOrientation=q,
                             physicsClientId=c)
    p.changeConstraint(cid, maxForce=15., physicsClientId=c)
    return cid


def _frame(position, heading, gap, hub, length, foods, statuses, radii):
    x, y = position[:2]
    c, s = cos(heading), sin(heading)
    q = (0., 0., sin(heading/2.), cos(heading/2.))
    shapes = [
        ('box', (0., 0., -.038), UP, (7.6, 4.5, .076), 'ground'),
        ('cylinder', (0., 0., .006), UP, (NEST, .012), 'nest'),
        ('cylinder', (0., 0., .013), UP, (NEST - .04, .004), 'goal'),
    ]
    for j, (tx, ty) in enumerate(foods):
        role = ('cargo', 'gold', 'delivered')[statuses[j]]
        shapes.append(('cylinder', (tx, ty, HEIGHT + .015 * (statuses[j] == 2)), UP,
                       (radii[j], DISC_H), role))

    def part(kind, u, v, z, size, role):
        shapes.append((kind, (x + u*c - v*s, y + u*s + v*c, z), q, size, role))

    part('cylinder', 0., 0., HEIGHT, (hub, .16), 'body')
    part('cylinder', 0., 0., .183, (.79*hub, .038), 'metal')
    part('cylinder', 0., 0., .216, (.54*hub, .035), 'accent')
    part('box', hub*.63, 0., .239, (.19*hub, .54*hub, .031), 'dark')
    part('box', hub*.60, 0., .179, (.9*hub, 2*gap + .113, .065), 'metal')
    for sign in (-1., 1.):
        side = sign*(gap + BAR)
        part('box', -.033, sign*(hub + .041), .087, (.235, .079, .174), 'dark')
        part('box', hub*.60, side, .209, (.106, .077, .054), 'joint')
        part('box', hub*.80 + .0235, side, .13, (.40*hub + .047, .066, .106), 'accent')
        part('box', hub + .047 + .5*length, side, .085, (length, 2*BAR, .11), 'body')
        part('box', hub + .047 + length + BAR, side - sign*.5*LIP, .085,
             (2*BAR, 2*BAR+LIP, .11), 'accent')
    return shapes


def _run(genes, layout, record=False):
    hub, length, open_gap, dock, cruise, steering, brake, servo = map(float, original._parameters.py_func(genes))
    axle = hub + .041
    mass = .72 + .70 * hub + .72 * length + .72 * open_gap
    c, robot, yaw_inertia = _world(hub, mass, axle)
    foods = [tuple(row[:2].tolist()) for row in layout]
    initial = [hypot(*pos) for pos in foods]
    radii = layout[:, 2].tolist()
    statuses = [0] * len(foods)
    target, mode, gap = -1, APPROACH, open_gap
    picked, delivered, remaining, partial = 0, 0, BATTERY, 0.
    approach_ticks, contained_ticks = 0, 0
    position = (0., 0., HEIGHT)
    q = UP
    heading = 0.
    speed_limit = 10.5 * DT / mass
    frames, focus, events = [], [], []

    def snapshot():
        frames.append(_frame(position, heading, gap, hub, length, foods, statuses, radii))
        focus.append(position)

    if record:
        snapshot()
    for tick in range(1, DURATION * HZ + 1):
        x, y = position[:2]
        if target < 0:
            target = min((i for i, state in enumerate(statuses) if state == 0),
                         key=lambda i: hypot(foods[i][0] - x, foods[i][1] - y))
        r = radii[target]
        before = gap
        desired_speed, desired_spin = 0., 0.
        if mode == APPROACH or mode == RETURN:
            if mode == APPROACH:
                dx, dy = foods[target][0] - x, foods[target][1] - y
                setpoint, vmax = dock, cruise
            else:
                dx, dy = -x, -y
                setpoint, vmax = axial, .82 * cruise
            delta = atan2(dy, dx) - heading
            error = atan2(sin(delta), cos(delta))
            desired_speed = min(vmax, max(-.55, brake * (hypot(dx, dy) - setpoint)))
            desired_speed *= max(0., cos(error)) ** 4
            desired_spin = steering * error
            scale = max(1., (abs(desired_speed) + axle * abs(desired_spin)) / vmax)
            desired_speed /= scale
            desired_spin /= scale
        # Force pairs derived from the two wheel-speed errors. Lateral tire
        # grip damps side slip, with a finite friction limit.
        cs, sn = cos(heading), sin(heading)
        if mode == CLOSE:
            gap = max(r if ready else .056, gap - DT * servo)
            if ready:
                u = hub + .047 + length/2.
                for jaw, side in zip(jaws, (gap + BAR, -gap - BAR)):
                    center = (x + u*cs - side*sn, y + u*sn + side*cs, HEIGHT)
                    p.resetBasePositionAndOrientation(jaw, center, q, physicsClientId=c)
        velocity, omega = p.getBaseVelocity(robot, physicsClientId=c)
        speed = velocity[0]*cs + velocity[1]*sn
        slip = velocity[1]*cs - velocity[0]*sn
        spin = omega[2]
        forward_error = desired_speed - speed
        yaw_error = axle * (desired_spin - spin)
        dl = min(speed_limit, max(-speed_limit, forward_error - yaw_error))
        dr = min(speed_limit, max(-speed_limit, forward_error + yaw_error))
        forward = .5 * mass * (dr + dl) * HZ
        sideways = mass * min(14., max(-14., -.78*slip*HZ))
        torque = .5 * yaw_inertia * (dr - dl) * HZ / axle
        p.applyExternalForce(robot, -1, (forward*cs - sideways*sn, forward*sn + sideways*cs, 0.),
                             position, p.WORLD_FRAME, physicsClientId=c)
        p.applyExternalTorque(robot, -1, (0., 0., torque), p.WORLD_FRAME, physicsClientId=c)
        p.stepSimulation(physicsClientId=c)
        position, q = p.getBasePositionAndOrientation(robot, physicsClientId=c)
        heading = 2. * atan2(q[2], q[3])
        x, y = position[:2]
        if mode == APPROACH:
            ex, ey = foods[target][0] - x, foods[target][1] - y
            cs, sn = cos(heading), sin(heading)
            advance = ex * cs + ey * sn
            side = abs(ey * cs - ex * sn)
            gap_error = max(0., side + r + LIP + FIT_MARGIN - open_gap)
            start, end = hub + .047 + r + FIT_MARGIN, hub + .047 + length - r - FIT_MARGIN
            reach_error = max(0., start - advance, advance - end)
            distance_error = abs(hypot(ex, ey) - dock)
            partial = max(partial, .24 / (1 + distance_error) +
                          .22 / (1 + 9 * (gap_error + reach_error + distance_error)))
            # Require the fit to persist during a brief final approach.
            if distance_error < .026 and side < .045 and abs(speed) < .20:
                approach_ticks += 1
                if gap_error == 0. and reach_error == 0.:
                    contained_ticks += 1
                else:
                    contained_ticks = 0
                if approach_ticks == 3:
                    ready, axial = contained_ticks == 3, advance
                    approach_ticks, contained_ticks = 0, 0
                    if ready:
                        cargo, jaws = _start_grasp(c, foods[target], r, length)
                    mode = CLOSE
            else:
                approach_ticks, contained_ticks = 0, 0
        elif mode == CLOSE:
            if ready:
                foods[target] = p.getBasePositionAndOrientation(cargo, physicsClientId=c)[0][:2]
            if gap <= (r if ready else .056):
                if ready:
                    joint = _latch(c, robot, cargo, jaws, axial)
                    picked += 1
                    statuses[target], mode = 1, RETURN
                    if record:
                        events.append(dict(time=tick * DT, action="pickup", disc=target + 1))
                else:
                    mode = REOPEN
        elif mode == RETURN:
            foods[target] = p.getBasePositionAndOrientation(cargo, physicsClientId=c)[0][:2]
            distance = hypot(*foods[target])
            partial = max(partial, .52 + .46 * max(0., 1 - distance / initial[target]))
            if distance + r <= NEST:
                statuses[target] = 2
                p.removeConstraint(joint, physicsClientId=c)
                p.removeBody(cargo, physicsClientId=c)
                delivered += 1
                mode, partial = REOPEN, 0.
                if record:
                    events.append(dict(time=tick * DT, action="delivery", disc=target + 1))
        else:
            gap = min(open_gap, gap + DT * servo)
            if gap >= open_gap:
                mode, target = APPROACH, -1
        drive = 1.16 * mass * (speed*speed + (axle*spin)**2)
        remaining = max(0., remaining - DT*(1.35 + drive) - (1.7 + servo)*abs(gap - before))
        finished = delivered == len(foods) or remaining <= 0.
        if record and (tick % (HZ // FPS) == 0 or finished):
            snapshot()
        if finished:
            break
    elapsed = tick * DT
    success = delivered == len(foods)
    score = delivered + partial
    if success:
        score += .75 * (1 - elapsed / DURATION) + .25 * remaining / BATTERY
    metrics = {"success": success, "delivered": delivered, "picked_up": picked,
               "elapsed_s": round(elapsed, 4), "energy_used_J": round(BATTERY - remaining, 4)}
    scene = dict(frames=frames, focus=focus, events=events, duration=elapsed) if record else None
    return score, metrics, scene


def simulate(genes, case=0, record=False):
    genes = np.asarray(genes, dtype=np.float64)
    if genes.shape != (DIM,) or not np.isfinite(genes).all() or np.any((genes < 0) | (genes > 1)):
        raise ValueError("Expected eight normalized Scavenger genes")
    if case not in (0, 1, 2):
        raise ValueError("Expected a Scavenger case of 0, 1 or 2")
    return _run(genes, LAYOUTS[case], record)
