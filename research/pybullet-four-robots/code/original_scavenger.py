"""Planar gripper and differential-drive foraging under a finite battery budget."""

from math import atan2, cos, hypot, sin

import numpy as np
from numba import njit

TITLE = "Scavenger"
VIEW = "top"
DURATION = 11
DIM = 8
TRAITS = [
    "Hub radius (m)",
    "Finger length (m)",
    "Mouth width (m)",
    "Dock range (m)",
    "Cruise (m/s)",
    "Steering (1/s)",
]
FPS = 24
HZ = 96
BATTERY = 62.0
NEST = 0.54
BAR = 0.026
LIP = 0.045
NODES = 12
BOUNDS = [-3.8, 3.8, -2.25, 2.25]
# Each row gives a disc's initial x, y and radius. The origin is the depot.
LAYOUTS = np.array([
    [[1.92, 0.70, .087], [-1.80, 1.24, .113], [-2.14, -1.02, .127], [2.31, -1.11, .144]],
    [[1.85, -1.12, .087], [-2.08, -.91, .113], [2.05, 1.06, .127], [-2.36, .81, .144]],
    [[-1.96, -.72, .101], [1.83, 1.14, .123], [2.18, -1.06, .145], [-2.43, .68, .163]],
])
APPROACH, CLOSE, RETURN, REOPEN = range(4)


@njit
def _parameters(g):
    return (.155 + .115 * g[0], .245 + .29 * g[1], .116 + .25 * g[2],
            .335 + .48 * g[3], .78 + 1.93 * g[4], 1.7 + 10.3 * g[5],
            1.25 + 5.75 * g[6], .45 + 1.30 * g[7])


def phenotype(genes):
    values = _parameters(np.asarray(genes, dtype=float))
    visible = (values[0], values[1], 2 * (values[2] - LIP), *values[3:6])
    return dict(zip(TRAITS, [round(v, 3) for v in visible], strict=True))


@njit
def _snapshot(nodes, x, y, heading, radius, length, gap):
    """Project the planar carriage and both sliding jaws into world coordinates."""
    c, s = cos(heading), sin(heading)
    nodes[0, 0], nodes[0, 1], nodes[0, 2] = x, y, radius
    nodes[1, 0], nodes[1, 1], nodes[1, 2] = x - .96 * radius*c, y - .96 * radius*s, .057
    root = radius + .047
    for side in range(2):
        offset = 2 + 5 * side
        sign = 1 if side == 0 else -1
        jaw = gap + BAR
        for j in range(5):
            if j == 0:
                u, v, r = 0., .83 * radius, .064
            elif j == 1:
                u, v, r = .57 * radius, jaw + .042, .05
            elif j == 2:
                u, v, r = root, jaw, .042
            elif j == 3:
                u, v, r = root + length, jaw, BAR
            else:
                u, v, r = root + length, jaw - LIP, BAR
            nodes[offset+j, 0] = x + u*c - sign*v*s
            nodes[offset+j, 1] = y + u*s + sign*v*c
            nodes[offset+j, 2] = r


@njit
def _run(g, layout, record):
    hub, length, open_gap, dock, cruise, steering, brake, servo = _parameters(g)
    wheel_arm = hub + .041
    inertia = .72 + .70 * hub + .72 * length + .72 * open_gap
    steps = DURATION * HZ
    dt = 1. / HZ
    foods = layout.copy()
    n_items = len(foods)
    statuses = np.zeros(n_items, dtype=np.int64)
    nframes = FPS * DURATION + 1 if record else 0
    frames = np.empty((nframes, NODES, 3))
    history = np.empty((nframes, n_items, 4))
    x, y, heading, speed, spin = 0., 0., 0., 0., 0.
    remaining, elapsed = BATTERY, 0.
    picked, delivered = 0, 0
    gap, mode, target = open_gap, APPROACH, -1
    axial, ready = 0., False
    partial = 0.
    for tick in range(steps + 1):
        if record and tick % (HZ // FPS) == 0:
            k = tick // (HZ // FPS)
            _snapshot(frames[k], x, y, heading, hub, length, gap)
            for j in range(n_items):
                history[k, j, :3] = foods[j]
                history[k, j, 3] = statuses[j]
        if tick == steps:
            break
        if delivered == n_items or remaining <= 0:
            if not record:
                break
            continue
        elapsed = (tick + 1) * dt
        if target == -1:
            best = 1.e10
            for j in range(n_items):
                d = hypot(foods[j, 0] - x, foods[j, 1] - y)
                if statuses[j] == 0 and d < best:
                    best, target = d, j
        r = foods[target, 2]
        before_gap = gap
        if mode == APPROACH or mode == RETURN:
            if mode == APPROACH:
                dx, dy = foods[target, 0] - x, foods[target, 1] - y
                setpoint, vmax = dock, cruise
            else:
                dx, dy = -x, -y
                setpoint, vmax = axial, .82 * cruise
            distance = hypot(dx, dy)
            delta = atan2(dy, dx) - heading
            error = atan2(sin(delta), cos(delta))
            # Limit both wheel speeds and their equivalent drive acceleration.
            desired_speed = min(vmax, max(-.55, brake * (distance - setpoint)))
            desired_speed *= max(0., cos(error))**4
            desired_spin = steering * error
            wheel_scale = max(1., (abs(desired_speed) + wheel_arm * abs(desired_spin)) / vmax)
            left, right = speed - wheel_arm * spin, speed + wheel_arm * spin
            max_change = 10.5 * dt / inertia
            left += max(-max_change, min(max_change, (desired_speed - wheel_arm*desired_spin)/wheel_scale - left))
            right += max(-max_change, min(max_change, (desired_speed + wheel_arm*desired_spin)/wheel_scale - right))
            speed = (left + right) / 2
            spin = (right - left) / (2 * wheel_arm)
            x += speed * cos(heading + .5 * spin * dt) * dt
            y += speed * sin(heading + .5 * spin * dt) * dt
            heading += spin * dt
            if mode == APPROACH:
                ex, ey = foods[target, 0] - x, foods[target, 1] - y
                advance = ex * cos(heading) + ey * sin(heading)
                side = abs(ey * cos(heading) - ex * sin(heading))
                gap_error = max(0., side + r + LIP - open_gap)
                start, end = hub + .047 + r, hub + .047 + length - r
                reach_error = max(0., start - advance, advance - end)
                # Reward approach and a close geometric match, even after a miss.
                remaining_range = abs(hypot(ex, ey) - dock)
                partial = max(partial, .24 / (1 + remaining_range) +
                              .22 / (1 + 9 * (gap_error + reach_error + remaining_range)))
                if remaining_range < .026 and side < .045 and abs(speed) < .20:
                    ready = gap_error <= 0. and reach_error <= 0.
                    axial = advance
                    mode = CLOSE
                    speed, spin = 0., 0.
        elif mode == CLOSE:
            stop_gap = r if ready else .056
            gap = max(stop_gap, gap - dt * servo)
            if ready:
                # The nearer finger slides the disc toward the gripper midline.
                ex, ey = foods[target, 0] - x, foods[target, 1] - y
                lateral = ey*cos(heading) - ex*sin(heading)
                lateral = max(r - gap, min(gap - r, lateral))
                foods[target, 0] = x + axial*cos(heading) - lateral*sin(heading)
                foods[target, 1] = y + axial*sin(heading) + lateral*cos(heading)
            if gap <= stop_gap:
                if ready:
                    picked += 1
                    statuses[target] = 1
                    mode = RETURN
                else:
                    mode = REOPEN
        else:
            gap = min(open_gap, gap + dt * servo)
            if gap >= open_gap:
                mode, target = APPROACH, -1
        if mode == RETURN:
            foods[target, 0] = x + axial * cos(heading)
            foods[target, 1] = y + axial * sin(heading)
            to_nest = hypot(foods[target, 0], foods[target, 1])
            initial = hypot(layout[target, 0], layout[target, 1])
            partial = max(partial, .52 + .46 * max(0., 1 - to_nest/initial))
            if to_nest + r <= NEST:
                statuses[target] = 2
                delivered += 1
                mode = REOPEN
                speed, spin, partial = 0., 0., 0.
        # Quadratic drive draw, idle electronics and a closing/opening stroke cost.
        drive = 1.16 * inertia * (speed**2 + (wheel_arm * spin)**2)
        remaining = max(0., remaining - dt * (1.35 + drive) - (1.7 + servo) * abs(gap - before_gap))
    score = delivered + partial
    if delivered == n_items:
        score += .75 * (1 - elapsed / DURATION) + .25 * remaining / BATTERY
    return score, delivered, picked, elapsed, BATTERY - remaining, frames, history


def simulate(genes, case=0, record=False):
    genes = np.asarray(genes, dtype=np.float64)
    if genes.shape != (DIM,) or not np.isfinite(genes).all() or np.any((genes < 0) | (genes > 1)):
        raise ValueError("Expected eight normalized Scavenger genes")
    if case not in (0, 1, 2):
        raise ValueError("Expected a Scavenger case of 0, 1 or 2")
    score, delivered, picked, elapsed, used, frames, history = _run(genes, LAYOUTS[case], record)
    metrics = {"success": delivered == len(LAYOUTS[case]), "delivered": delivered, "picked_up": picked,
               "elapsed_s": round(elapsed, 4), "energy_used_J": round(used, 4)}
    if not record:
        return score, metrics, None
    links = [[0, 1, .085]]
    for offset in (2, 7):
        links.extend([[0, offset, .087], [offset, offset+1, .074], [offset+1, offset+2, .062],
                      [offset+2, offset+3, BAR*2], [offset+3, offset+4, BAR*2]])
    labels = ("free", "held", "delivered")
    items = [[[float(x), float(y), float(r), labels[int(status)]] for x, y, r, status in row]
             for row in history]
    scene = {"bounds": BOUNDS, "frames": frames, "links": links, "nest": [0., 0., NEST],
             "items": items, "head": 0}
    return score, metrics, scene
