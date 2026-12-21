"""Axially guided crawler with frictional, expanding sleeves and telescoping struts."""

from math import cos, pi, sqrt

import numpy as np
from numba import njit


TITLE = "Burrower"
VIEW = "side"
DURATION = 9
DIM = 9
TRAITS = ["Modules", "Pitch (m)", "Sleeve radius (m)", "Stroke (m)", "Pulse rate (Hz)", "Wave lag (deg)"]
FPS = 24
TICKS = 288
STEPS = DURATION * TICKS
FINISH = 2.44

# Each coordinate gives the distance from the central guide to either wall.
COURSES = (
    ((-30., .164), (.10, .164), (.49, .114), (.80, .114), (1.21, .182),
     (1.52, .182), (1.93, .126), (2.18, .126), (2.66, .159), (9., .159)),
    ((-30., .171), (.07, .171), (.43, .120), (.59, .120), (.99, .179),
     (1.37, .179), (1.82, .111), (2.24, .111), (2.65, .172), (9., .172)),
    ((-30., .153), (.16, .153), (.65, .105), (.95, .105), (1.44, .173),
     (1.67, .173), (2.12, .132), (2.27, .132), (2.82, .184), (9., .184)),
)


@njit(cache=True)
def _decode(g):
    count = min(8, 4 + int(g[0] * 5))
    pitch = .315 + .116 * g[1]
    resting_radius = .054 + .068 * g[2]
    inflation = .045 + .094 * g[3]
    amplitude = .026 + .119 * g[4]
    frequency = .54 + 1.74 * g[5]
    lag = (g[6] * 2.0 - 1.) * pi
    offset = 2. * pi * g[7]
    phase0 = 2. * pi * g[8]
    return count, pitch, resting_radius, inflation, amplitude, frequency, lag, offset, phase0


def phenotype(genes):
    n, pitch, radius, expansion, amplitude, hz, lag, _, _ = _decode(np.asarray(genes, dtype=float))
    values = (n, round(pitch, 3), round(radius + expansion, 3), round(2 * amplitude, 3),
              round(hz, 2), round(lag * 180 / pi, 1))
    return dict(zip(TRAITS, values, strict=True))


@njit(cache=True)
def _wall(position, profile):
    # Nearest point on the piecewise-linear upper wall. The lower wall is its mirror.
    if position <= profile[1, 0] - .3:
        return profile[0, 1], 0.
    if position >= profile[-2, 0] + .3:
        return profile[-1, 1], 0.
    distance_sq = 1e6
    axial_normal = 0.
    for j in range(profile.shape[0] - 1):
        x0, y0 = profile[j]
        dx = profile[j + 1, 0] - x0
        dy = profile[j + 1, 1] - y0
        if position < x0 - .3 or position > x0 + dx + .3:
            continue
        u = max(0., min(1., ((position - x0) * dx - y0 * dy) / (dx * dx + dy * dy)))
        rx = position - (x0 + u * dx)
        ry = y0 + u * dy
        if rx * rx + ry * ry < distance_sq:
            distance_sq = rx * rx + ry * ry
            axial_normal = rx
    distance = sqrt(distance_sq)
    return distance, axial_normal / distance


@njit(cache=True)
def _run(g, profile, record):
    n, pitch, base_r, expansion, amp, hz, lag, offset, phase0 = _decode(g)
    dt = 1. / TICKS
    x = np.arange(1 - n, 1, dtype=np.float64) * pitch
    start = x.copy()
    v = np.zeros(n)
    force = np.empty(n)
    friction = np.empty(n)
    radius = np.empty(n)
    frames = np.empty((DURATION * FPS + 1 if record else 0, n, 3))
    finish_time = float(DURATION)
    crossed = False
    max_overlap = 0.

    for tick in range(STEPS + 1):
        t = tick * dt
        phase = 2. * pi * hz * t + phase0
        ramp = min(1., t / .32)
        for i in range(n):
            distance, nx = _wall(x[i], profile)
            free_radius = base_r + .5 * expansion * ramp * (1. + cos(phase - lag * i))
            radius[i] = min(free_radius, distance)
            # Pressure on each wall is a unilateral linear spring with a relief valve.
            pressure = min(13., max(0., 270. * (free_radius - distance)))
            force[i] = 2. * nx * pressure - 1.7 * v[i]
            friction[i] = .22 + .80 * 2. * pressure * sqrt(max(0., 1. - nx * nx))

        if record and tick % (TICKS // FPS) == 0:
            frame = tick // (TICKS // FPS)
            for i in range(n):
                frames[frame, i, 0] = x[i]
                frames[frame, i, 1] = 0.
                frames[frame, i, 2] = radius[i]

        if tick == STEPS:
            break

        for i in range(n - 1):
            rest = pitch + amp * ramp * cos(phase - lag * (i + .5) + offset)
            length = x[i + 1] - x[i]
            relative_speed = v[i + 1] - v[i]
            tension = 165. * (length - rest) + 4. * relative_speed
            tension = min(14., max(-14., tension))
            # Inflated sleeves act as soft bumpers when two modules approach.
            intrusion = max(0., radius[i] + radius[i + 1] - length)
            max_overlap = max(max_overlap, intrusion)
            if intrusion > 0.:
                tension -= max(0., 1800. * intrusion - 9. * relative_speed)
            force[i] += tension
            force[i + 1] -= tension

        for i in range(n):
            # Impulse projection permits static friction without artificial sign flips.
            trial = v[i] + dt * force[i] / .16
            hold = dt * friction[i] / .16
            v[i] = max(0., trial - hold) + min(0., trial + hold)
            x[i] += dt * v[i]

        if x[0] >= FINISH:
            crossed = True
            finish_time = t + dt
            if record:
                for frame in range(tick // (TICKS // FPS) + 1, DURATION * FPS + 1):
                    for i in range(n):
                        frames[frame, i, 0] = x[i]
                        frames[frame, i, 1] = 0.
                        frames[frame, i, 2] = radius[i]
            break

    distance = np.mean(x - start)
    # A full crossing yields a time bonus. The tail, not the nose, must pass.
    score = min(x[0], FINISH) + (DURATION - finish_time) * .55
    return score, x[0], distance, crossed, finish_time, max_overlap, frames


def simulate(genes, case=0, record=False):
    genome = np.asarray(genes, dtype=np.float64)
    if genome.shape != (DIM,) or not np.all((genome >= 0.) & (genome <= 1.)):
        raise ValueError("Expected nine normalized crawler genes")
    if case not in (0, 1, 2):
        raise ValueError("Unknown tunnel")
    profile = np.asarray(COURSES[case], dtype=np.float64)
    score, tail, distance, crossed, elapsed, overlap, frames = _run(genome, profile, record)
    metrics = {"success": bool(crossed), "tail_x_m": float(tail), "travel_m": float(distance),
               "elapsed_s": float(elapsed), "pad_compression_m": float(overlap)}
    if not record:
        return float(score), metrics, None
    n = frames.shape[1]
    left = min(-1.95, float(np.min(frames[:, :, 0])) - .32)
    right = max(3., float(np.max(frames[:, :, 0])) + .32)
    visible_wall = [(left, profile[0, 1]), *COURSES[case][1:-1], (right, profile[-1, 1])]
    scene = {"bounds": [left, right, -.70, .70], "frames": frames,
             "links": [[i, i + 1, .071] for i in range(n - 1)], "head": n - 1,
             "lower": [[x, -y] for x, y in visible_wall], "upper": [list(pt) for pt in visible_wall],
             "target_x": FINISH}
    return float(score), metrics, scene
