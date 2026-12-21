"""Side-view paddle walker. All fields and recorded positions use SI units."""
from math import asin, cos, pi, sin, sqrt, tanh

import numpy as np
from numba import njit

TITLE = "Amphibian"
VIEW = "side"
DURATION = 8
DIM = 11
TRAITS = ["Leg count", "Leg length (cm)", "Blade (cm)", "Swing (% leg)", "Land (Hz)", "Swim (Hz)"]
FPS = 24
SUBSTEPS = 5
BANK = 2.25
FINISH = 4.55
DEPTH = 0.95
RAMP = 0.84
ANKLE_R = 0.023
PADDLE_R = 0.015
# Surface traction coefficient, water current (positive downstream), hull drag coefficient.
CONDITIONS = ((0.85, 0.0, 4.0), (0.55, 0.0, 4.0), (0.85, -0.12, 4.65))


def _decode(genes):
    g = np.asarray(genes, dtype=np.float64)
    if g.shape != (DIM,) or not np.isfinite(g).all() or g.min() < 0.0 or g.max() > 1.0:
        raise ValueError(f"Expected {DIM} normalized genes")
    return (
        min(4, 2 + int(g[0] * 3)),
        0.21 + 0.20 * g[1],
        0.05 + 0.15 * g[2],
        0.16 + 0.32 * g[3],
        0.45 + 2.55 * g[4],
        0.45 + 2.55 * g[5],
        2.0 * pi * g[6],
        2.0 * pi * g[7],
        (g[8] - 0.5) * 2.0 * pi,
        0.22 + 1.35 * g[9],
        0.07 + 0.10 * g[10],
    )


def phenotype(genes):
    count, length, blade, swing, land_rate, swim_rate, *_ = _decode(genes)
    values = (count, round(length * 100, 1), round(blade * 100, 1),
              round(swing * 100, 1), round(land_rate, 2), round(swim_rate, 2))
    return dict(zip(TRAITS, values, strict=True))


@njit(cache=True)
def _clip(value):
    return min(1., max(0., value))


@njit(cache=True)
def _bed(x):
    return -DEPTH * _clip((x - BANK) / RAMP)


@njit(cache=True)
def _integrate(design, conditions, record):
    count, length, blade, swing, land_hz, swim_hz, land_lag, swim_lag, offset, fan, lift = design
    traction, current, hull_drag = conditions
    span = 0.29 * (count - 1)
    mass = 0.96 + count * (0.075 + 0.34 * length + 0.48 * blade)
    height = 0.82 * length + ANKLE_R
    dt = 1.0 / (FPS * SUBSTEPS)
    steps = DURATION * FPS * SUBSTEPS
    samples = DURATION * FPS + 1 if record else 0
    frames = np.empty((samples, 4 * count + 2, 3))
    wetness = np.empty(samples)
    phase, x, speed, work = 0., 0., 0., 0.
    lag = land_lag
    lag_shift = (swim_lag - land_lag + pi) % (2. * pi) - pi
    crossing_time, finish_time = -1., -1.
    for step in range(steps + 1):
        time = step * dt
        if x >= BANK and crossing_time < 0.:
            crossing_time = time
        if x >= FINISH and finish_time < 0.:
            finish_time = time
        sample = record and (step % SUBSTEPS == 0 or finish_time >= 0.)
        index = (step + SUBSTEPS - 1) // SUBSTEPS
        # The rear of the hull follows the bank until buoyancy supports it.
        hull_y = max(0.026, height + _bed(x - 0.5 * span))
        wet = _clip((height - hull_y) / (height - 0.026))
        if sample:
            frames[index, 0] = (x - 0.5 * span - .115, hull_y + .035, .061)
            frames[index, 1] = (x + 0.5 * span + .115, hull_y + .035, .084)
            wetness[index] = wet
        hz = land_hz + wet * (swim_hz - land_hz)
        omega = 2. * pi * hz
        # Slew inter-leg phase rather than snapping between two gaits.
        lag_limit = .65 * omega / (count - 1)
        lag_rate = max(-lag_limit, min(lag_limit, 6. * (land_lag + wet * lag_shift - lag)))
        # A finite motor torque falls with commanded cycle rate. Longer blades
        # supply larger wetted area, while costing leverage and swing work.
        max_force = 1.20 * (1. - hz / 3.65) / (length + 0.6 * blade)
        water_speed = speed - current
        force = -wet * hull_drag * water_speed * abs(water_speed)
        force -= (1. - wet) * (0.023 * mass * 9.81 * tanh(speed / .04) + .4 * speed * abs(speed))
        power = 0.
        for i in range(count):
            angle = phase + lag * i
            leg_omega = omega + lag_rate * i
            arm_x = x - .5 * span + .29 * i
            dx = length * swing * sin(angle)
            ankle_x = arm_x + dx
            desired_y = hull_y - length * (0.77 - lift * cos(angle))
            floor_y = _bed(ankle_x)
            ankle_y = max(desired_y, floor_y + ANKLE_R)
            relative_x = leg_omega * length * swing * cos(angle)
            relative_y = -leg_omega * length * lift * sin(angle)
            # Contact is a compliant press with slip-limited tangential traction.
            compression = ankle_y - desired_y
            normal = min(330. * compression, 2.1 * mass * 9.81 / count)
            ground = -min(max_force, traction * normal) * tanh((speed + relative_x) / .115)
            force += ground
            # The blade points back on land and folds down in the water. Clip
            # the motion if the trailing edge would strike the sloping bed.
            clearance = _clip((ankle_y - PADDLE_R - _bed(ankle_x - blade)) / blade)
            beta = wet * fan * .5 * (1. - cos(angle + offset))
            beta_dot = wet * fan * .5 * leg_omega * sin(angle + offset)
            if sin(beta) > clearance:
                beta = asin(clearance)
                beta_dot = 0.
            sine, cosine = sin(beta), cos(beta)
            tip_x = ankle_x - blade * cosine
            tip_y = ankle_y - blade * sine
            immersed = _clip((-0.5 * (ankle_y + tip_y) + PADDLE_R) / (2.0 * PADDLE_R))
            # Normal drag at each blade's midpoint, projected along the track.
            normal_velocity = ((water_speed + relative_x) * sine - relative_y * cosine
                               + .5 * blade * beta_dot)
            water = -0.5 * 1000. * 1.24 * .075 * blade * immersed * abs(normal_velocity) * normal_velocity
            water = min(max_force, max(-max_force, water))
            force += water * sine
            power += abs(ground * relative_x) + abs(water * (normal_velocity - water_speed * sine))
            power += .11 * (length / .30) ** 2 * (blade / .12) * hz ** 2
            if sample:
                # Equal-length links solve the actual, floor-clipped foot pose.
                dy = ankle_y - hull_y
                reach = sqrt(dx * dx + dy * dy)
                bow = .5 * sqrt(max(0., length * length - reach * reach)) / max(reach, .0001)
                k = 2 + i * 4
                frames[index, k] = (arm_x, hull_y, .045)
                frames[index, k + 1] = (arm_x + .5 * dx - bow * dy, hull_y + .5 * dy + bow * dx, .033)
                frames[index, k + 2] = (ankle_x, ankle_y, ANKLE_R)
                frames[index, k + 3] = (tip_x, tip_y, PADDLE_R)
        if step == steps:
            break
        if finish_time >= 0.:
            if record:
                for k in range(index + 1, samples):
                    frames[k] = frames[index]
                    wetness[k] = wetness[index]
            break
        # Integrate longitudinal body momentum. Backward travel is possible.
        speed += dt * force / mass
        x += speed * dt
        phase += omega * dt
        lag += lag_rate * dt
        work += power * dt
    return x, crossing_time, finish_time, work, frames, wetness


def simulate(genes, case=0, record=False):
    if case not in (0, 1, 2):
        raise ValueError("Unknown course")
    design = _decode(genes)
    x, crossing, finish, work, frames, wetness = _integrate(design, CONDITIONS[case], record)
    success = finish >= 0.
    score = min(x, FINISH) + (0.40 * (DURATION - finish) if success else 0.) - 0.002 * work
    metrics = {"success": success, "distance_m": min(x, FINISH), "bank_s": crossing,
               "finish_s": finish, "work_J": work}
    if not record:
        return score, metrics, None
    links = [[0, 1, .125]]
    for i in range(design[0]):
        shoulder = 2 + i * 4
        links.extend([[shoulder, shoulder + 1, .048], [shoulder + 1, shoulder + 2, .036],
                      [shoulder + 2, shoulder + 3, .030]])
    scene = {
        "bounds": [-1.0, FINISH + .96, -1.08, 1.08],
        "frames": frames, "links": links, "head": 1,
        "lower": [[-1.0, 0.], [BANK, 0.], [BANK + RAMP, -DEPTH], [FINISH + .96, -DEPTH]],
        "water_x": BANK, "water_y": 0., "target_x": FINISH,
        "wet_fraction": wetness, "finish_time": finish if success else None,
    }
    return score, metrics, scene
