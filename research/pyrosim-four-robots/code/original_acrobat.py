"""Planar spring hopper. Lengths in metres, time in seconds, forces in newtons.

A mass lumped at the hip sits over an articulated, telescoping takeoff leg.
The spring-powered launch, free flight, and damped skid all have closed-form
motions. Only the recorder samples those motions, so scoring and movies share
the same contact events. The two struts are an inverse-kinematic drawing of
the effective leg. There is no angular inertia or active thrust in flight.
"""

from math import acos, cos, exp, hypot, radians, sin, sqrt

import numpy as np

TITLE = "Acrobat"
VIEW = "side"
DURATION = 8
DIM = 7
TRAITS = [
    "Leg length (m)", "Foot span (m)", "Spring (N/m)",
    "Compression (%)", "Range gain (%/m)", "Tilt (deg)",
]
FPS = 24
GRAVITY = 9.81
PAD_RADIUS = 0.045
MAX_SPRING_WORK = 24.0
LOAD_TIME = 0.42
RESET_TIME = 0.26
SETTLE_TIME = 0.15
COURSES = (
    ((-0.77, 0.55, 0.00), (1.72, 2.44, 0.10), (4.25, 4.97, 0.24), (7.34, 8.06, 0.44)),
    ((-0.77, 0.55, 0.00), (1.86, 2.58, 0.10), (4.55, 5.27, 0.24), (7.83, 8.55, 0.44)),
    ((-0.77, 0.55, 0.00), (1.72, 2.44, 0.14), (4.25, 4.97, 0.33), (7.34, 8.06, 0.58)),
)
GRIP_FACTORS = (1.0, 1.0, 0.83)


def _decode(genes):
    length, width, spring, compression, gain, tilt, steering = map(float, genes)
    return (0.40 + 0.36 * length, 0.20 + 0.40 * width,
            350.0 + 330.0 * spring, 0.20 + 0.30 * compression,
            -0.055 + 0.22 * gain, 22.0 + 34.0 * tilt, -14.0 + 28.0 * steering)


def phenotype(genes):
    length, width, spring, compression, gain, tilt, _ = _decode(genes)
    traits = (round(length, 3), round(width, 3), round(spring, 1),
              round(100 * compression, 1), round(100 * gain, 1), round(tilt, 1))
    return dict(zip(TRAITS, traits, strict=True))


def _ease(fraction):
    return fraction * fraction * (3.0 - 2.0 * fraction)


def _flight_contact(platforms, origin, ground, offset, vx, vy, half_width):
    """Find first contact of the airborne pad against the rectangular course."""
    apex = vy / GRAVITY
    peak = ground + vy * vy / (2 * GRAVITY)
    # The leg sweeps from trailing to directly underneath the hip by apex.
    def pad_x(t):
        return origin + vx * t + offset * _ease(min(t / apex, 1.0))

    end = (vy + sqrt(vy * vy + 2 * GRAVITY * (ground + 0.81))) / GRAVITY
    collision, hit = "fall", None
    for index, (left, right, height) in enumerate(platforms):
        if right < origin - half_width:
            continue
        # At most one descending intersection with the horizontal top.
        # A low or short jump can instead hit the leading vertical face.
        delta = sqrt(2 * max(0.0, peak - height) / GRAVITY)
        rising, descending = apex - delta, apex + delta
        position = pad_x(descending)
        if (height <= peak and descending <= end
                and position + half_width >= left and position - half_width <= right):
            end, collision, hit = descending, "touchdown", index
        if height <= ground or pad_x(end) + half_width < left:
            continue
        if (height <= peak and pad_x(rising) + half_width < left
                and position + half_width >= left):
            continue
        lo, hi = 0.0, end
        for _ in range(23):
            mid = (lo + hi) / 2
            if pad_x(mid) + half_width < left:
                lo = mid
            else:
                hi = mid
        bottom = ground + vy * hi - 0.5 * GRAVITY * hi * hi
        if bottom < height and hi < end:
            end, collision, hit = hi, "wall", index
    return end, collision, hit


class _Movie:
    """Evaluate analytical phase paths at 24 Hz including initial and final poses."""

    def __init__(self, length, width, platforms):
        self.length = length
        self.width = width
        self.platforms = platforms
        self.frames = []
        self.contact = []
        self.events = []
        self.last = None

    def event(self, time, name, gap):
        self.events.append({"time_s": round(time, 5), "event": name, "gap": gap})

    def _pose(self, x, ground, dx, dy):
        # Position the two knees at the intersections of equal half-strut arcs.
        leg = hypot(dx, dy)
        bend = 0.5 * sqrt(max(0.0, (1.08 * self.length) ** 2 - leg ** 2))
        knee_x, knee_y = dy * bend / leg, -dx * bend / leg
        ankle_y = ground + PAD_RADIUS
        mid_x, mid_y = x + dx / 2, ankle_y + dy / 2
        return [[x + dx, ankle_y + dy, 0.124],
                [mid_x - knee_x, mid_y - knee_y, 0.041],
                [mid_x + knee_x, mid_y + knee_y, 0.041],
                [x, ankle_y, 0.048],
                [x - self.width / 2 + PAD_RADIUS, ankle_y, PAD_RADIUS],
                [x + self.width / 2 - PAD_RADIUS, ankle_y, PAD_RADIUS]]

    def phase(self, start, duration, path, contact=True):
        self.last = self._pose(*path(duration))
        while len(self.frames) <= FPS * DURATION and len(self.frames) / FPS < start + duration:
            local_time = max(0.0, len(self.frames) / FPS - start)
            self.frames.append(self._pose(*path(local_time)))
            self.contact.append(contact)

    def finish(self, terminal_contact):
        while len(self.frames) <= FPS * DURATION:
            self.frames.append(self.last)
            self.contact.append(terminal_contact)
        frames = np.array(self.frames)
        left = min(-1.06, float(frames[:, :, 0].min() - 0.25))
        right = max(self.platforms[-1][1] + 0.38, float(frames[:, :, 0].max() + 0.25))
        top = max(3.20, float(frames[:, :, 1].max() + 0.35))
        return {"bounds": [left, right, -1.0, top], "frames": frames, "head": 0,
                "links": [[0, 1, 0.058], [0, 2, 0.058], [1, 3, 0.050], [2, 3, 0.050],
                          [3, 4, 0.075], [3, 5, 0.075]],
                "platforms": [list(platform) for platform in self.platforms],
                "target_x": sum(self.platforms[-1][:2]) / 2, "contact": self.contact,
                "events": self.events}


def simulate(genes, case=0, record=False):
    """Return fitness, outcomes and (optionally) replayer frames for one course."""
    if case not in range(len(COURSES)):
        raise ValueError("Unknown Acrobat course")
    length, width, k, charge, gain, tilt, steering = _decode(genes)
    platforms = COURSES[case]
    mass = 0.42 + 0.43 * length + 0.51 * width
    grip = GRIP_FACTORS[case] * (0.64 + 1.75 * width)
    omega = sqrt(k / mass)
    braking = 29.0 + 0.035 * k / mass
    resting = 0.84 * length
    x = sum(platforms[0][:2]) / 2
    ground = platforms[0][2]
    t, spring_work, accuracy = 0.0, 0.0, 0.0
    completed = 0
    errors = []
    partial = 0.0
    movie = _Movie(length, width, platforms) if record else None
    terminal_contact = True
    for gap, (left, right, height) in enumerate(platforms[1:], 1):
        target = (left + right) / 2.0
        distance = target - x
        # Range measurement feeds both the preload and lean servos.
        requested = max(0.13, min(0.56, charge + gain * (distance - 2.35)))
        compression = min(length * requested, sqrt(2.0 * MAX_SPRING_WORK / k))
        angle = radians(max(18.0, min(58.0, tilt + steering * (distance - 2.35))))
        lateral, vertical = sin(angle), cos(angle)
        compressed = length - compression
        spring_work += 0.5 * k * compression * compression
        if movie:
            movie.event(t, "load", gap)

            def crouch(elapsed):
                u = _ease(elapsed / LOAD_TIME)
                axis = resting + (compressed - resting) * u
                return x, ground, axis * sin(angle * u), axis * cos(angle * u)

            movie.phase(t, LOAD_TIME, crouch)
        t += LOAD_TIME
        # The guided launch rail supports transverse reaction until leg release.
        # Along it, m*s'' = k*(L-s) - m*g*cos(angle), with s(0)=L-compression.
        sag = GRAVITY * vertical / (omega * omega)
        if compression <= 2 * sag:
            if movie:
                movie.event(t, "stall", gap)
            errors.append(distance)
            break
        drive = acos(-sag / (compression - sag)) / omega
        velocity = sqrt(omega * omega * compression * compression - 2 * GRAVITY * compression * vertical)
        if movie:
            def extend(elapsed):
                axis = length - sag - (compression - sag) * cos(omega * elapsed)
                return x, ground, axis * lateral, axis * vertical

            movie.phase(t, drive, extend)
        t += drive
        offset, clearance = length * lateral, length * vertical
        vx, vy = velocity * lateral, velocity * vertical
        flight, collision, hit = _flight_contact(platforms, x, ground, offset, vx, vy, width / 2)

        def ballistic(elapsed):
            sweep = _ease(min(1.0, GRAVITY * elapsed / vy))
            return (x + offset * sweep + vx * elapsed,
                    ground + vy * elapsed - 0.5 * GRAVITY * elapsed * elapsed,
                    offset * (1 - sweep), clearance)

        if movie:
            movie.event(t, "launch", gap)
            movie.phase(t, flight, ballistic, contact=False)
            movie.event(t + flight, collision, gap)
        t += flight
        landing_x = ballistic(flight)[0]
        error = abs(landing_x - target)
        # Shape failed attempts by the range error relative to the next top.
        # This provides a gradient even when several short jumps hit one wall.
        discriminant = vy * vy - 2 * GRAVITY * (height - ground)
        plane_time = (vy + sqrt(max(0.0, discriminant))) / GRAVITY
        range_error = abs(x + offset + vx * plane_time - target)
        partial = 0.60 * exp(-range_error / 0.75)
        if collision != "touchdown" or hit != gap:
            terminal_contact = collision == "touchdown"
            errors.append(error)
            if movie and terminal_contact:
                movie.event(t, "miss", gap)
            break

        margin = (right - left - width) / 2
        if error > margin:
            errors.append(error)
            if movie:
                movie.event(t, "edge", gap)
            break

        # Vertical damper exerts m*(braking+g) until the downward speed vanishes.
        # The sled skids under Coulomb friction, with residual braking at mu*g.
        down = GRAVITY * flight - vy
        soak_time = down / braking
        absorb = down * soak_time / 2
        available = clearance - max(0.115, 0.32 * length)
        initial_drag = grip * (braking + GRAVITY)
        drag_time = min(soak_time, vx / initial_drag)
        residual = max(0.0, vx - initial_drag * drag_time)
        stop_time = soak_time + residual / (grip * GRAVITY)

        def damp(elapsed):
            u = min(elapsed, soak_time)
            v = min(elapsed, drag_time)
            w = max(0.0, elapsed - soak_time)
            shift = vx * v - 0.5 * initial_drag * v * v + residual * w - 0.5 * grip * GRAVITY * w * w
            shim = down * u - 0.5 * braking * u * u
            return landing_x + shift, height, 0.0, clearance - shim

        status = "landed"
        if absorb > available:
            stop_time = (down - sqrt(down * down - 2.0 * braking * available)) / braking
            status = "bottomed"
        if damp(stop_time)[0] + width / 2 > right:
            lo, hi = 0.0, stop_time
            for _ in range(23):
                mid = (lo + hi) / 2.0
                if damp(mid)[0] + width / 2 <= right:
                    lo = mid
                else:
                    hi = mid
            stop_time = lo
            status = "skid"
        if movie:
            movie.phase(t, stop_time, damp)
        t += stop_time
        x = damp(stop_time)[0]
        error = abs(x - target)
        errors.append(error)
        if status != "landed" or t + SETTLE_TIME > DURATION:
            if movie:
                movie.event(t, status if status != "landed" else "timeout", gap)
            partial = 0.62 + 0.15 * exp(-error)
            break

        ground = height
        compressed_height = clearance - absorb
        if movie:
            def reset(elapsed):
                return x, ground, 0.0, compressed_height + (resting - compressed_height) * _ease(elapsed / RESET_TIME)

            movie.phase(t, RESET_TIME, reset)
            movie.event(t + SETTLE_TIME, "landed", gap)
        t += RESET_TIME
        completed += 1
        partial = 0.0
        accuracy += 1 - error / margin
        if t >= DURATION:
            break

    success = completed == len(platforms) - 1
    if movie and success:
        movie.event(t, "finish", completed)
    score = 1.25 * completed + partial + 0.13 * accuracy - 0.001 * spring_work
    metrics = {"success": success, "gaps_cleared": completed, "rise_m": ground,
               "spring_work_j": spring_work, "mean_error_m": sum(errors) / len(errors)}
    scene = movie.finish(terminal_contact) if movie else None
    return score, metrics, scene
