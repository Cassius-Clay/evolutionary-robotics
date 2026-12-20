"""A differentiable two-dimensional mass–spring simulator and its discrete adjoint."""

from dataclasses import dataclass
from math import cos, exp, sin, sqrt, tanh, tau

from numba import njit
import numpy as np


DT = 0.004
GRAVITY = 9.81
VELOCITY_DECAY = exp(-0.36 * DT)
NODE_RADIUS = 0.08
FLOOR_STIFFNESS = 1050.0
CONTACT_SMOOTHING = 0.006
FRICTION_SPEED = 0.24
SENSOR_WIDTH = 0.065
ACTUATION = 0.21
CONTROL_PENALTY = 0.004


@dataclass(frozen=True)
class Body:
    position: np.ndarray
    edges: np.ndarray
    rest_length: np.ndarray
    stiffness: float
    sensor_nodes: tuple[int, int]


def make_body(name):
    box = [(-.42, .17), (.42, .17), (-.42, .72), (.42, .72)]
    frame = [(0, 1), (0, 2), (1, 3), (2, 3)]
    if name == "free_fall":
        points, edges, sensors = [(0, 1.5)], [], (0, 0)
    elif name == "single_spring":
        points, edges, sensors = [(-.42, .18), (.42, .62)], [(0, 1)], (0, 1)
    elif name == "box":
        points, edges, sensors = box, frame, (0, 1)
    elif name == "braced_box":
        points, edges, sensors = box, frame + [(0, 3), (1, 2)], (0, 1)
    elif name == "worm":
        points = [(x, y) for x in (-.9, -.3, .3, .9) for y in (.16, .49)]
        edges = [(2 * i, 2 * i + 1) for i in range(4)]
        for i in range(0, 6, 2):
            edges.extend([(i, i + 2), (i + 1, i + 3), (i, i + 3), (i + 1, i + 2)])
        sensors = (0, 6)
    else:
        raise ValueError(f"Unknown body {name}.")
    position = np.array(points, dtype=float)
    springs = np.array(edges, dtype=np.int64).reshape(-1, 2)
    lengths = np.linalg.norm(position[springs[:, 1]] - position[springs[:, 0]], axis=1)
    return Body(position, springs, lengths, 150.0, sensors)


@njit(cache=True)
def contact(y, vx, floor_stiffness, friction):
    penetration = NODE_RADIUS - y
    soft_length = sqrt(penetration ** 2 + CONTACT_SMOOTHING ** 2)
    normal = 0.5 * floor_stiffness * (penetration + soft_length)
    slip = tanh(vx / FRICTION_SPEED)
    return normal, slip, -0.5 * floor_stiffness * (1.0 + penetration / soft_length)


@njit(cache=True)
def forward(initial, edges, rest, stiffness, coefficients, sensor_nodes, steps, frequency, floor_stiffness, friction, dt):
    position = np.empty((steps + 1, len(initial), 2))
    velocity = np.zeros_like(position)
    activation = np.empty((steps, len(edges)))
    inputs = np.ones((steps, 5))
    decay = exp(-0.36 * dt)
    position[0] = initial
    for step in range(steps):
        previous = position[step]
        force = np.zeros_like(initial)
        angle = tau * step * dt * frequency
        inputs[step, 1] = sin(angle)
        inputs[step, 2] = cos(angle)
        for side in range(2):
            inputs[step, 3 + side] = tanh((NODE_RADIUS + .035 - previous[sensor_nodes[side], 1]) / SENSOR_WIDTH)
        for node in range(len(initial)):
            normal, slip, _ = contact(previous[node, 1], velocity[step, node, 0], floor_stiffness, friction)
            force[node, 0] = -friction * normal * slip
            force[node, 1] = normal - GRAVITY
        for spring in range(len(edges)):
            a, b = edges[spring]
            delta = previous[b] - previous[a]
            length = sqrt(np.dot(delta, delta) + 1e-12)
            value = tanh(np.dot(coefficients[spring], inputs[step]))
            activation[step, spring] = value
            target = rest[spring] * (1.0 + ACTUATION * value)
            pull = stiffness * (1.0 - target / length) * delta
            force[a] += pull
            force[b] -= pull
        velocity[step + 1] = decay * velocity[step] + dt * force
        position[step + 1] = previous + dt * velocity[step + 1]
    return position, velocity, activation, inputs


@njit(cache=True)
def adjoint(position, velocity, activation, inputs, edges, rest, stiffness, coefficients,
            sensor_nodes, floor_stiffness, friction, dt):
    d_weights = np.zeros_like(coefficients)
    d_position = np.zeros_like(position[0])
    d_position[:, 0] = -1.0 / len(d_position)
    d_velocity = np.zeros_like(d_position)
    per_action_penalty = 2 * CONTROL_PENALTY / max(1, activation.size)
    decay = exp(-0.36 * dt)
    for step in range(len(activation) - 1, -1, -1):
        d_next_velocity = d_velocity + dt * d_position
        d_force = dt * d_next_velocity
        d_velocity = decay * d_next_velocity
        for node in range(len(d_position)):
            normal, slip, d_normal = contact(position[step, node, 1], velocity[step, node, 0],
                                             floor_stiffness, friction)
            d_position[node, 1] += d_normal * (d_force[node, 1] - friction * slip * d_force[node, 0])
            d_velocity[node, 0] -= friction * normal * (1.0 - slip ** 2) / FRICTION_SPEED * d_force[node, 0]
        for spring in range(len(edges)):
            a, b = edges[spring]
            delta = position[step, b] - position[step, a]
            length = sqrt(np.dot(delta, delta) + 1e-12)
            value = activation[step, spring]
            target = rest[spring] * (1.0 + ACTUATION * value)
            sensitivity = d_force[a] - d_force[b]
            projected = np.dot(delta, sensitivity)
            d_delta = stiffness * ((1.0 - target / length) * sensitivity + target / length ** 3 * projected * delta)
            d_position[a] -= d_delta
            d_position[b] += d_delta
            d_target = -stiffness * projected / length
            d_command = (d_target * ACTUATION * rest[spring] + per_action_penalty * value) * (1.0 - value ** 2)
            d_weights[spring] += d_command * inputs[step]
            for side in range(2):
                index = 3 + side
                d_position[sensor_nodes[side], 1] -= (
                    d_command * coefficients[spring, index] * (1.0 - inputs[step, index] ** 2) / SENSOR_WIDTH
                )
    return d_weights


def rollout(body, weights, *, steps=620, frequency=2.25, friction=0.65, floor_stiffness=FLOOR_STIFFNESS,
            dt=DT, gradient=False):
    weights = np.ascontiguousarray(weights, dtype=float)
    if weights.shape != (len(body.edges), 5) or not np.isfinite(weights).all():
        raise ValueError("Each spring needs a finite bias, sine, cosine, and two touch weights.")
    if (steps < 1 or dt <= 0 or not np.isfinite((dt, frequency, friction, floor_stiffness)).all()
            or min(frequency, friction, floor_stiffness) < 0):
        raise ValueError("Use positive time steps and finite nonnegative physical parameters.")
    states = forward(body.position, body.edges, body.rest_length, body.stiffness, weights, body.sensor_nodes,
                     steps, frequency, floor_stiffness, friction, dt)
    position, _velocity, activation, _inputs = states
    dx = float(np.mean(position[-1, :, 0] - position[0, :, 0]))
    loss = -dx + CONTROL_PENALTY * (float(np.mean(activation ** 2)) if activation.size else 0.0)
    derivatives = adjoint(*states, body.edges, body.rest_length, body.stiffness, weights, body.sensor_nodes,
                          floor_stiffness, friction, dt) if gradient else None
    return loss, dx, position, activation, derivatives
