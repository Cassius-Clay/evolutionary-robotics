# Amphibian | A paddle walker in PyBullet

## Prediction and test

A single set of limbs must support the hull on land and propel it through water. We predict selection will improve the best training score over the founder population in at least four of the five runs. Compare against uniform search at the same number of evaluations using the common study protocol. For transfer, test each frozen training winner on the slick bank and the opposing current. Report the two outcomes separately and count winners completing both.

## Course, budget and scoring

The robot starts from rest. Its hull center must travel from x = 0 to 4.55 m within 8 seconds. The shoreline starts at 2.25 m. The bed drops 0.95 m across the next 0.84 m. A successful trial ends on the first physics step across the finish. A run ends early if the hull tilts past an up-axis cosine of 0.4, its center sinks below −0.38 m, or off-plane rotation exceeds about 1.15 degrees. These guards keep the sagittal force model within its scope. An unmet crossing or finish time is recorded as −1.

The score is final horizontal position capped at 4.55 m, plus 0.40 per second left at a successful finish, minus 0.002 per estimated joule. Work includes the absolute power of foot and paddle loads against commanded strokes, including vertical ankle motion, plus an inertial swing cost. The same eleven normalized genes govern limb count, total link length, blade length, swing amplitude, land and swim frequencies, two phase lags, blade phase, blade opening and foot lift.

| Trial | Surface friction | Water current | Hull drag coefficient |
|---|---:|---:|---:|
| Training | 0.85 | 0 m/s | 4.00 kg/m |
| Slick bank | 0.55 | 0 m/s | 4.00 kg/m |
| Opposing flow | 0.85 | −0.12 m/s | 4.65 kg/m |

## What the simulator resolves

PyBullet DIRECT integrates the free rigid hull under gravity at 120 Hz and handles hull collisions with three rigid terrain boxes. A fresh dynamic hull is created for every trial, with the dimensions and mass set from the genes. Hull surge, heave and pitch arise from the applied forces and moments. A distributed six-cell buoyancy model assumes a sealed fraction of 22% of the box volume. It estimates displacement, vertical damping and restoring torque. Immersion blends the two oscillator settings. Blade-normal quadratic fluid resistance, with a torque-speed cap, supplies a stroke-dependent reaction. The hull also experiences quadratic horizontal water drag. The slick-bank case changes ankle friction. The opposing-flow case changes both current and drag.

The limbs follow commanded paths. Compliant normal reactions and slip-limited friction act at the ankles. The renderer uses inverse kinematics for the knee and a ground-clearance limit at the folding blade. The hull incorporates the legs’ mass. Each leg is a prescribed mechanism with external contact loads. Individual leg inertias are approximated. The water forces are explicit approximations without a fluid solver, waves, spray or wake interaction. The comparative work estimate omits battery losses. The camera samples the simulated hull pose and corresponding limb geometry at 24 Hz plus the terminal pose.
