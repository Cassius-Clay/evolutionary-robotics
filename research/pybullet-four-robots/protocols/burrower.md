# Burrower in PyBullet

## Prediction and experiment

A phased traveling wave can move the tail through two constrictions by alternating the grip of pressure sleeves while the links telescope. Selection should improve rear clearance or reduce crossing time across generations. The common protocol sets the population, generation limit and seed for each run. Two additional tunnel profiles test the frozen finalists. Success on both is the transfer criterion.

## Fixed design space

The same nine genes as in the earlier guided crawler specify 4–8 modules, their rest spacing (0.315–0.431 m), uninflated radius (0.054–0.122 m), inflation excursion (0.045–0.139 m), link half-stroke (0.026–0.145 m), pulse frequency (0.54–2.28 Hz), lag per module (−180° to +180°), relative phase between inflation and telescoping, and starting phase (0°–360°). Reported sleeve radius is the free maximum. Reported stroke is peak to peak. The implementation imports the original gene decoding, tunnel geometry and nearest-wall calculation. All simulated joint positions and speeds come from PyBullet.

| Profile | First throat | Second throat |
|---|---|---|
| Training | 0.228 m high from x = 0.49 to 0.80 m | 0.252 m high from x = 1.93 to 2.18 m |
| Shift A | 0.240 m high from x = 0.43 to 0.59 m | 0.222 m high from x = 1.82 to 2.24 m |
| Shift B | 0.210 m high from x = 0.65 to 0.95 m | 0.264 m high from x = 2.12 to 2.27 m |

## Dynamics and scoring

A stationary rail supports each 0.16 kg module through an independent prismatic joint along X. The nose starts at x = 0 with every joint at rest. The controller ramps over 0.32 s. Adjacent modules transmit equal and opposite spring-damper loads capped at 14 N, plus compliant bumper forces if the sleeves compress together. Inflated sleeves meet the piecewise-linear tunnel walls through an analytical contact law. Each wall acts as a 270 N/m unilateral spring with a relief cap of 13 N. Opposing wall loads supply axial reactions on tapers. A zero-speed PyBullet motor at each joint supplies static or sliding friction with a force limit of 0.22 N plus the axial projection of 0.8 times both wall loads. Guide drag is 1.7 N per m/s.

PyBullet DIRECT integrates the generalized forces and solves the friction constraints at 240 Hz with six solver iterations and zero warm-start factor. In each isolated worker the same rail is reused, rebuilding the links when module count changes. Each trial resets all joint positions and velocities and updates force limits and actuator loads every step. Episode recording samples the simulated state every tenth step plus the exact terminal pose. The visible discs show compressed sleeve size. An accent color marks contact pressure. The gold hub identifies the nose. The finish markers show the scoring plane.

The rear module center must reach x = 2.44 m within 9 s. Score equals terminal rear position capped at 2.44 m plus 0.55 m per second remaining. Shorter bodies start with their tails nearer the finish, giving compactness an explicit advantage. The travel metric separately measures the change in mean module position.

## Calibration and limitations

A development set of 52 random genomes from seed 60127 took 21.66 ms per trial on average after warm-up on the test Mac. Its best rear coordinate was 1.857 m and none crossed. A separate engineering control with a 90° traveling wave (normalized genes 0.10, 0.50, 0.25, 0.85, 0.85, 0.95, 0.75, 0, 0) crossed in 6.621 s. The synchronized all-0.50 control had under 10⁻¹⁴ m of mean motion. These development controls are separate from the production initialization. Seven recorded replays interleaved across module counts and a replay of the crossing control reproduced scores and metrics exactly on the development host.

Motion is axially constrained. Gravity loads are borne by the rail. The changing-radius sleeves and telescoping tubes are drawn from joint positions using the constitutive contact and actuator model. Rigid impacts with a Bullet tunnel mesh, lateral steering, soil deformation, supply pressure dynamics and energy limits are outside the model. The earlier version integrated its own slip rule at 288 Hz, so absolute scores may differ under the PyBullet solver.
