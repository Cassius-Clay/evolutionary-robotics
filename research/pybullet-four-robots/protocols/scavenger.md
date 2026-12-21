# Scavenger in PyBullet

## Question and prediction

Will the collector evolve a gripper and steering policy that return all four discs before the deadline under rigid-body drive and payload forces? The prediction is that selection will improve the median training score over the initial champions. A complete retrieval earns four deliveries within 11 seconds on one 62 model-joule battery. Assess transfer without further adaptation on the two fixed alternate arenas.

## Fixed design and task

Use the shared evolution budget and seed plan. The same eight normalized genes specify hub radius, finger length, open gap, docking range, cruise speed, steering gain, braking gain and jaw speed as in the original Scavenger. Case 0 is the search arena. Case 1 moves the four discs while keeping their radii. Case 2 changes both layout and radii. Disc radii in metres are 0.087, 0.113, 0.127, 0.144 in cases 0 and 1 and 0.101, 0.123, 0.145, 0.163 in case 2. A delivery requires the entire disc inside the 0.54 m nest. The controller locks onto the nearest available disc, uses its sensed range and bearing to dock, closes the jaws, returns to the nest, then reopens.

## Physical model

PyBullet DIRECT integrates a cylindrical chassis at 96 Hz. Planar motion uses zero gravity and a horizontal drive force, yaw torque and lateral tire force. The two wheel-speed errors drive the force and torque after acceleration limiting. Lateral traction damps slip up to 14 m/s². Body dimensions alter mass, effective yaw inertia and turning response. The worker reuses its connection and resets the world, solver and collision objects for every trial.

The docking test requires three consecutive control steps inside the original proximity and speed windows. The disc must clear the tips laterally and fit between the root and end of the fingers on each step, with a 3 mm safety allowance on each boundary. This specified fit tolerance and persistence reduce sensitivity to a single threshold crossing. A valid attempt activates a 71 g dynamic payload. Two prescribed sliding jaw colliders close on its circular cross-section in Bullet. At closure a fixed constraint with a 15 N force setting carries the load to the nest. The cargo position for scoring comes from the physics engine. The wheel-speed cap drops to 82% while hauling. A miss triggers re-opening and a retry. The battery model charges for elapsed time, squared wheel speeds and jaw motion.

The planar approximation uses a sphere for the disc's circular contact section and tall box colliders for the closing bars. Wheel and gripper details in the replay visualize the drive and jaw commands. The unselected discs and delivered cargo remain stationary. Free-body collisions during misses, terrain roughness, sensor noise and frictional slip from the closed grasp are outside this model. The latch secures cargo after a geometry-qualified pickup. The assay therefore tests geometric fit and loaded travel under a supplied control architecture. The force-driven steering, three-step capture gate and payload dynamics all differ from the earlier kinematic run.

## Score and checks

Score one point per deposited disc. During approach the shaping terms are 0.24 / (1 + docking error) and 0.22 / (1 + 9 × summed docking, aperture and axial errors), in metres. During haul the term is 0.52 + 0.46 × fractional reduction in distance to the nest center, floored at 0.52. Retain the best partial progress since the previous delivery. Completion replaces partial progress with 0.75 times the remaining time fraction plus 0.25 times the remaining battery fraction. Preserve deliveries, pickups, elapsed seconds, modeled energy and success separately.

Before production, 100 independent training genomes from NumPy seed 81302 took about 5.8 ms each after startup on this Mac. Their outcomes spanned zero to four deliveries. All 100 shuffled replays with recording matched the unrecorded scores and metrics exactly. The best calibration design repeated every recorded frame after a different candidate on each course, and the training contact probe observed eight jaw contacts across its four pickups. Calibration genomes are excluded from the production search.
