# WayFASTER Controller

The paper's controller treats the predicted `mu` and `nu` maps as spatially
varying parameters of the robot dynamics. At each control tick it samples
bounded linear/angular velocity sequences, rolls them forward with

```text
x_next     = x + mu(x, y) * cos(theta) * v * dt
y_next     = y + mu(x, y) * sin(theta) * v * dt
theta_next = theta + nu(x, y) * omega * dt
```

The lowest-cost sequence is selected using reference-state error, reference
control error, low-traversability penalties, and a terminal-state penalty. Only
the first command is returned; the controller must be called again after the
next sensor/model update.

## Core implementation

The reusable controller is in
`wayfaster/control/traversability_mpc.py`:

```python
import numpy as np

from wayfaster.control.traversability_mpc import MPCConfig, TraversabilityMPC

controller = TraversabilityMPC(MPCConfig(horizon=15, num_samples=512))
trav_map = np.load("trav_map_000000.npz")["trav"]

# These states are in the current robot frame. Include horizon + 1 states when
# possible. The first state is normally [0, 0, 0].
reference_states = np.zeros((16, 3), dtype=np.float64)
reference_states[:, 0] = np.arange(16) * 0.04

command = controller.select_action(
    traversability_map=trav_map,
    current_state=np.zeros(3),
    reference_states=reference_states,
)

print(command.linear_velocity, command.angular_velocity)
```

The map bounds and indexing match the current WayFASTER configuration:
`x=[-2, 8]`, `y=[-5, 5]`, and `0.1 m` resolution. The reference path and
predicted map must use the same local robot-frame convention.

## Checkpoint relationship

The controller does not load a checkpoint. It consumes one `(2, X, Y)` map.
For live operation, a separate inference component must:

1. Load the trained WayFASTER checkpoint with the matching
   `configs/temporal_model.yaml` architecture.
2. Build the six-frame RGB-D input and camera geometry tensors.
3. Run the model to produce the `mu`/`nu` map.
4. Pass that map and a local reference path to `TraversabilityMPC`.
5. Publish the returned command to the robot.

If precomputed maps are used for an offline test, no checkpoint is needed at
controller runtime. A real deployment does need the checkpoint because it is
what converts live camera observations into the map consumed by the
controller.

This module is intentionally ROS-independent. A ROS node still needs to bind
camera/depth/intrinsics/extrinsics, localization, reference-path, and
`cmd_vel` topics for the target robot.
