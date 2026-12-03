"""Sampling-based traversability MPC for WayFASTER prediction maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class MPCConfig:
    """Tuning values for the local sampling-based MPC controller."""

    dt: float = 0.1
    horizon: int = 15
    num_samples: int = 512
    max_linear_velocity: float = 0.5
    max_angular_velocity: float = 1.0
    linear_velocity_std: float = 0.15
    angular_velocity_std: float = 0.35
    state_weight: Tuple[float, float, float] = (4.0, 4.0, 0.5)
    control_weight: Tuple[float, float] = (0.05, 0.05)
    terminal_weight: Tuple[float, float, float] = (8.0, 8.0, 1.0)
    mu_weight: float = 2.0
    nu_weight: float = 1.0
    out_of_bounds_cost: float = 100.0
    random_seed: int = 0

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")
        if self.horizon < 1:
            raise ValueError("horizon must be at least 1")
        if self.num_samples < 1:
            raise ValueError("num_samples must be at least 1")
        if self.max_linear_velocity <= 0.0:
            raise ValueError("max_linear_velocity must be positive")
        if self.max_angular_velocity <= 0.0:
            raise ValueError("max_angular_velocity must be positive")
        if any(weight < 0.0 for weight in self.state_weight):
            raise ValueError("state_weight values must be non-negative")
        if any(weight < 0.0 for weight in self.control_weight):
            raise ValueError("control_weight values must be non-negative")
        if any(weight < 0.0 for weight in self.terminal_weight):
            raise ValueError("terminal_weight values must be non-negative")
        if self.mu_weight < 0.0 or self.nu_weight < 0.0:
            raise ValueError("traversability weights must be non-negative")


@dataclass(frozen=True)
class ControlCommand:
    """The receding-horizon command and diagnostics for one control tick."""

    linear_velocity: float
    angular_velocity: float
    cost: float
    predicted_states: np.ndarray
    predicted_controls: np.ndarray


class TraversabilityMPC:
    """Choose local velocity commands using a WayFASTER traversability map.

    The map and reference trajectory are expressed in the current robot frame.
    Map rows follow the WayFASTER convention used by ``path_to_map``: increasing
    forward x moves toward smaller row indices and increasing left/right y moves
    toward smaller column indices. The controller applies the first command and
    should be called again after the next prediction.
    """

    def __init__(
        self,
        config: Optional[MPCConfig] = None,
        x_bounds: Tuple[float, float] = (-2.0, 8.0),
        y_bounds: Tuple[float, float] = (-5.0, 5.0),
        resolution: Tuple[float, float] = (0.1, 0.1),
    ) -> None:
        self.config = config or MPCConfig()
        self.x_bounds = self._validate_bounds(x_bounds, "x_bounds")
        self.y_bounds = self._validate_bounds(y_bounds, "y_bounds")
        self.resolution = self._validate_resolution(resolution)
        self._random = np.random.default_rng(self.config.random_seed)
        self._warm_start: Optional[np.ndarray] = None

    @staticmethod
    def _validate_bounds(
        bounds: Tuple[float, float], name: str
    ) -> Tuple[float, float]:
        if len(bounds) != 2 or bounds[1] <= bounds[0]:
            raise ValueError(f"{name} must be an increasing pair")
        return float(bounds[0]), float(bounds[1])

    @staticmethod
    def _validate_resolution(
        resolution: Tuple[float, float]
    ) -> Tuple[float, float]:
        if len(resolution) != 2 or any(value <= 0.0 for value in resolution):
            raise ValueError("resolution must contain two positive values")
        return float(resolution[0]), float(resolution[1])

    @staticmethod
    def _wrap_angle(angle: np.ndarray) -> np.ndarray:
        return (angle + np.pi) % (2.0 * np.pi) - np.pi

    def reset(self) -> None:
        """Clear the previous plan, for example when starting a new episode."""

        self._warm_start = None

    def sample_traversability(
        self, traversability_map: np.ndarray, positions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Bilinearly sample ``mu`` and ``nu`` at local ``x, y`` positions.

        Returns:
            values: An array with shape ``(N, 2)`` containing ``mu`` and ``nu``.
            valid: A boolean array marking positions inside the map grid.
        """

        map_array = np.asarray(traversability_map, dtype=np.float64)
        position_array = np.asarray(positions, dtype=np.float64)
        if map_array.ndim != 3 or map_array.shape[0] != 2:
            raise ValueError("traversability_map must have shape (2, X, Y)")
        if position_array.ndim != 2 or position_array.shape[1] < 2:
            raise ValueError("positions must have shape (N, >=2)")

        map_height, map_width = map_array.shape[1:]
        row = (self.x_bounds[1] - position_array[:, 0]) / self.resolution[0]
        column = (self.y_bounds[1] - position_array[:, 1]) / self.resolution[1]
        valid = (
            (row >= 0.0)
            & (row <= map_height - 1)
            & (column >= 0.0)
            & (column <= map_width - 1)
        )

        row = np.clip(row, 0.0, map_height - 1.0)
        column = np.clip(column, 0.0, map_width - 1.0)
        row_low = np.floor(row).astype(np.int64)
        column_low = np.floor(column).astype(np.int64)
        row_high = np.minimum(row_low + 1, map_height - 1)
        column_high = np.minimum(column_low + 1, map_width - 1)
        row_fraction = row - row_low
        column_fraction = column - column_low

        top_left = map_array[:, row_low, column_low].T
        top_right = map_array[:, row_low, column_high].T
        bottom_left = map_array[:, row_high, column_low].T
        bottom_right = map_array[:, row_high, column_high].T
        values = (
            top_left * (1.0 - row_fraction[:, None]) * (1.0 - column_fraction[:, None])
            + top_right * (1.0 - row_fraction[:, None]) * column_fraction[:, None]
            + bottom_left * row_fraction[:, None] * (1.0 - column_fraction[:, None])
            + bottom_right * row_fraction[:, None] * column_fraction[:, None]
        )
        return np.clip(values, 0.0, 1.0), valid

    def _derive_reference_controls(
        self, reference_states: np.ndarray
    ) -> np.ndarray:
        """Estimate reference ``v, omega`` from a local reference state path."""

        controls = np.zeros((self.config.horizon, 2), dtype=np.float64)
        state_count = min(len(reference_states) - 1, self.config.horizon)
        if state_count <= 0:
            return controls

        position_delta = reference_states[1 : state_count + 1, :2] - reference_states[:state_count, :2]
        heading = reference_states[:state_count, 2]
        controls[:state_count, 0] = (
            position_delta[:, 0] * np.cos(heading)
            + position_delta[:, 1] * np.sin(heading)
        ) / self.config.dt
        controls[:state_count, 1] = self._wrap_angle(
            reference_states[1 : state_count + 1, 2] - heading
        ) / self.config.dt
        return self._clip_controls(controls)

    def _clip_controls(self, controls: np.ndarray) -> np.ndarray:
        clipped = np.array(controls, dtype=np.float64, copy=True)
        clipped[..., 0] = np.clip(
            clipped[..., 0],
            -self.config.max_linear_velocity,
            self.config.max_linear_velocity,
        )
        clipped[..., 1] = np.clip(
            clipped[..., 1],
            -self.config.max_angular_velocity,
            self.config.max_angular_velocity,
        )
        return clipped

    def _initial_plan(
        self,
        reference_controls: np.ndarray,
    ) -> np.ndarray:
        if self._warm_start is None:
            return reference_controls.copy()
        return np.vstack((self._warm_start[1:], self._warm_start[-1:]))

    def _sample_control_sequences(self, nominal: np.ndarray) -> np.ndarray:
        samples = np.empty(
            (self.config.num_samples, self.config.horizon, 2), dtype=np.float64
        )
        samples[0] = nominal
        if self.config.num_samples > 1:
            noise = self._random.normal(
                loc=0.0,
                scale=(
                    self.config.linear_velocity_std,
                    self.config.angular_velocity_std,
                ),
                size=(self.config.num_samples - 1, self.config.horizon, 2),
            )
            samples[1:] = nominal + noise
        return self._clip_controls(samples)

    def _rollout(
        self,
        initial_state: np.ndarray,
        controls: np.ndarray,
        traversability_map: np.ndarray,
        reference_states: np.ndarray,
        reference_controls: np.ndarray,
    ) -> Tuple[float, np.ndarray]:
        states = np.empty((self.config.horizon + 1, 3), dtype=np.float64)
        states[0] = initial_state
        total_cost = 0.0
        state_weights = np.asarray(self.config.state_weight)
        control_weights = np.asarray(self.config.control_weight)
        terminal_weights = np.asarray(self.config.terminal_weight)

        for step in range(self.config.horizon):
            parameter_values, valid = self.sample_traversability(
                traversability_map, states[step : step + 1, :2]
            )
            mu, nu = parameter_values[0]
            velocity, angular_velocity = controls[step]
            states[step + 1, 0] = states[step, 0] + mu * np.cos(states[step, 2]) * velocity * self.config.dt
            states[step + 1, 1] = states[step, 1] + mu * np.sin(states[step, 2]) * velocity * self.config.dt
            states[step + 1, 2] = states[step, 2] + nu * angular_velocity * self.config.dt

            reference_index = min(step + 1, len(reference_states) - 1)
            state_error = states[step + 1] - reference_states[reference_index, :3]
            state_error[2] = self._wrap_angle(state_error[2])
            control_error = controls[step] - reference_controls[step]
            total_cost += np.sum(state_weights * state_error * state_error)
            total_cost += np.sum(control_weights * control_error * control_error)
            total_cost += self.config.mu_weight * (1.0 - mu)
            total_cost += self.config.nu_weight * (1.0 - nu)
            if not valid[0]:
                total_cost += self.config.out_of_bounds_cost

        terminal_index = min(self.config.horizon, len(reference_states) - 1)
        terminal_error = states[-1] - reference_states[terminal_index, :3]
        terminal_error[2] = self._wrap_angle(terminal_error[2])
        total_cost += np.sum(terminal_weights * terminal_error * terminal_error)
        return float(total_cost), states

    def select_action(
        self,
        traversability_map: np.ndarray,
        current_state: np.ndarray,
        reference_states: np.ndarray,
        reference_controls: Optional[np.ndarray] = None,
    ) -> ControlCommand:
        """Select the first command of the lowest-cost sampled control plan.

        Args:
            traversability_map: WayFASTER output with shape ``(2, X, Y)``.
            current_state: Local state ``[x, y, theta]``; usually ``[0, 0, 0]``.
            reference_states: Local reference path with at least one state.
                Supplying ``horizon + 1`` states is recommended.
            reference_controls: Optional reference ``[v, omega]`` sequence.
                When omitted, controls are estimated from ``reference_states``.
        """

        state = np.asarray(current_state, dtype=np.float64)
        references = np.asarray(reference_states, dtype=np.float64)
        if state.shape != (3,):
            raise ValueError("current_state must have shape (3,)")
        if references.ndim != 2 or references.shape[1] < 3 or len(references) < 1:
            raise ValueError("reference_states must have shape (N, >=3)")

        if reference_controls is None:
            nominal_controls = self._derive_reference_controls(references)
        else:
            nominal_controls = np.asarray(reference_controls, dtype=np.float64)
            if nominal_controls.ndim != 2 or nominal_controls.shape[1] != 2:
                raise ValueError("reference_controls must have shape (N, 2)")
            if len(nominal_controls) < self.config.horizon:
                padding = np.repeat(
                    nominal_controls[-1:],
                    self.config.horizon - len(nominal_controls),
                    axis=0,
                ) if len(nominal_controls) else np.zeros((self.config.horizon, 2))
                nominal_controls = np.vstack((nominal_controls, padding))
            nominal_controls = self._clip_controls(nominal_controls[: self.config.horizon])

        nominal_plan = self._initial_plan(nominal_controls)
        control_sequences = self._sample_control_sequences(nominal_plan)

        best_cost = np.inf
        best_states: Optional[np.ndarray] = None
        best_controls: Optional[np.ndarray] = None
        for controls in control_sequences:
            cost, states = self._rollout(
                state,
                controls,
                traversability_map,
                references,
                nominal_controls,
            )
            if cost < best_cost:
                best_cost = cost
                best_states = states
                best_controls = controls.copy()

        if best_states is None or best_controls is None:
            raise RuntimeError("MPC failed to evaluate a control sequence")

        self._warm_start = best_controls
        return ControlCommand(
            linear_velocity=float(best_controls[0, 0]),
            angular_velocity=float(best_controls[0, 1]),
            cost=float(best_cost),
            predicted_states=best_states,
            predicted_controls=best_controls,
        )
