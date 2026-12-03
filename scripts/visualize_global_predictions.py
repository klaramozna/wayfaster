#!/usr/bin/env python3
"""Stitch local WayFASTER maps into world-frame traversability mosaics."""

import argparse
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import binary_dilation


X_BOUNDS = (-2.0, 8.0)
Y_BOUNDS = (-5.0, 5.0)
LOCAL_RESOLUTION = 0.1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stitch inference maps using the saved world-frame poses."
    )
    parser.add_argument("input_dir", type=Path, help="Directory with trav_map_*.npz files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory; defaults to input_dir/global_png.",
    )
    parser.add_argument(
        "--resolution",
        type=float,
        default=LOCAL_RESOLUTION,
        help="Global mosaic cell size in meters.",
    )
    parser.add_argument(
        "--visited-radius-m",
        type=float,
        default=0.25,
        help="Half-width of the highlighted robot-travel corridor.",
    )
    return parser.parse_args()


def load_sequences(input_dir: Path) -> dict[int, list[dict]]:
    sequences: dict[int, list[dict]] = defaultdict(list)
    files = sorted(input_dir.glob("trav_map_*.npz"))
    if not files:
        raise ValueError("No trav_map_*.npz files found in {}".format(input_dir))

    for path in files:
        with np.load(path) as data:
            if "pose" not in data or "sequence_id" not in data:
                raise ValueError(
                    "{} lacks pose metadata; rerun scripts/infer.py to create maps "
                    "with world poses.".format(path)
                )
            trav = np.asarray(data["trav"], dtype=np.float32)
            pose = np.asarray(data["pose"], dtype=np.float64)
            sequence_id = int(np.asarray(data["sequence_id"]).item())

        if trav.ndim != 3 or trav.shape[0] < 2:
            raise ValueError("Expected trav shape (2, X, Y) in {}".format(path))
        if pose.shape != (3,) or not np.all(np.isfinite(pose)):
            raise ValueError("Expected finite pose [world_x, world_y, yaw] in {}".format(path))
        sequences[sequence_id].append({"path": path, "trav": trav[:2], "pose": pose})

    return sequences


def local_cell_centers(map_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    x_count, y_count = map_shape
    local_x = X_BOUNDS[1] - (np.arange(x_count) + 0.5) * (
        (X_BOUNDS[1] - X_BOUNDS[0]) / x_count
    )
    local_y = Y_BOUNDS[1] - (np.arange(y_count) + 0.5) * (
        (Y_BOUNDS[1] - Y_BOUNDS[0]) / y_count
    )
    return np.meshgrid(local_x, local_y, indexing="ij")


def world_cell_centers(
    pose: np.ndarray, local_x: np.ndarray, local_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    world_x = pose[0] + np.cos(pose[2]) * local_x - np.sin(pose[2]) * local_y
    world_y = pose[1] + np.sin(pose[2]) * local_x + np.cos(pose[2]) * local_y
    return world_x, world_y


def make_mosaic(
    samples: list[dict], resolution: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if resolution <= 0.0:
        raise ValueError("resolution must be positive")

    map_shape = samples[0]["trav"].shape[1:]
    local_x, local_y = local_cell_centers(map_shape)
    world_positions = [
        world_cell_centers(sample["pose"], local_x, local_y)
        for sample in samples
    ]
    min_x = min(float(np.min(position[0])) for position in world_positions)
    max_x = max(float(np.max(position[0])) for position in world_positions)
    min_y = min(float(np.min(position[1])) for position in world_positions)
    max_y = max(float(np.max(position[1])) for position in world_positions)

    grid_min_x = (
        np.floor((min_x - resolution / 2.0) / resolution + 1e-9) * resolution
        + resolution / 2.0
    )
    grid_min_y = (
        np.floor((min_y - resolution / 2.0) / resolution + 1e-9) * resolution
        + resolution / 2.0
    )
    grid_width = int(np.ceil((max_x - grid_min_x) / resolution - 1e-9)) + 1
    grid_height = int(np.ceil((max_y - grid_min_y) / resolution - 1e-9)) + 1
    sums = np.zeros((2, grid_height, grid_width), dtype=np.float64)
    counts = np.zeros((grid_height, grid_width), dtype=np.uint32)

    for sample, (world_x, world_y) in zip(samples, world_positions):
        grid_x = np.rint((world_x - grid_min_x) / resolution).astype(np.int64)
        grid_y = np.rint((world_y - grid_min_y) / resolution).astype(np.int64)
        valid = (
            (grid_x >= 0)
            & (grid_x < grid_width)
            & (grid_y >= 0)
            & (grid_y < grid_height)
        )
        flat_x = grid_x[valid]
        flat_y = grid_y[valid]
        np.add.at(counts, (flat_y, flat_x), 1)
        for channel in range(2):
            np.add.at(sums[channel], (flat_y, flat_x), sample["trav"][channel][valid])

    coverage = counts > 0
    mean_map = np.zeros_like(sums, dtype=np.float32)
    for channel in range(2):
        np.divide(sums[channel], counts, out=mean_map[channel], where=coverage)

    poses = np.stack([sample["pose"] for sample in samples])
    extent = (
        grid_min_x - resolution / 2.0,
        grid_min_x + (grid_width - 0.5) * resolution,
        grid_min_y - resolution / 2.0,
        grid_min_y + (grid_height - 0.5) * resolution,
    )
    return mean_map, counts, coverage, poses, np.asarray(extent)


def make_path_mask(
    poses: np.ndarray, shape: tuple[int, int], extent: np.ndarray, resolution: float
) -> np.ndarray:
    x_min, _, y_min, _ = extent
    height, width = shape
    path_mask = np.zeros(shape, dtype=bool)

    for start, end in zip(poses[:-1, :2], poses[1:, :2]):
        distance = float(np.linalg.norm(end - start))
        steps = max(1, int(np.ceil(distance / (resolution * 0.5))))
        fractions = np.linspace(0.0, 1.0, steps + 1)
        points = start[None, :] + fractions[:, None] * (end - start)[None, :]
        grid_x = np.rint((points[:, 0] - x_min) / resolution).astype(np.int64)
        grid_y = np.rint((points[:, 1] - y_min) / resolution).astype(np.int64)
        valid = (
            (grid_x >= 0)
            & (grid_x < width)
            & (grid_y >= 0)
            & (grid_y < height)
        )
        path_mask[grid_y[valid], grid_x[valid]] = True

    if len(poses) == 1:
        grid_x = int(np.rint((poses[0, 0] - x_min) / resolution))
        grid_y = int(np.rint((poses[0, 1] - y_min) / resolution))
        if 0 <= grid_x < width and 0 <= grid_y < height:
            path_mask[grid_y, grid_x] = True
    return path_mask


def make_coverage_masks(
    poses: np.ndarray,
    coverage: np.ndarray,
    extent: np.ndarray,
    resolution: float,
    visited_radius_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    if visited_radius_m < 0.0:
        raise ValueError("visited_radius_m must be non-negative")
    radius_cells = int(np.ceil(visited_radius_m / resolution))
    yy, xx = np.ogrid[-radius_cells : radius_cells + 1, -radius_cells : radius_cells + 1]
    footprint = (xx * xx + yy * yy) <= radius_cells * radius_cells
    path_mask = make_path_mask(poses, coverage.shape, extent, resolution)
    visited = binary_dilation(path_mask, structure=footprint) & coverage
    return visited, coverage & ~visited


def render_sequence(
    sequence_id: int,
    samples: list[dict],
    output_path: Path,
    resolution: float,
    visited_radius_m: float,
) -> None:
    mean_map, _, coverage, poses, extent = make_mosaic(samples, resolution)
    visited, unvisited = make_coverage_masks(
        poses, coverage, extent, resolution, visited_radius_m
    )

    overlay = np.zeros((*coverage.shape, 4), dtype=np.float32)
    overlay[visited] = (0.10, 0.85, 0.82, 0.28)
    overlay[unvisited] = (1.00, 0.48, 0.05, 0.48)

    figure, axes = plt.subplots(1, 2, figsize=(15, 8), constrained_layout=True)
    legend = [
        Patch(facecolor="#ff7a0a", alpha=0.75, label="Predicted, not physically visited"),
        Patch(facecolor="#19d9d2", alpha=0.7, label="Robot travel corridor"),
        Patch(facecolor="#3b3f46", label="No prediction coverage"),
        Line2D([0], [0], color="#19d9d2", linewidth=2, label="Recorded robot path"),
    ]

    for channel, title in enumerate(("mu: linear traction", "nu: angular traction")):
        axes[channel].set_facecolor("#3b3f46")
        displayed_map = np.ma.masked_where(~coverage, mean_map[channel])
        image = axes[channel].imshow(
            displayed_map,
            origin="lower",
            extent=extent,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
            aspect="equal",
        )
        axes[channel].imshow(
            overlay,
            origin="lower",
            extent=extent,
            interpolation="nearest",
            aspect="equal",
        )
        axes[channel].plot(poses[:, 0], poses[:, 1], color="#19d9d2", linewidth=1.2)
        axes[channel].scatter(
            [poses[0, 0]], [poses[0, 1]], color="#5df27a", edgecolor="black", s=55, zorder=4
        )
        axes[channel].scatter(
            [poses[-1, 0]], [poses[-1, 1]], color="#ff4040", edgecolor="black", s=55, zorder=4
        )
        axes[channel].set_title(title)
        axes[channel].set_xlabel("World x (m)")
        axes[channel].set_ylabel("World y (m)")
        figure.colorbar(image, ax=axes[channel], fraction=0.046, pad=0.04, label="Prediction [0, 1]")
        axes[channel].legend(handles=legend, loc="upper right", fontsize=8, framealpha=0.9)

    figure.suptitle(
        "Sequence {} | {} predicted cells | visited corridor {:.2f} m".format(
            sequence_id, int(np.count_nonzero(coverage)), visited_radius_m
        )
    )
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.visited_radius_m < 0.0:
        raise SystemExit("--visited-radius-m must be non-negative")
    output_dir = args.output_dir or args.input_dir / "global_png"
    output_dir.mkdir(parents=True, exist_ok=True)

    sequences = load_sequences(args.input_dir)
    for sequence_id, samples in sorted(sequences.items()):
        output_path = output_dir / "sequence_{:03d}.png".format(sequence_id)
        render_sequence(
            sequence_id,
            samples,
            output_path,
            args.resolution,
            args.visited_radius_m,
        )
        print("Saved {}".format(output_path))


if __name__ == "__main__":
    main()
