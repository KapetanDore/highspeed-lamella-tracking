"""Average tracked snap and sweep repeats and render static figures."""

import argparse
import csv
import re
from dataclasses import dataclass

import common

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse


SESSION = re.compile(r"(CCW|CW)_(snap|sweep)\d+$", re.IGNORECASE)
MOTIONS = ("snap", "sweep")
DIRECTIONS = ("CW", "CCW")
SMOOTH_MS = {"snap": 3.33, "sweep": 33.33}
COLORS = {"CW": "#14677f", "CCW": "#a84c22"}
ARC = np.linspace(0, 1, 50)
METRICS = (
    "tip_angle_deg", "angular_velocity_deg_s", "angular_speed_deg_s",
    "angular_acceleration_deg_s2", "relative_length_pct",
)


@dataclass
class Trial:
    name: str
    time_s: np.ndarray
    crossing_s: float
    shape: np.ndarray
    angle: np.ndarray
    relative_length: np.ndarray


def load_trial(path, tag, motion):
    name = path.name
    with np.load(path / f"{name}_centerlines_{tag}.npz") as data:
        frames = data["frame"]
        time_s = data["t_s"]
        shape = data["xy_mm"]
        relative_length = (data["L_t_mm"] / float(data["L_mm"]) - 1) * 100
        reference = float(data["L_mm"])
        angle = np.degrees(data["theta_rad"][:, -1])

    with (path / f"{name}_frames_{tag}.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not np.array_equal(frames, [int(row["frame"]) for row in rows]):
        raise ValueError(f"{name}: frame numbers differ between CSV and NPZ")
    if len(time_s) < 2 or not np.all(np.isfinite(time_s)) or np.any(np.diff(time_s) <= 0):
        raise ValueError(f"{name}: invalid frame times")
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError(f"{name}: invalid standing reference length")

    qc = np.array([int(row["qc_ok"]) == 1 for row in rows])
    shape[~qc] = np.nan
    angle[~qc] = np.nan
    relative_length[~qc] = np.nan
    height = shape[:, -1, 1] / reference - 0.5
    directed = height if motion == "snap" else -height
    crossing = np.flatnonzero((directed[:-1] < 0) & (directed[1:] >= 0))
    if not len(crossing):
        raise ValueError(f"{name}: no valid consecutive frames bracket the half-height crossing")
    index = crossing[0]
    fraction = -height[index] / (height[index + 1] - height[index])
    crossing_s = time_s[index] + fraction * (time_s[index + 1] - time_s[index])

    # refine2 samples uniformly in fractional arc length. Resample if the point count differs.
    if shape.shape[1] != len(ARC):
        source_arc = np.linspace(0, 1, shape.shape[1])
        shape = np.array([
            [np.interp(ARC, source_arc, frame[:, axis]) for axis in (0, 1)]
            for frame in shape
        ]).transpose(0, 2, 1)
    return Trial(name, time_s - crossing_s, crossing_s, shape, angle, relative_length)


def interpolate(time, values, grid):
    """Interpolate between neighboring frames and preserve missing intervals."""
    right = np.searchsorted(time, grid).clip(1, len(time) - 1)
    left = right - 1
    at_right = np.isclose(grid, time[right], atol=1e-10, rtol=0)
    at_left = np.isclose(grid, time[left], atol=1e-10, rtol=0)
    left[at_right] = right[at_right]
    right[at_left] = left[at_left]
    width = time[right] - time[left]
    weight = np.divide(grid - time[left], width, out=np.zeros_like(grid), where=width > 0)
    weight = weight.reshape((-1,) + (1,) * (values.ndim - 1))
    result = values[left] + weight * (values[right] - values[left])
    result[(grid < time[0] - 1e-10) | (grid > time[-1] + 1e-10)] = np.nan
    return result


def angular_derivatives(time, angle, span_ms):
    """Fit a centered local cubic on native samples, excluding failed frames."""
    dt = np.median(np.diff(time))
    half_frames = max(3, round(span_ms / (2000 * dt)))
    radius = half_frames * dt
    valid = np.isfinite(angle)
    unwrapped = angle.copy()
    unwrapped[valid] = np.degrees(np.unwrap(np.radians(angle[valid])))
    velocity = np.full(len(time), np.nan)
    acceleration = velocity.copy()
    for index in np.flatnonzero(valid):
        center = time[index]
        if center - radius < time[0] - 1e-10 or center + radius > time[-1] + 1e-10:
            continue
        offset = (time - center) / radius
        window = valid & (np.abs(offset) <= 1 + 1e-8)
        if np.count_nonzero(window) < np.ceil(0.75 * (2 * half_frames + 1)):
            continue
        if min(np.count_nonzero(window & (offset < 0)), np.count_nonzero(window & (offset > 0))) < 3:
            continue
        coefficients = np.polynomial.polynomial.polyfit(offset[window], unwrapped[window], 3)
        velocity[index] = coefficients[1] / radius
        acceleration[index] = 2 * coefficients[2] / radius**2
    return velocity, acceleration


def summarize(samples):
    valid = np.isfinite(samples)
    count = valid.sum(axis=0)
    mean = np.divide(np.where(valid, samples, 0).sum(axis=0), count,
                     out=np.full(count.shape, np.nan), where=count > 0)
    squared = np.where(valid, (samples - mean) ** 2, 0).sum(axis=0)
    sd = np.sqrt(np.divide(squared, count - 1, out=np.full(count.shape, np.nan), where=count > 1))
    return mean, sd, count


def collect_groups(source, tag):
    groups = {}
    for directory in sorted(source.iterdir()):
        match = SESSION.search(directory.name)
        if not directory.is_dir() or not match:
            continue
        inputs = [directory / f"{directory.name}_{kind}_{tag}.{extension}"
                  for kind, extension in (("centerlines", "npz"), ("frames", "csv"))]
        if not any(path.is_file() for path in inputs):
            continue
        direction, motion = match[1].upper(), match[2].lower()
        groups.setdefault((motion, direction), []).append(load_trial(directory, tag, motion))
    if not groups:
        raise ValueError(f"No {tag} snap or sweep tracking results in {source}")
    return groups


def average_groups(groups, spans):
    results = {}
    for motion in MOTIONS:
        trials = [trial for (kind, _), group in groups.items() if kind == motion for trial in group]
        if not trials:
            continue
        # A coarsest-native-step grid on the time interval present in both directions.
        step = max(np.median(np.diff(trial.time_s)) for trial in trials)
        first = max(trial.time_s[0] for trial in trials)
        last = min(trial.time_s[-1] for trial in trials)
        grid = step * np.arange(np.ceil(first / step - 1e-8), np.floor(last / step + 1e-8) + 1)
        for direction in DIRECTIONS:
            key = (motion, direction)
            if key not in groups:
                continue
            shapes, metrics = [], []
            for trial in groups[key]:
                velocity, acceleration = angular_derivatives(trial.time_s, trial.angle, spans[motion])
                values = np.column_stack([trial.angle, velocity, acceleration, trial.relative_length])
                angle, omega, alpha, length = interpolate(trial.time_s, values, grid).T
                metrics.append(np.column_stack([angle, omega, np.abs(omega), alpha, length]))
                shapes.append(interpolate(trial.time_s, trial.shape, grid))
            results[key] = grid, np.array(shapes), summarize(np.array(metrics))
    return results


def plot_kinematics(results, groups, spans, title, output):
    fig, axes = plt.subplots(4, 2, figsize=(11, 9.2), sharex="col", layout="constrained")
    fig.suptitle(f"{title} · Tip kinematics and apparent length", fontsize=17, weight="bold")
    for column, motion in enumerate(MOTIONS):
        labels = (
            (0, "Tip angle [°]", 90, 1),
            (2, "Angular speed [10³ °/s]", 0, 1e3) if motion == "snap"
            else (2, "Angular speed [°/s]", 0, 1),
            (3, "Angular acceleration [10⁶ °/s²]", 0, 1e6) if motion == "snap"
            else (3, "Angular acceleration [10³ °/s²]", 0, 1e3),
            (4, "Relative length [%]", 0, 1),
        )
        axes[0, column].set_title(f"{motion.title()}  ·  derivative window ≈ {spans[motion]:g} ms",
                                  loc="left", fontsize=11, weight="bold")
        for row, (metric, label, reference, scale) in enumerate(labels):
            ax = axes[row, column]
            ax.set_ylabel(label)
            ax.axvline(0, color="0.48", lw=0.85, ls=":")
            ax.axhline(reference, color="0.65", lw=0.8, ls="--")
            for direction in DIRECTIONS:
                key = (motion, direction)
                if key not in results:
                    continue
                grid, _, (mean, sd, count) = results[key]
                y, error = mean[:, metric] / scale, sd[:, metric] / scale
                color = COLORS[direction]
                size = len(groups[key])
                ax.fill_between(grid * 1000, y - error, y + error, color=color, alpha=0.19, linewidth=0)
                ax.plot(grid * 1000, y, color=color, lw=1.5, label=f"{direction} (n = {size})")
                partial = (count[:, metric] > 0) & (count[:, metric] < size)
                ax.scatter(grid[partial] * 1000, y[partial], s=10, facecolor="white",
                           edgecolor=color, linewidth=0.7, zorder=3)
            ax.grid(axis="y", alpha=0.2)
        handles, labels_top = axes[0, column].get_legend_handles_labels()
        if handles:
            axes[0, column].legend(handles, labels_top, loc="best", ncol=2, fontsize=9, frameon=False)
        axes[-1, column].set_xlabel("Time from half-height crossing [ms]")
    fig.supxlabel("Bands show ±1 sample SD across repeats. Open markers indicate fewer contributing trials.",
                  fontsize=9, color="0.3")
    save_figure(fig, output / "average_kinematics")


def plot_shapes(results, groups, title, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 9), sharex=True, sharey=True, layout="constrained")
    fig.suptitle(f"{title} · Mean lamella shapes and tip paths", fontsize=17, weight="bold")
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.87, 6))
    for row, motion in enumerate(MOTIONS):
        for column, direction in enumerate(DIRECTIONS):
            ax = axes[row, column]
            key = (motion, direction)
            ax.set_aspect("equal", adjustable="box")
            ax.axhline(0, color="0.67", lw=0.8)
            ax.grid(alpha=0.2)
            ax.set(xlabel="x from root [mm]", ylabel="y from floor [mm]")
            if key not in results:
                ax.set_title(f"{direction} {motion}")
                ax.text(0.5, 0.5, "No tracked trials", transform=ax.transAxes, ha="center")
                continue
            grid, shapes, _ = results[key]
            ax.set_title(f"{direction} {motion}  ·  n = {len(groups[key])}", loc="left", weight="bold")
            mean, _, _ = summarize(shapes)
            ax.plot(*mean[:, -1].T, color="0.42", ls="--", lw=1.2, label="Mean tip path")
            snapshot_times = np.r_[grid[0], grid[0] / 2, np.linspace(0, grid[-1], 4)]
            indices = np.argmin(np.abs(grid[None, :] - snapshot_times[:, None]), axis=1)
            shown = set()
            for index, color in zip(indices, colors):
                if index in shown or not np.isfinite(mean[index]).all():
                    continue
                shown.add(index)
                ax.plot(*mean[index].T, color=color, lw=2, label=f"{grid[index] * 1000:.1f} ms")
                ax.scatter(*mean[index, -1], color=color, s=15, zorder=3)
                for station in (len(ARC) // 2, -1):
                    points = shapes[:, index, station]
                    points = points[np.isfinite(points).all(axis=1)]
                    if len(points) < 2:
                        continue
                    eigenvalues, vectors = np.linalg.eigh(np.cov(points.T))
                    width, height = 2 * np.sqrt(np.maximum(eigenvalues[::-1], 0))
                    angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
                    ax.add_patch(Ellipse(mean[index, station], width, height, angle=angle,
                                         fc=color, ec=color, alpha=0.42, lw=1.1))
            ax.scatter(0, 0, marker="s", color="0.2", s=18, zorder=3)
            ax.legend(loc="upper right", fontsize=8, frameon=True, labelspacing=0.35)
            ax.margins(0.08)
    fig.supxlabel("Times are relative to the half-height crossing. Ellipses show ±1 SD along the principal axes at midspan and tip.",
                  fontsize=9, color="0.3")
    save_figure(fig, output / "average_shapes")


def save_figure(fig, path):
    for suffix in (".png", ".pdf"):
        fig.savefig(path.with_suffix(suffix), dpi=190, facecolor="white")
    plt.close(fig)


def write_tables(results, groups, output):
    with (output / "average_kinematics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        fields = [f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sd", "n")]
        writer.writerow(["motion", "direction", "time_ms", *fields])
        for (motion, direction), (grid, _, (mean, sd, count)) in results.items():
            for time, averages, deviations, counts in zip(grid, mean, sd, count):
                stats = [value if np.isfinite(value) else "" for triple in zip(averages, deviations, counts)
                         for value in triple]
                writer.writerow([motion, direction, time * 1000, *stats])
    with (output / "alignment.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["motion", "direction", "session", "crossing_time_ms"])
        for (motion, direction), group in groups.items():
            for trial in group:
                writer.writerow([motion, direction, trial.name, trial.crossing_s * 1000])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="fit2")
    parser.add_argument("--title", help="dataset title shown on the plots")
    for motion, span in SMOOTH_MS.items():
        parser.add_argument(f"--{motion}-window-ms", type=float, default=span)
    args = parser.parse_args()
    spans = {"snap": args.snap_window_ms, "sweep": args.sweep_window_ms}
    if any(not np.isfinite(span) or span <= 0 for span in spans.values()):
        parser.error("derivative windows must be positive finite numbers")
    source = common.output_root()
    output = source / "analysis"
    dataset = common.active_dataset()
    title = args.title or (dataset.replace("_", " ").capitalize() if dataset else source.parent.name)
    try:
        groups = collect_groups(source, args.tag)
        results = average_groups(groups, spans)
        output.mkdir(parents=True, exist_ok=True)
        plot_shapes(results, groups, title, output)
        plot_kinematics(results, groups, spans, title, output)
        write_tables(results, groups, output)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    for motion in MOTIONS:
        for direction in DIRECTIONS:
            count = len(groups.get((motion, direction), ()))
            print(f"{direction} {motion}: {count} trials")
    print(output.resolve())


if __name__ == "__main__":
    main()
