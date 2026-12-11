# Video za pregled: kamera z masko in modelom, oblika v mm, kot konice in navidezna dolžina L(t) v času
# -> <seja>_overlay[_<oznaka>].mp4, .gif (npr. CW_snap2_overlay_fit2.gif), da ime pove sejo.
# Uporaba: python scripts/overlay.py SEJA [--tag fit2 | --fit] [--fps 20] [--gif-width 960]

import argparse
import csv
import json
import shutil
import subprocess

import matplotlib

matplotlib.use("Agg")  

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np

import common

EDGE_LABEL = 1
FACE_LABEL = 2
GHOST_EVERY = 8  # vsak koliki prejšnji posnetek ostane kot siva sled
LAMELLA_WIDTH_PT = 7  # debelina črte lamele v rekonstrukciji


def read_frames_csv(path):
    # Vrne stolpce frames.csv kot slovar {ime: numpy tabela float} (prazno -> nan).
    columns = {}
    with open(path, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for name, value in row.items():
                if name == "qc_note":
                    continue
                number = float(value) if value != "" else np.nan
                columns.setdefault(name, []).append(number)
    for name in columns:
        columns[name] = np.array(columns[name])
    return columns


def strip_sides(line_px, half_width_px):
    # Vrne oba boka traku (levi, desni) kot tabeli (N, 2): središčnica ± h v smeri normale.
    # gradient vzdolž točk da smer tangente; normala je tangenta, zasukana za 90°.
    tangent = np.gradient(line_px, axis=0)
    tangent = tangent / np.linalg.norm(tangent, axis=1, keepdims=True)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return line_px + half_width_px * normal, line_px - half_width_px * normal


def draw_camera(ax, image, labels, line_px, tip_trail_px, root_xy, half_width_px):
    # Nariše posnetek kamere z obrisom mask, središčnico, korenom in potjo konice.
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    # contour pri 0.5 nariše mejo med True in False, torej obris maske.
    ax.contour(labels == FACE_LABEL, [0.5], colors="#4da3ff", linewidths=0.8)
    ax.contour(labels == EDGE_LABEL, [0.5], colors="#ffd400", linewidths=0.8)
    ax.plot(tip_trail_px[:, 0], tip_trail_px[:, 1], color="#00e5ff", lw=0.8, alpha=0.7)
    if half_width_px is not None:
        left_side, right_side = strip_sides(line_px, half_width_px)
        ax.plot(left_side[:, 0], left_side[:, 1], color="#ff8080", lw=0.8, ls="--")
        ax.plot(right_side[:, 0], right_side[:, 1], color="#ff8080", lw=0.8, ls="--")
    ax.plot(line_px[:, 0], line_px[:, 1], color="#ff3030", lw=1.6)
    ax.plot(line_px[-1, 0], line_px[-1, 1], "o", color="#00e5ff", ms=4)
    ax.plot(root_xy[0], root_xy[1], "s", color="white", ms=4, mec="black")
    ax.set_axis_off()
    ax.set_title("camera + SAM 2 + centerline", fontsize=10)


def draw_reconstruction(ax, lines_mm, index, times_ms, limits, mirror_x):
    # Nariše obliko lamele v mm: sledi prejšnjih oblik, pot konice, trenutno obliko.
    for ghost in range(0, index, GHOST_EVERY):
        ax.plot(lines_mm[ghost, :, 0], lines_mm[ghost, :, 1], color="0.75", lw=1)
    tips = lines_mm[: index + 1, -1]
    # scatter s c= pobarva vsako točko poti konice po njenem času.
    ax.scatter(tips[:, 0], tips[:, 1], c=times_ms[: index + 1], cmap="viridis",
               vmin=times_ms[0], vmax=times_ms[-1], s=5, zorder=3)
    current = lines_mm[index]
    ax.plot(current[:, 0], current[:, 1], color="#c0392b", lw=LAMELLA_WIDTH_PT,
            solid_capstyle="round", zorder=4)
    ax.plot(current[-1, 0], current[-1, 1], "o", color="black", ms=4, zorder=5)
    ax.axhline(0, color="0.3", lw=1)
    ax.plot(0, 0, "s", color="black", ms=6, zorder=5)
    ax.set_xlim(limits[0], limits[1])
    ax.set_ylim(limits[2], limits[3])
    ax.set_aspect("equal")  # enako mm na obeh oseh, da oblika ni popačena
    ax.grid(alpha=0.3)
    ax.set_xlabel("x [mm]")
    if mirror_x:
        ax.invert_xaxis()  # x narašča v levo, kot leži lamela na kameri
        ax.set_xlabel("x [mm] (axis flipped, as on the camera)")
    ax.set_ylabel("y [mm]")
    ax.set_title("front edge reconstruction", fontsize=10)


def draw_angles(ax, times_ms, tip_deg, index, label="tip angle (last 20 %)"):
    # Nariše kot konice v času ter navpično črto ob trenutnem času. label: opis krivulje v legendi.
    ax.plot(times_ms, tip_deg, color="0.8", lw=1)
    ax.plot(times_ms[: index + 1], tip_deg[: index + 1], color="#e67e22", lw=1.6, label=label)
    ax.axhline(90, color="0.4", lw=0.8, ls="--")
    ax.axvline(times_ms[index], color="black", lw=0.8)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("angle from floor [°]")
    ax.set_ylim(-10, 140)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("angle in time (90° = vertical)", fontsize=10)


def draw_length(ax, times_ms, length_mm, reference_mm, index):
    # Nariše navidezno dolžino L(t) v % glede na L pokončne lamele, trenutno vrednost in vrh raztezka.
    relative = (length_mm / reference_mm - 1) * 100
    peak_index = int(np.nanargmax(relative))
    ax.plot(times_ms, relative, color="0.8", lw=1)
    ax.plot(times_ms[: index + 1], relative[: index + 1], color="#257de0", lw=1.6)
    ax.plot(times_ms[peak_index], relative[peak_index], "v", color="#c0392b", ms=6)
    ax.annotate(f"max {relative[peak_index]:+.1f} % at {times_ms[peak_index]:.1f} ms",
                (times_ms[peak_index], relative[peak_index]), textcoords="offset points", xytext=(5, 4),
                fontsize=7, color="#c0392b")
    ax.axhline(0, color="0.4", lw=0.8, ls="--")
    ax.axvline(times_ms[index], color="black", lw=0.8)
    ax.set_xlabel("t [ms]")
    ax.set_ylabel("L / L standing - 1 [%]")
    low = min(-1.0, np.nanmin(relative) - 0.5)
    high = max(1.0, np.nanmax(relative) + 1.0)
    ax.set_ylim(low, high)
    ax.grid(alpha=0.3)
    ax.set_title(f"apparent length: L = {length_mm[index]:.3f} mm ({relative[index]:+.1f} %)", fontsize=10)


def figure_to_array(fig):
    # Vrne narisano sliko kot tabelo (H, W, 3) uint8.
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def output_stem(session, suffix):
    # Vrne ime izhoda brez končnice, npr. 'CW_snap2_overlay_fit2' (seja + overlay + oznaka).
    return f"{session}_overlay{suffix}"


def make_gif(mp4_path, gif_path, width, fps):
    # Iz mp4 naredi gif z ffmpeg (najprej paleta barv, nato gif s to paleto).
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        # Paket imageio-ffmpeg ima svoj ffmpeg (tudi na Windows), ki ga uporablja že zapis mp4.
        import imageio_ffmpeg

        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    palette_path = gif_path.with_suffix(".palette.png")
    scale = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4_path),
                    "-vf", f"{scale},palettegen", str(palette_path)], check=True)
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(mp4_path), "-i", str(palette_path),
                    "-lavfi", f"{scale}[x];[x][1:v]paletteuse", str(gif_path)], check=True)
    palette_path.unlink()


def main():
    # Nariše vse posnetke aktivnega dela in jih zapiše v mp4 in gif.
    parser = argparse.ArgumentParser(description="Overlay video: camera + mask + model, shape in mm, tip angle")
    parser.add_argument("session", nargs="?", help="session name (default: selected session)")
    parser.add_argument("--fit", action="store_true", help="use the v1 model from refine.py")
    parser.add_argument("--tag", default=None, help="e.g. fit2: model from refine2.py (<session>_centerlines_fit2.npz)")
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--gif-width", type=int, default=960)
    args = parser.parse_args()
    session = common.short_name(args.session)
    labels = np.load(common.session_file(session, "sam2_labels.npz"))["labels"]
    # Imena vhodov in izhodov: v1 (centerline.py), model (refine.py) ali model z oznako (refine2.py).
    suffix = ""
    if args.fit:
        suffix = "_fit"
    calibration_name = "calibration.json"
    if args.tag is not None:
        suffix = f"_{args.tag}"
        args.fit = True  # model z oznako ima obris traku kot --fit
        calibration_name = f"calibration_{args.tag}.json"  # koren modela v2
    calibration = json.loads(common.session_file(session, calibration_name).read_text(encoding="utf-8"))
    centerlines = np.load(common.session_file(session, f"centerlines{suffix}.npz"))
    half_width_px = None
    camera_title = "camera + SAM 2 + centerline"
    if args.fit:
        half_width_px = float(centerlines["half_width_mm"]) * calibration["px_per_mm"]
        camera_title = "camera + SAM 2 + strip model"
    angle_label = "tip angle (last 20 %)"
    if args.tag is not None:
        angle_label = "tip angle θ(L) from the model"
    lines_px = centerlines["xy_px"]
    lines_mm = centerlines["xy_mm"]
    frame_numbers = centerlines["frame"]
    table = read_frames_csv(common.session_file(session, f"frames{suffix}.csv"))
    times_ms = table["t_ms"]
    images = common.jpg_files(session)

    # Meje panela v mm: vse oblike v seji plus malo roba.
    margin = 0.3
    limits = (
        np.nanmin(lines_mm[:, :, 0]) - margin, np.nanmax(lines_mm[:, :, 0]) + margin,
        min(-0.3, np.nanmin(lines_mm[:, :, 1]) - margin), np.nanmax(lines_mm[:, :, 1]) + margin,
    )
    slow_motion = args.fps * calibration["seconds_per_frame"]
    slow_motion = 1 / slow_motion

    stem = output_stem(session, suffix)
    mp4_path = common.session_file(session, f"{stem}.mp4")
    gif_path = common.session_file(session, f"{stem}.gif")
    # macro_block_size=1: ne spreminjaj velikosti slike na večkratnik 16.
    writer = imageio.get_writer(mp4_path, fps=args.fps, codec="libx264", quality=8, macro_block_size=1)
    # Dolžina na posnetek (refine2.py od 10. 12.): desni stolpec razdelimo na kot zgoraj in dolžino spodaj.
    show_length = "length_mm" in table
    figure_height = 4.8
    if show_length:
        figure_height = 5.6
    fig = plt.figure(figsize=(14, figure_height), dpi=100)
    with common.MemoryGuard():
        for index in range(len(frame_numbers)):
            fig.clear()
            # Mreža panelov različnih širin (width_ratios); kamera in oblika čez obe vrstici.
            grid = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 1.2])
            ax_camera = fig.add_subplot(grid[:, 0])
            ax_shape = fig.add_subplot(grid[:, 1])
            if show_length:
                ax_angle = fig.add_subplot(grid[0, 2])
                ax_length = fig.add_subplot(grid[1, 2])
                draw_length(ax_length, times_ms, table["length_mm"], float(centerlines["L_mm"]), index)
            else:
                ax_angle = fig.add_subplot(grid[:, 2])
            frame = int(frame_numbers[index])
            image = imageio.imread(images[frame])
            draw_camera(ax_camera, image, labels[index], lines_px[index], lines_px[: index + 1, -1],
                        calibration["root_xy_px"], half_width_px)
            ax_camera.set_title(camera_title, fontsize=10)
            draw_reconstruction(ax_shape, lines_mm, index, times_ms, limits, calibration["mirror_x"])
            draw_angles(ax_angle, times_ms, table["theta_tip_deg"], index, angle_label)
            fig.suptitle(
                f"{session}   frame {frame}   t = {times_ms[index]:.2f} ms   "
                f"(slowed down ~{slow_motion:.0f}×, scale ≈ {calibration['px_per_mm']:.0f} px/mm)",
                fontsize=11,
            )
            # Ime datoteke levo zgoraj, da se ve, kateri video gledaš (tudi v izrezanem posnetku).
            fig.text(0.005, 0.995, f"{stem}.mp4 / .gif", ha="left", va="top", fontsize=8, color="0.35")
            fig.tight_layout()
            writer.append_data(figure_to_array(fig))
    writer.close()
    plt.close(fig)

    make_gif(mp4_path, gif_path, args.gif_width, min(args.fps, 15))
    print(f"{session}: {len(frame_numbers)} frames, {args.fps} fps, slowed down ~{slow_motion:.0f}×")
    print(f"-> {mp4_path}")
    print(f"-> {gif_path}")
    if common.ask_yes_no("Open the GIF?", False):
        common.open_file(gif_path)


if __name__ == "__main__":
    main()
