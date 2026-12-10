# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
# ---

# %% [markdown]
# # Kot tetive in pot konice, vse seje (eksperiment 04, StraightAir)
#
# Prva analiza oblike sprednjega roba lamele iz modela traku (`refine2.py`, izhodi `<seja>_frames_fit2.csv`).
# Magnet pod lamelo se vrti z 0,5 Hz; kamera snema s 9000 posnetki na sekundo.
#
# - **snap**: shranjen vsak posnetek ($\Delta t$ = 0,111 ms), vidi se dvig: lamela leži, se lušči od konice proti
#   korenu, se postavi pokonci, prenihá in se umiri.
# - **sweep**: shranjen vsak 10. posnetek ($\Delta t$ = 1,11 ms), vidi se večinoma vračanje: lamela iz stoječe
#   lege počasi leže nazaj.
#
# CCW seje so v `calibrate.py` zrcaljene, zato so koti obeh smeri primerljivi: 0° = ležeča lamela
# v smeri proč od korena, 90° = pokonci, nad 90° = prenihaj čez navpičnico.
#
# **Vprašanja.** (1) Ali se 4 ponovitve iste smeri ujemajo? (2) Ali se CW in CCW razlikujeta (hitrost dviga,
# prenihaj, končni kot)? (3) Kako hitro lamela leže nazaj?
#
# **Oznake.**
#
# | Oznaka | Pomen |
# |---|---|
# | $\theta_\text{tetiva}$ | kot daljice koren do konice glede na tla |
# | $\theta_\text{konica}$ | kot tangente na zadnjem delu lamele (iz modela) |
# | $t$ | čas od trenutka, ko $\theta_\text{tetiva}$ prvič prečka 45° (snap: navzgor, sweep: navzdol) |
# | $t_{10\text{-}90}$ | čas, v katerem gre $\theta_\text{tetiva}$ od 10 % do 90 % razlike med začetnim in končnim kotom |
# | $\omega_\text{max}$ | največja kotna hitrost $d\theta_\text{tetiva}/dt$ |
# | prenihaj | $\theta_\text{max} - \theta_\text{konec}$ |
#
# Merilo je zaenkrat 60 px/mm iz spomina (višina lamele ~4 mm), zato so dolžine v mm približne; koti
# in časi od merila niso odvisni.

# %% [markdown]
# ## Nastavitve

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Mapa te skripte. V Jupytru `__file__` ne obstaja, zato tam vzamemo trenutno mapo.
# resolve() sledi symlinku iz vaulta, da poti kažejo v projekt StraightAir.
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    SCRIPT_DIR = Path.cwd().resolve()

PROJECT_DIR = SCRIPT_DIR.parents[1]
ANALYSIS_DIR = PROJECT_DIR / "analysis"
PLOT_DIR = SCRIPT_DIR / "plots_01_koti_konica"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

DIRECTIONS = ["CW", "CCW"]
KINDS = ["snap", "sweep"]
REPETITIONS = [1, 2, 3, 4]

ALIGN_ANGLE_DEG = 45.0   # poravnava v času: prvo prečkanje tega kota
START_FRAMES = 5         # začetni kot = mediana prvih toliko posnetkov
END_FRAMES = 20          # končni kot snap = mediana zadnjih toliko posnetkov
END_FRAMES_SWEEP = 10    # končni kot sweep (redkejši posnetki)

# Barve: kategorična paleta (modra, oranžna), preverjena za barvno slepoto. Ponovitve ločijo vrste črt.
COLORS = {"CCW": "#257de0", "CW": "#f47230"}
LINESTYLES = {1: "-", 2: "--", 3: ":", 4: "-."}

# %% [markdown]
# ## Branje sej
#
# Vsaka seja, ki ima `<seja>_frames_fit2.csv`, je ena vrstica v seznamu. Manjkajoče seje (še ne obdelane) se
# izpišejo in preskočijo.

# %%
def load_session(direction, kind, repetition):
    # Prebere <seja>_frames_fit2.csv ene seje in doda stolpce seje; vrne DataFrame ali None, če datoteke ni.
    session = f"{direction}_{kind}{repetition}"
    path = ANALYSIS_DIR / session / f"{session}_frames_fit2.csv"
    if not path.exists():
        return None
    frames = pd.read_csv(path)
    # Referenčna L (iz skoraj pokončnih posnetkov) je v <seja>_centerlines_fit2.npz; length_mm je L na posnetek.
    centerlines = np.load(ANALYSIS_DIR / session / f"{session}_centerlines_fit2.npz")
    reference_length = float(centerlines["L_mm"])
    if "length_mm" not in frames.columns:
        frames["length_mm"] = reference_length  # stari izhodi (fiksna L)
    frames["length_rel_pct"] = (frames["length_mm"] / reference_length - 1) * 100
    frames["session"] = session
    frames["direction"] = direction
    frames["kind"] = kind
    frames["repetition"] = repetition
    return frames


sessions = {}
missing = []
for kind in KINDS:
    for direction in DIRECTIONS:
        for repetition in REPETITIONS:
            frames = load_session(direction, kind, repetition)
            name = f"{direction}_{kind}{repetition}"
            if frames is None:
                missing.append(name)
                continue
            sessions[name] = frames

print(f"loaded {len(sessions)} sessions: {', '.join(sessions)}")
print(f"missing: {', '.join(missing) if missing else 'none'}")

# %% [markdown]
# ## Pomožne funkcije
#
# Prvo prečkanje kota se poišče med dvema sosednjima posnetkoma in linearno interpolira, da poravnava
# v času ni omejena na korak posnetkov.

# %%
def first_crossing_time(times, values, level, rising):
    # Vrne čas prvega prečkanja `level` (navzgor, če rising, sicer navzdol), linearno interpolirano; None, če ga ni.
    for index in range(1, len(values)):
        before = values[index - 1]
        after = values[index]
        if rising:
            crossed = before < level <= after
        else:
            crossed = before > level >= after
        if crossed:
            fraction = (level - before) / (after - before)
            return times[index - 1] + fraction * (times[index] - times[index - 1])
    return None


def session_events(frames):
    # Izračuna dogodke ene seje (kot na začetku in koncu, t_10-90, theta_max, omega_max, QC); vrne slovar.
    times = frames["t_ms"].to_numpy()
    angles = frames["theta_chord_deg"].to_numpy()
    kind = frames["kind"].iloc[0]
    rising = kind == "snap"

    end_count = END_FRAMES
    if kind == "sweep":
        end_count = END_FRAMES_SWEEP
    angle_start = float(np.median(angles[:START_FRAMES]))
    angle_end = float(np.median(angles[-end_count:]))
    change = angle_end - angle_start

    # Čas poravnave in časa 10 % in 90 % spremembe.
    align_time = first_crossing_time(times, angles, ALIGN_ANGLE_DEG, rising)
    time_10 = first_crossing_time(times, angles, angle_start + 0.1 * change, rising)
    time_90 = first_crossing_time(times, angles, angle_start + 0.9 * change, rising)
    duration_10_90 = None
    if time_10 is not None and time_90 is not None:
        duration_10_90 = time_90 - time_10

    # np.gradient: odvod po neenakomerni mreži časov (sredinska razlika), v °/ms.
    angular_velocity = np.gradient(angles, times)
    if rising:
        omega_extreme = float(angular_velocity.max())
    else:
        omega_extreme = float(angular_velocity.min())

    # Največji kot in prenihaj imata pomen samo pri snap (sweep se začne v stoječi legi).
    index_max = int(np.argmax(angles))
    angle_max = None
    time_max = None
    overshoot = None
    if rising and align_time is not None:
        angle_max = float(angles[index_max])
        time_max = float(times[index_max]) - align_time
        overshoot = angle_max - angle_end

    # Navidezna dolžina: začetek, konec (mirovanje), vrh in kdaj je vrh.
    lengths = frames["length_mm"].to_numpy()
    length_start = float(np.median(lengths[:START_FRAMES]))
    length_end = float(np.median(lengths[-end_count:]))
    index_length_peak = int(np.nanargmax(lengths))
    length_peak = float(lengths[index_length_peak])
    time_length_peak = None
    if align_time is not None:
        time_length_peak = float(times[index_length_peak]) - align_time
    # Trajna sprememba = konec proti začetku; prehodni raztezek = vrh proti koncu (mirovanju).
    stretch_end_vs_start = (length_end / length_start - 1) * 100
    stretch_peak_vs_end = (length_peak / length_end - 1) * 100
    return {
        "session": frames["session"].iloc[0],
        "direction": frames["direction"].iloc[0],
        "kind": kind,
        "repetition": int(frames["repetition"].iloc[0]),
        "frames": len(frames),
        "align_t_ms": align_time,
        "theta_start_deg": angle_start,
        "theta_end_deg": angle_end,
        "theta_max_deg": angle_max,
        "t_max_ms": time_max,
        "overshoot_deg": overshoot,
        "t_10_90_ms": duration_10_90,
        "omega_extreme_deg_per_ms": omega_extreme,
        "length_start_mm": length_start,
        "length_end_mm": length_end,
        "length_peak_mm": length_peak,
        "t_length_peak_ms": time_length_peak,
        "stretch_end_vs_start_pct": stretch_end_vs_start,
        "stretch_peak_vs_end_pct": stretch_peak_vs_end,
        "length_rel_max_pct": float(frames["length_rel_pct"].max()),
        "length_rel_min_pct": float(frames["length_rel_pct"].min()),
        "fit_rms_median_px": float(frames["fit_rms_px"].median()),
        "qc_bad_frames": int((frames["qc_ok"] == 0).sum()),
    }

# %% [markdown]
# ## Dogodki po sejah

# %%
event_rows = []
for name, frames in sessions.items():
    event_rows.append(session_events(frames))
events = pd.DataFrame(event_rows)
events.to_csv(PLOT_DIR / "straightair_01_dogodki.csv", index=False, float_format="%.3f")

with pd.option_context("display.width", 200, "display.max_columns", 30):
    print(events.drop(columns=["frames", "align_t_ms"]).round(2).to_string(index=False))

# %% [markdown]
# ## Povzetek po smeri (povprečje ± standardni odklon čez ponovitve)

# %%
SUMMARY_COLUMNS = {
    "snap": ["theta_start_deg", "theta_end_deg", "theta_max_deg", "overshoot_deg", "t_10_90_ms",
             "omega_extreme_deg_per_ms"],
    "sweep": ["theta_start_deg", "theta_end_deg", "t_10_90_ms", "omega_extreme_deg_per_ms"],
}
for kind in KINDS:
    summary_columns = SUMMARY_COLUMNS[kind]
    kind_events = events[events["kind"] == kind]
    if len(kind_events) == 0:
        continue
    # groupby + agg: za vsako smer povprečje, standardni odklon in število ponovitev
    grouped = kind_events.groupby("direction")[summary_columns].agg(["mean", "std", "count"])
    print(f"\n{kind}:")
    for direction in grouped.index:
        parts = []
        for column in summary_columns:
            mean = grouped.loc[direction, (column, "mean")]
            std = grouped.loc[direction, (column, "std")]
            count = int(grouped.loc[direction, (column, "count")])
            parts.append(f"{column} {mean:.1f} ± {std:.1f}")
        print(f"  {direction} (n = {count}): " + ", ".join(parts))

# %% [markdown]
# ## Kot v času
#
# Snap: $\theta_\text{tetiva}$ in $\theta_\text{konica}$ med dvigom, poravnano na prečkanje 45° navzgor.
# Sweep: $\theta_\text{tetiva}$ med vračanjem, poravnano na prečkanje 45° navzdol.

# %%
def plot_angle_panel(axis, kind, column, title):
    # Nariše izbrani kot proti poravnanemu času za vse seje vrste `kind` na os `axis`.
    for name, frames in sessions.items():
        if frames["kind"].iloc[0] != kind:
            continue
        event = events[events["session"] == name].iloc[0]
        if pd.isna(event["align_t_ms"]):
            continue
        direction = frames["direction"].iloc[0]
        repetition = int(frames["repetition"].iloc[0])
        aligned_time = frames["t_ms"] - event["align_t_ms"]
        axis.plot(aligned_time, frames[column], color=COLORS[direction], linestyle=LINESTYLES[repetition],
                  linewidth=1.5, label=f"{direction} {repetition}")
    axis.axhline(90, color="0.6", linewidth=0.8)
    axis.set_title(title)
    axis.set_xlabel("t od prečkanja 45° (ms)")
    axis.set_ylabel("kot (°)")
    axis.grid(alpha=0.25)


figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
plot_angle_panel(axes[0], "snap", "theta_chord_deg", "snap: kot tetive")
plot_angle_panel(axes[1], "snap", "theta_tip_deg", "snap: kot konice")
axes[1].legend(ncol=2, fontsize=8, loc="lower right")
figure.tight_layout()
figure.savefig(PLOT_DIR / "straightair_01_snap_kot.png", dpi=150)
plt.show()

figure, axis = plt.subplots(figsize=(7, 4.5))
plot_angle_panel(axis, "sweep", "theta_chord_deg", "sweep: kot tetive (vračanje)")
axis.legend(ncol=2, fontsize=8, loc="upper right")
figure.tight_layout()
figure.savefig(PLOT_DIR / "straightair_01_sweep_kot.png", dpi=150)
plt.show()

# %% [markdown]
# ## Pot konice
#
# Lega konice v mm od korena (x vzdolž ležeče lamele, y navzgor), obe smeri v istem koordinatnem sistemu.

# %%
figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
for axis, kind in zip(axes, KINDS):
    for name, frames in sessions.items():
        if frames["kind"].iloc[0] != kind:
            continue
        direction = frames["direction"].iloc[0]
        repetition = int(frames["repetition"].iloc[0])
        axis.plot(frames["tip_x_mm"], frames["tip_y_mm"], color=COLORS[direction],
                  linestyle=LINESTYLES[repetition], linewidth=1.5, label=f"{direction} {repetition}")
    axis.plot(0, 0, marker="o", color="0.2", markersize=8)
    axis.annotate("koren", (0, 0), textcoords="offset points", xytext=(6, -12), fontsize=9)
    axis.set_aspect("equal")
    axis.set_title(f"{kind}: pot konice")
    axis.set_xlabel("x (mm)")
    axis.set_ylabel("y (mm)")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2, fontsize=8, loc="lower left")
figure.tight_layout()
figure.savefig(PLOT_DIR / "straightair_01_pot_konice.png", dpi=150)
plt.show()

# %% [markdown]
# ## Dogodki: CW proti CCW
#
# Vsaka točka je ena ponovitev. Pri sweep je $\omega$ najbolj negativna kotna hitrost (lamela pada).

# %%
metric_panels = [("snap", "t_10_90_ms", "snap: t 10-90 (ms)"),
                 ("snap", "overshoot_deg", "snap: prenihaj (°)"),
                 ("snap", "theta_end_deg", "snap: končni kot (°)"),
                 ("snap", "omega_extreme_deg_per_ms", "snap: ω max (°/ms)"),
                 ("sweep", "t_10_90_ms", "sweep: t 90-10 (ms)"),
                 ("sweep", "omega_extreme_deg_per_ms", "sweep: ω min (°/ms)")]

figure, axes = plt.subplots(1, len(metric_panels), figsize=(15, 3.6))
for axis, (kind, column, title) in zip(axes, metric_panels):
    for position, direction in enumerate(DIRECTIONS):
        selected = events[(events["kind"] == kind) & (events["direction"] == direction)]
        values = selected[column].dropna().to_numpy(dtype=float)
        # majhen vodoraven razmik med ponovitvami, da se točke ne prekrivajo
        offsets = np.linspace(-0.12, 0.12, max(len(values), 1))[:len(values)]
        axis.plot(position + offsets, values, "o", color=COLORS[direction], markersize=8,
                  markeredgecolor="white", markeredgewidth=1.5)
    axis.set_xticks(range(len(DIRECTIONS)))
    axis.set_xticklabels(DIRECTIONS)
    axis.set_xlim(-0.6, len(DIRECTIONS) - 0.4)
    axis.set_title(title, fontsize=10)
    axis.grid(alpha=0.25, axis="y")
figure.tight_layout()
figure.savefig(PLOT_DIR / "straightair_01_dogodki.png", dpi=150)
plt.show()

# %% [markdown]
# ## Navidezna dolžina L(t)
#
# `refine2.py` od 10. 12. privzeto prilega dolžino na vsakem posnetku (zglajeno v času, največ ±5 %), da konica
# sledi vrhu maske. Tukaj je L(t) relativno na L iz skoraj pokončnih posnetkov.
#
# Sprememba je **navidezna dolžina na sliki**. Lahko je raztezek elastomera (centripetalni pospešek na konici
# ob dvigu ~40 g) ali nagib oziroma zvoj iz ravnine slike (ob vrhu je viden del zgornje ploskve). Iz teh
# posnetkov se ne da ločiti: CoTracker in tekstura delcev med hitrim dvigom ne držita (preverjeno 10. 12.).
# Sprememba ob ležeči lameli (konec sweepa) je verjetno del modela ob korenu (debel trak, upogib ob vpetju).
#
# Za vsako sejo: $L_\text{začetek}$ (mediana prvih 5 posnetkov), $L_\text{konec}$ (mediana zadnjih posnetkov, lamela
# miruje), $L_\text{vrh}$ in čas vrha. **Prehodni raztezek** = $L_\text{vrh} / L_\text{konec} - 1$,
# **trajna sprememba** = $L_\text{konec} / L_\text{začetek} - 1$. Pri snap je začetek ležeča lamela, zato
# trajna sprememba vsebuje tudi pristranskost modela ob korenu.

# %%
figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
for axis, kind in zip(axes, KINDS):
    for name, frames in sessions.items():
        if frames["kind"].iloc[0] != kind:
            continue
        event = events[events["session"] == name].iloc[0]
        if pd.isna(event["align_t_ms"]):
            continue
        direction = frames["direction"].iloc[0]
        repetition = int(frames["repetition"].iloc[0])
        aligned_time = frames["t_ms"] - event["align_t_ms"]
        axis.plot(aligned_time, frames["length_rel_pct"], color=COLORS[direction],
                  linestyle=LINESTYLES[repetition], linewidth=1.5, label=f"{direction} {repetition}")
    axis.axhline(0, color="0.6", linewidth=0.8)
    axis.set_title(f"{kind}: navidezna dolžina")
    axis.set_xlabel("t od prečkanja 45° (ms)")
    axis.set_ylabel("L / L pokončna - 1 (%)")
    axis.grid(alpha=0.25)
axes[0].legend(ncol=2, fontsize=8, loc="upper left")
figure.tight_layout()
figure.savefig(PLOT_DIR / "straightair_01_dolzina.png", dpi=150)
plt.show()

length_columns = ["session", "length_start_mm", "length_end_mm", "length_peak_mm", "t_length_peak_ms",
                  "stretch_end_vs_start_pct", "stretch_peak_vs_end_pct"]
print(events[length_columns].round(3).to_string(index=False))

# Povprečje po smeri za snap: prehodni raztezek (vrh proti mirovanju) in trajna sprememba (konec proti začetku).
snap_events = events[events["kind"] == "snap"]
for direction in DIRECTIONS:
    selected = snap_events[snap_events["direction"] == direction]
    if len(selected) == 0:
        continue
    peak = selected["stretch_peak_vs_end_pct"]
    permanent = selected["stretch_end_vs_start_pct"]
    print(f"snap {direction} (n = {len(selected)}): peak vs rest {peak.mean():.2f} ± {peak.std():.2f} %, "
          f"end vs start {permanent.mean():.2f} ± {permanent.std():.2f} %")

# %% [markdown]
# ## Kakovost prileganja
#
# `fit_rms_median_px` je mediana odstopanja robov modela od maske, `qc_bad_frames` število posnetkov z
# zastavico (slabo prileganje, npr. ob hitrem dvigu z zamegljenostjo).

# %%
print(events[["session", "frames", "fit_rms_median_px", "qc_bad_frames"]].round(2).to_string(index=False))
