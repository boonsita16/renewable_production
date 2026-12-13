"""Wind farm model from turbine coordinates: weather per turbine location, windpowerlib ModelChain.

Needs wind_model.py (same folder) for the power curve, turbine and monthly helpers.

Steps
  1. Read turbine coordinates (UTM x and y, zone 32N / ETRS89, Danish format with decimal commas).
  2. Convert to latitude and longitude and split the file into separate farms
     (a gap of more than 20 km between turbines starts a new farm).
  3. Snap every turbine to its weather grid cell (0.25 degrees, like ERA5), download one hourly
     weather file per cell from Open-Meteo (cached), and group turbines by cell.
  4. Run the windpowerlib ModelChain once per cell, multiply by the number of turbines in it,
     add the cells, then apply optional wake and other losses.

List the farms found in the file:
    python wind_farm_layout.py --coords turbine_coordinates.csv --list

Offshore farm (the largest group), own power curve, with 10% wake loss:
    python wind_farm_layout.py --coords turbine_coordinates.csv --select largest --name offshore \
        --turbine-type SWT-3.6/120 --hub-height 90 --roughness 0.0002 --wake-loss 0.10 \
        --register register_offshore_2025.csv

Onshore farm (the smallest group):
    python wind_farm_layout.py --coords turbine_coordinates.csv --select smallest --name viborg \
        --power-curve v136_4200_power_curve.csv --rotor-diameter 136 --hub-height 112 \
        --roughness 0.1 --register register_viborg_2025.csv

Use your own weather file for all turbines instead of downloading:  --weather weather_Norddjurs.csv
Outputs (in --out-dir): <name>_hourly_power.csv, <name>_monthly_energy.csv, <name>_layout.png,
<name>_turbines.csv (coordinates, lat/lon, weather cell), and <name>_monthly_compare.csv with --register.
"""
import argparse
import json
import math
import re
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from wind_model import build_turbine, compare_with_register, load_weather, monthly_energy

NUMBER = re.compile(r"-?\d+(?:[.,]\d+)?")
GRID_DEG = 0.25                       # ERA5 grid spacing
OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = "temperature_2m,wind_speed_10m,wind_speed_100m,surface_pressure"


# ---------------------------------------------------------------- coordinates
def read_turbines(path):
    """Read UTM x/y pairs. Any separator (tab, semicolon, space); decimal commas are fine.
    Header and empty lines are skipped. Returns DataFrame with x and y in metres."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        parts = [s for s in re.split(r"[\t; ]+", line) if s]     # tab, semicolon or space separated
        if len(parts) != 2 and line.count(",") == 1:             # plain CSV: x,y with dot decimals
            parts = line.split(",")
        try:
            rows.append([float(s.replace(",", ".")) for s in parts]) if len(parts) == 2 else None
        except ValueError:
            continue                                             # header line
    if not rows:
        raise ValueError("No coordinate rows found (expected two numbers per line).")
    return pd.DataFrame(rows, columns=["x", "y"])


def utm_to_latlon(x, y, zone=32):
    """UTM (ETRS89 / GRS80) to latitude, longitude in degrees (Krueger series, sub-metre accuracy)."""
    a, f, k0, e0 = 6378137.0, 1 / 298.257222101, 0.9996, 500000.0
    n = f / (2 - f)
    big_a = a / (1 + n) * (1 + n**2 / 4 + n**4 / 64)
    beta = [n / 2 - 2 * n**2 / 3 + 37 * n**3 / 96 - n**4 / 360,
            n**2 / 48 + n**3 / 15 - 437 * n**4 / 1440,
            17 * n**3 / 480 - 37 * n**4 / 840,
            4397 * n**4 / 161280]
    delta = [2 * n - 2 * n**2 / 3 - 2 * n**3,
             7 * n**2 / 3 - 8 * n**3 / 5,
             56 * n**3 / 15]
    xi, eta = np.asarray(y) / (k0 * big_a), (np.asarray(x) - e0) / (k0 * big_a)
    xi_p, eta_p = xi.copy(), eta.copy()
    for j, b in enumerate(beta, start=1):
        xi_p = xi_p - b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta_p = eta_p - b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi_p) / np.cosh(eta_p))
    lat = chi + sum(d * np.sin(2 * j * chi) for j, d in enumerate(delta, start=1))
    lon0 = math.radians(6 * zone - 183)
    lon = lon0 + np.arctan2(np.sinh(eta_p), np.cos(xi_p))
    return np.degrees(lat), np.degrees(lon)


def split_farms(df, gap_m=20000):
    """Label turbines by farm: sort by x, a gap above gap_m starts a new farm. Largest farm is 0."""
    order = df.sort_values("x")
    farm = (order["x"].diff() > gap_m).cumsum()
    labels = pd.Series(farm.values, index=order.index).sort_index()
    sizes = labels.value_counts()
    rank = {old: new for new, old in enumerate(sizes.index)}
    return labels.map(rank)


# ---------------------------------------------------------------- weather
def snap(v):
    """Centre of the 0.25-degree grid cell."""
    return round(round(v / GRID_DEG) * GRID_DEG, 4)


def fetch_weather(lat, lon, year, cache_dir):
    """Hourly Open-Meteo weather for one grid cell, cached as CSV in the format wind_model.load_weather reads.
    Covers local calendar year `year` in UTC (the last hour of the previous year, to 22:00 on 31 Dec)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"weather_{year}_{lat:.2f}_{lon:.2f}.csv"
    if path.exists():
        return path
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": f"{year - 1}-12-31",
        "end_date": f"{year}-12-31", "hourly": HOURLY_VARS,
        "wind_speed_unit": "ms", "timezone": "UTC"})
    with urllib.request.urlopen(f"{OPEN_METEO}?{query}", timeout=120) as resp:
        data = json.load(resp)["hourly"]
    df = pd.DataFrame(data).rename(columns={"time": "date"})
    df["date"] = pd.to_datetime(df["date"], utc=True)
    start = pd.Timestamp(f"{year - 1}-12-31 23:00", tz="UTC")
    end = pd.Timestamp(f"{year}-12-31 22:00", tz="UTC")
    df = df[(df["date"] >= start) & (df["date"] <= end)]
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------- model
def run_farm(turbines, turbine, roughness=None, year=2025, cache_dir="weather_cells", weather_file=None,
             wake_loss=0.0, other_loss=0.0, wind_factor=1.0, weather=None, modelchain_data=None):
    """Hourly farm power in MW, one ModelChain run per weather cell. Returns (power_mw, rated_mw, cells).

    Weather source, first one that is given wins:
      weather       a DataFrame already in windpowerlib format (2-level columns, as load_weather returns it),
                    used for every turbine; or a dict {(cell_lat, cell_lon): DataFrame} with one per cell
      weather_file  a CSV path, used for every turbine
      (nothing)     downloaded per grid cell from Open-Meteo and cached in cache_dir
    A given DataFrame is not modified; wind_factor scales a copy.
    modelchain_data: optional dict of windpowerlib ModelChain settings (density_correction, ...)."""
    from windpowerlib import ModelChain

    total = None
    cells = {}
    per_cell = isinstance(weather, dict)
    if per_cell or weather is None and not weather_file:
        groups = turbines.groupby(["cell_lat", "cell_lon"]).size().to_dict()
    else:                                              # one weather series for every turbine
        groups = {("given", "given"): len(turbines)}
    for key, n in groups.items():
        if per_cell:
            w = weather[key].copy()
        elif weather is not None:
            w = weather.copy()
        else:
            path = weather_file or fetch_weather(key[0], key[1], year, cache_dir)
            w = load_weather(path, roughness)
        if wind_factor != 1.0:                         # scale wind speed at every height
            for col in w.columns:
                if col[0] == "wind_speed":
                    w[col] = w[col] * wind_factor
        p = ModelChain(turbine, **(modelchain_data or {})).run_model(w).power_output * n / 1e6     # W -> MW
        total = p if total is None else total + p
        cells[key] = n
    power = total * (1 - wake_loss) * (1 - other_loss)
    rated = turbine.nominal_power * len(turbines) / 1e6 if turbine.nominal_power else None
    return power.rename("power_mw"), rated, cells


def sweep(turbines, turbine, roughness, year, cache_dir, register, wind_factors, wake_losses,
          other_loss=0.0, weather_file=None, weather=None, modelchain_data=None):
    """Annual bias, monthly MAPE and correlation for every wind factor x wake loss combination.
    The model runs once per wind factor; wake and other losses are flat factors applied afterwards."""
    import contextlib
    import io
    rows = []
    for wf_ in wind_factors:
        power, rated, _ = run_farm(turbines, turbine, roughness, year, cache_dir, weather_file,
                                   wake_loss=0.0, other_loss=0.0, wind_factor=wf_, weather=weather,
                                   modelchain_data=modelchain_data)
        base = monthly_energy(power, rated)
        for wake in wake_losses:
            m = base.copy()
            m["energy_mwh"] = m["energy_mwh"] * (1 - wake) * (1 - other_loss)
            with contextlib.redirect_stdout(io.StringIO()):          # silence the printout
                cmp = compare_with_register(m, register)
            rows.append({"wind_factor": wf_, "wake_loss": wake,
                         "model_mwh": cmp["energy_mwh"].sum(),
                         "bias_pct": 100 * cmp["bias_mwh"].sum() / cmp["registered_mwh"].sum(),
                         "mape_pct": cmp["bias_pct"].abs().mean(),
                         "corr": cmp["energy_mwh"].corr(cmp["registered_mwh"])})
    return pd.DataFrame(rows)


def plot_layout(turbines, out, name):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 6))
    for (c_lat, c_lon), g in turbines.groupby(["cell_lat", "cell_lon"]):
        ax.scatter(g["x"] / 1000, g["y"] / 1000, s=14,
                   label=f"cell {c_lat:.2f} N, {c_lon:.2f} E ({len(g)})")
    ax.set(title=f"{name}: {len(turbines)} turbines", xlabel="UTM x (km)", ylabel="UTM y (km)")
    ax.set_aspect("equal")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Wind farm from turbine coordinates with windpowerlib.",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--coords", required=True, help="turbine UTM x and y, one turbine per line")
    p.add_argument("--list", action="store_true", help="only list the farms found and exit")
    p.add_argument("--select", default="largest",
                   help="largest, smallest, or the farm number (0 = largest)")
    p.add_argument("--name", help="short farm name used in file names")
    p.add_argument("--turbine-type", help='windpowerlib library name, e.g. "E-126/4200"')
    p.add_argument("--power-curve", help="CSV with wind_speed and power_kw (turbine not in the library)")
    p.add_argument("--nominal-power-kw", type=float)
    p.add_argument("--rotor-diameter", type=float)
    p.add_argument("--hub-height", type=float)
    p.add_argument("--roughness", type=float, default=0.1,
                   help="m; about 0.0002 offshore, 0.1 open farmland")
    p.add_argument("--year", type=int, default=2025)
    p.add_argument("--weather", help="use this weather CSV for every turbine instead of downloading")
    p.add_argument("--weather-dir", default="weather_cells", help="cache folder for downloaded weather")
    p.add_argument("--wake-loss", type=float, default=0.0, help="fraction, for example 0.10")
    p.add_argument("--other-loss", type=float, default=0.0, help="availability and electrical, fraction")
    p.add_argument("--zone", type=int, default=32, help="UTM zone (Denmark: 32)")
    p.add_argument("--register", help="CSV with columns month (YYYY-MM) and mwh")
    p.add_argument("--out-dir", default="data/processed")
    a = p.parse_args()

    t = read_turbines(a.coords)
    t["lat"], t["lon"] = utm_to_latlon(t["x"].values, t["y"].values, a.zone)
    t["farm"] = split_farms(t)
    t["cell_lat"], t["cell_lon"] = t["lat"].map(snap), t["lon"].map(snap)

    summary = t.groupby("farm").agg(turbines=("x", "size"), lat=("lat", "mean"), lon=("lon", "mean"),
                                    cells=("cell_lat", lambda s: len(set(zip(s, t.loc[s.index, "cell_lon"])))))
    print("Farms found:\n", summary.round(3).to_string())
    if a.list:
        return

    if not a.name or not a.hub_height or bool(a.turbine_type) == bool(a.power_curve):
        p.error("give --name, --hub-height and exactly one of --turbine-type or --power-curve")
    farm_id = {"largest": 0, "smallest": int(t["farm"].max())}.get(a.select)
    farm_id = int(a.select) if farm_id is None else farm_id
    farm = t[t["farm"] == farm_id].copy()
    print(f"\nModelling farm {farm_id}: {len(farm)} turbines")

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    turbine = build_turbine(a)
    power, rated, cells = run_farm(farm, turbine, a.roughness, a.year, a.weather_dir, a.weather,
                                   a.wake_loss, a.other_loss)
    monthly = monthly_energy(power, rated)

    farm.to_csv(out / f"{a.name}_turbines.csv", index=False)
    plot_layout(farm, out / f"{a.name}_layout.png", a.name)
    power.rename_axis("timestamp_utc").reset_index().assign(
        timestamp_utc=lambda d: d["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    ).to_csv(out / f"{a.name}_hourly_power.csv", index=False)
    monthly.to_csv(out / f"{a.name}_monthly_energy.csv")

    print(monthly.round(3).to_string())
    print(f"Weather cells used: {len(cells)} {dict(cells)}")
    print(f"Annual energy: {monthly['energy_mwh'].sum():.0f} MWh")
    if rated:
        print(f"Rated power: {rated:.1f} MW, annual capacity factor: "
              f"{monthly['energy_mwh'].sum() / (rated * len(power)):.3f}")
    if a.register:
        compare_with_register(monthly, a.register).to_csv(out / f"{a.name}_monthly_compare.csv")


if __name__ == "__main__":
    main()
