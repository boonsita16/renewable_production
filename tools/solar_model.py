"""Solar farm yield with pvlib: model run, monthly/hourly plots and sensitivity table.

Command line:
    python solar_model.py --weather weather_solar.csv
    python solar_model.py --weather weather_solar.csv --expected-gwh 153 --out-dir solar_out
    python solar_model.py --weather weather_solar.csv --no-sensitivity

In a notebook:
    from solar_model import BASE, prepare_weather, run_yield, monthly_energy, sensitivity_table
    w = prepare_weather(w_solar)               # DataFrame with a "date" column, or a datetime index
    ac = run_yield(w, **BASE)                  # AC power in W, local time
    sensitivity_table(w, expected_gwh=153)

Weather columns (Open-Meteo names): temperature_2m, wind_speed_10m, shortwave_radiation,
diffuse_radiation, direct_normal_irradiance. Other columns are ignored.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# Baseline assumptions (same as the notebook). Change here or on the command line.
BASE = dict(
    lat=55.52, lon=8.83,        # approximate: Vejen municipality; confirm the exact site
    tz="Europe/Copenhagen",
    tilt=20, azimuth=180,       # assumption: fixed tilt, south-facing
    p_dc=148.2e6,               # W, capacity 148.2 MW
    dc_ac=1.2,                  # DC/AC ratio, assumption, range 1.1 to 1.3
    loss_pct=14,                # lumped system losses in percent
    eta_inv=0.985,
    gamma=-0.0030,              # module power temperature coefficient (1/K)
    albedo=0.25,
    n_el=0.975,                 # electricity loss after the meter, 2-3%
    irr_scale=1.0,              # multiplies GHI, DHI and DNI (weather-bias test)
)
EXPECTED_GWH = 153.0

RENAME = {"temperature_2m": "temp_air", "wind_speed_10m": "wind_speed",
          "shortwave_radiation": "ghi", "diffuse_radiation": "dhi",
          "direct_normal_irradiance": "dni"}
NEEDED = ["temp_air", "wind_speed", "ghi", "dhi", "dni"]


def prepare_weather(source, date_col="date", input_tz="UTC", center_hours=False):
    """Weather CSV path or DataFrame -> DataFrame with the pvlib column names and a UTC index.

    Naive timestamps are treated as `input_tz`. Open-Meteo irradiance is the mean of the
    PRECEDING hour; center_hours=True shifts timestamps back 30 minutes so they sit mid-hour.
    """
    w = pd.read_csv(source) if isinstance(source, (str, Path)) else source.copy()
    if date_col in w.columns:
        w = w.set_index(date_col)
    w = w.rename(columns=RENAME)
    missing = [c for c in NEEDED if c not in w.columns]
    if missing:
        raise ValueError(f"Missing weather columns: {missing}")
    idx = pd.to_datetime(w.index)
    idx = idx.tz_localize(input_tz) if idx.tz is None else idx
    w = w[NEEDED].copy()
    w.index = idx.tz_convert("UTC")
    if center_hours:
        w.index = w.index - pd.Timedelta(minutes=30)
    return w.sort_index()


def build_modelchain(lat, lon, tz, tilt, azimuth, p_dc, dc_ac, loss_pct, eta_inv,
                     gamma, albedo, **_):
    from pvlib import location, modelchain, pvsystem, temperature
    loc = location.Location(lat, lon, tz=tz)
    losses = {k: 0 for k in ["soiling", "shading", "snow", "mismatch", "wiring",
                             "connections", "lid", "nameplate_rating", "age", "availability"]}
    losses["wiring"] = loss_pct  # one lumped bucket
    array = pvsystem.Array(
        mount=pvsystem.FixedMount(surface_tilt=tilt, surface_azimuth=azimuth),
        module_parameters={"pdc0": p_dc, "gamma_pdc": gamma},
        temperature_model_parameters=temperature.TEMPERATURE_MODEL_PARAMETERS[
            "sapm"]["open_rack_glass_glass"],
        albedo=albedo,
    )
    system = pvsystem.PVSystem(
        arrays=[array],
        inverter_parameters={"pdc0": (p_dc / dc_ac) / eta_inv, "eta_inv_nom": eta_inv},
        losses_parameters=losses,
    )
    return modelchain.ModelChain.with_pvwatts(system, loc)


def run_yield(weather, **params):
    """Run the model. Returns AC power in W at the weather time step, in local time,
    after the electricity loss n_el."""
    p = {**BASE, **params}
    w = weather.copy()
    for c in ("ghi", "dhi", "dni"):
        w[c] = w[c] * p["irr_scale"]
    mc = build_modelchain(**p)
    mc.run_model(w)
    ac = mc.results.ac.clip(lower=0).fillna(0) * p["n_el"]
    return ac.tz_convert(p["tz"])


def step_hours(index):
    return pd.Series(index).diff().median() / pd.Timedelta(hours=1)


def annual_gwh(ac, year=None):
    if year is not None:
        ac = ac[ac.index.year == year]
    return ac.sum() * step_hours(ac.index) / 1e9


def monthly_energy(ac, year=None):
    """GWh per local calendar month."""
    if year is not None:
        ac = ac[ac.index.year == year]
    m = ac.resample("MS").sum() * step_hours(ac.index) / 1e9
    m.index = m.index.strftime("%Y-%m")
    return m.rename("GWh")


def sensitivity_table(weather, expected_gwh=EXPECTED_GWH, year=None, base=None):
    """One-at-a-time sensitivity around the baseline."""
    base = {**BASE, **(base or {})}
    grid = {
        "tilt": [15, 20, 25, 30, 35],
        "azimuth": [160, 170, 180, 190, 200],
        "dc_ac": [1.1, 1.2, 1.3],
        "loss_pct": [10, 12, 14, 16, 18],
        "albedo": [0.15, 0.25, 0.35],
        "n_el": [0.97, 0.975, 0.98],
        "irr_scale": [0.95, 1.0, 1.05],
    }
    ref = annual_gwh(run_yield(weather, **base), year)
    rows = []
    for name, values in grid.items():
        for v in values:
            gwh = annual_gwh(run_yield(weather, **{**base, name: v}), year)
            rows.append(dict(parameter=name, value=v, gwh=round(gwh, 2),
                             vs_baseline_pct=round(100 * (gwh / ref - 1), 2),
                             vs_expected_pct=round(100 * (gwh / expected_gwh - 1), 2)))
    return pd.DataFrame(rows), ref


def plot_monthly(monthly, expected_gwh, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(monthly.index.str[-2:], monthly.values)
    ax.set(title=f"Monthly generation, {monthly.sum():.1f} GWh a year "
                 f"(expected {expected_gwh:g})", xlabel="month", ylabel="GWh")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_hourly(ac, out, year=None):
    import matplotlib.pyplot as plt
    ac = ac[ac.index.year == year] if year else ac
    mw = ac / 1e6
    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
    prof = mw.groupby([mw.index.month, mw.index.hour]).mean().unstack(0)
    for m, label in [(1, "Jan"), (4, "Apr"), (7, "Jul"), (10, "Oct")]:
        if m in prof.columns:
            ax[0].plot(prof.index, prof[m], label=label)
    ax[0].set(title="Average hourly profile (local time)", xlabel="hour", ylabel="MW")
    ax[0].legend()
    yr = mw.index.year[0]
    week = mw[f"{yr}-06-15":f"{yr}-06-21"]
    ax[1].plot(week.index, week.values)
    ax[1].set(title=f"Hourly generation, 15-21 June {yr}", ylabel="MW")
    ax[1].tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_tornado(table, ref, out):
    import matplotlib.pyplot as plt
    rng = table.groupby("parameter")["gwh"].agg(["min", "max"])
    rng = rng.assign(span=rng["max"] - rng["min"]).sort_values("span")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(rng.index, rng["max"] - rng["min"], left=rng["min"])
    ax.axvline(ref, color="k", lw=1, label=f"baseline {ref:.1f} GWh")
    ax.set(title="Sensitivity of annual yield (range per parameter)", xlabel="GWh")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weather", required=True, help="hourly weather CSV (Open-Meteo columns)")
    ap.add_argument("--out-dir", default="solar_out")
    ap.add_argument("--expected-gwh", type=float, default=EXPECTED_GWH)
    ap.add_argument("--input-tz", default="UTC", help="time zone of naive timestamps")
    ap.add_argument("--center-hours", action="store_true",
                    help="shift timestamps -30 min (Open-Meteo irradiance is a preceding-hour mean)")
    ap.add_argument("--year", type=int, help="local calendar year to report (default: the data year)")
    ap.add_argument("--no-sensitivity", action="store_true")
    for k in ("tilt", "azimuth", "dc_ac", "loss_pct", "eta_inv", "albedo", "n_el"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=BASE[k])
    a = ap.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = {k: getattr(a, k) for k in
              ("tilt", "azimuth", "dc_ac", "loss_pct", "eta_inv", "albedo", "n_el")}

    w = prepare_weather(a.weather, input_tz=a.input_tz, center_hours=a.center_hours)
    ac = run_yield(w, **params)
    year = a.year or int(ac.index.year.value_counts().idxmax())
    total = annual_gwh(ac, year)
    print(f"Annual energy {year}: {total:.2f} GWh after electricity loss "
          f"(expected {a.expected_gwh:g} GWh, {100 * (total / a.expected_gwh - 1):+.1f}%)")

    monthly = monthly_energy(ac, year)
    monthly.to_csv(out / "monthly_generation.csv")
    (ac[ac.index.year == year] / 1e6).rename("MW").to_csv(out / "hourly_generation.csv")
    plot_monthly(monthly, a.expected_gwh, out / "monthly_generation.png")
    plot_hourly(ac, out / "hourly_generation.png", year)
    print(monthly.round(2).to_string())

    if not a.no_sensitivity:
        table, ref = sensitivity_table(w, a.expected_gwh, year, base=params)
        table.to_csv(out / "sensitivity.csv", index=False)
        plot_tornado(table, ref, out / "sensitivity_tornado.png")
        print(table.to_string(index=False))
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
