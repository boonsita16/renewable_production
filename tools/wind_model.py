"""Model hourly wind farm output with windpowerlib from an Open-Meteo weather CSV.

Turbine from the windpowerlib library:
    python wind_model.py --weather weather_Norddjurs.csv --name norddjurs \
        --turbine-type E-126/4200 --hub-height 135 --n-turbines 5 --roughness 0.1

Turbine that is not in the library (own power curve):
    python wind_model.py --weather weather_Norddjurs.csv --name norddjurs \
        --power-curve v136_4200_power_curve.csv --rotor-diameter 136 \
        --hub-height 112 --n-turbines 5 --roughness 0.1
  The power curve CSV has two columns: wind_speed (m/s) and power_kw.
  It must start at low wind speed with 0 kW and cover up to the cut-out speed.

Optional comparison with registered monthly production (CSV with columns
"month" as YYYY-MM and "mwh"):
    python wind_model.py ... --register register_norddjurs_2025.csv

Outputs (in --out-dir, default data/processed):
    <name>_hourly_power.csv     timestamp_utc, power_mw
    <name>_monthly_energy.csv   month, energy_mwh, capacity_factor
    <name>_monthly_compare.csv  only with --register

Month boundaries use local Danish time, so they match the register's months.
Wake losses are not modelled: output is one turbine times the turbine count.
"""
import argparse
from pathlib import Path

import pandas as pd
from windpowerlib import ModelChain, WindTurbine

LOCAL_TZ = "Europe/Copenhagen"


def load_weather(path, roughness_length):
    """Read the Open-Meteo CSV and return a windpowerlib weather DataFrame.

    Columns are a two-level MultiIndex (variable_name, height).
    Units: wind speed m/s, temperature K, pressure Pa.
    """
    raw = pd.read_csv(path, index_col="date")
    raw.index = pd.to_datetime(raw.index, utc=True)
    raw = raw.sort_index()
    if raw.index.has_duplicates:
        raise ValueError("Duplicate timestamps in the weather file.")
    if raw.isna().any().any():
        raise ValueError("Missing values in the weather file.")
    steps = raw.index.to_series().diff().dropna().unique()
    if len(steps) != 1 or steps[0] != pd.Timedelta("1h"):
        raise ValueError(f"Expected a regular hourly index, found steps: {steps}")

    weather = pd.DataFrame({
        ("wind_speed", 10): raw["wind_speed_10m"],
        ("wind_speed", 100): raw["wind_speed_100m"],
        ("temperature", 2): raw["temperature_2m"] + 273.15,   # degrees C to K
        ("pressure", 0): raw["surface_pressure"] * 100,       # hPa to Pa
        ("roughness_length", 0): roughness_length,
    }, index=raw.index)
    weather.columns = pd.MultiIndex.from_tuples(
        weather.columns, names=["variable_name", "height"])
    return weather


def load_power_curve(path):
    """Read a power curve CSV (wind_speed in m/s, power_kw) into windpowerlib format."""
    curve = pd.read_csv(path)
    missing = {"wind_speed", "power_kw"} - set(curve.columns)
    if missing:
        raise ValueError(f"Power curve file needs columns wind_speed and power_kw, missing: {missing}")
    curve = curve.sort_values("wind_speed").reset_index(drop=True)
    if curve["wind_speed"].duplicated().any() or curve.isna().any().any():
        raise ValueError("Power curve has duplicate wind speeds or missing values.")
    return pd.DataFrame({"value": curve["power_kw"] * 1000.0,        # kW to W
                         "wind_speed": curve["wind_speed"]})


def build_turbine(args):
    """Library turbine by name, or a custom turbine from a power curve file."""
    if args.power_curve:
        curve = load_power_curve(args.power_curve)
        nominal_w = (args.nominal_power_kw * 1000.0 if args.nominal_power_kw
                     else curve["value"].max())
        return WindTurbine(hub_height=args.hub_height, nominal_power=nominal_w,
                           power_curve=curve, rotor_diameter=args.rotor_diameter)
    return WindTurbine(turbine_type=args.turbine_type, hub_height=args.hub_height)


def run_wind_farm(weather, turbine, n_turbines):
    """Return (hourly power in MW, rated farm power in MW)."""
    mc = ModelChain(turbine).run_model(weather)
    power_mw = mc.power_output * n_turbines / 1e6          # W to MW
    rated_mw = turbine.nominal_power * n_turbines / 1e6 if turbine.nominal_power else None
    return power_mw.rename("power_mw"), rated_mw


def monthly_energy(power_mw, rated_mw):
    """Monthly energy in MWh (hourly MW x 1 h) by local calendar month."""
    local = power_mw.tz_convert(LOCAL_TZ)
    energy = local.resample("MS").sum().rename("energy_mwh")
    out = energy.to_frame()
    if rated_mw:
        hours = local.resample("MS").count()
        out["capacity_factor"] = energy / (rated_mw * hours)
    out.index = out.index.strftime("%Y-%m")
    out.index.name = "month"
    return out


def compare_with_register(monthly, register_path):
    df = pd.read_csv(register_path)
    df.columns = [c.strip().lower() for c in df.columns]
    val = next((c for c in ("mwh", "mwh_ac", "energy_mwh") if c in df.columns), df.columns[-1])
    months = df["month"].astype(str).str.strip()
    names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    if months.str[:3].str.lower().isin(names).all():          # Jan, Feb, ... (year taken from the model)
        year = monthly.index[0][:4]
        months = months.str[:3].str.lower().map(lambda m: f"{year}-{names.index(m) + 1:02d}")
    else:                                                      # 2025-01, 2025-01-01, 01/2025 ...
        months = pd.to_datetime(months).dt.strftime("%Y-%m")
    reg = pd.Series(df[val].values, index=months, name="registered_mwh")
    reg.index.name = "month"
    cmp = monthly[["energy_mwh"]].join(reg, how="inner")
    if cmp.empty:
        raise ValueError(f"No matching months. Model: {list(monthly.index[:3])}, register: {list(reg.index[:3])}")
    cmp["bias_mwh"] = cmp["energy_mwh"] - cmp["registered_mwh"]
    cmp["bias_pct"] = 100 * cmp["bias_mwh"] / cmp["registered_mwh"]
    print(cmp.round(1).to_string())
    mape = cmp["bias_pct"].abs().mean()
    corr = cmp["energy_mwh"].corr(cmp["registered_mwh"])
    total_bias = 100 * cmp["bias_mwh"].sum() / cmp["registered_mwh"].sum()
    print(f"Annual bias {total_bias:.1f}%, monthly MAPE {mape:.1f}%, correlation {corr:.3f}")
    return cmp


def main():
    p = argparse.ArgumentParser(description="Hourly wind farm model with windpowerlib.")
    p.add_argument("--weather", required=True, help="Open-Meteo hourly CSV")
    p.add_argument("--name", required=True, help="short farm name used in file names")
    p.add_argument("--turbine-type", help='windpowerlib library name, e.g. "E-126/4200"')
    p.add_argument("--power-curve", help="CSV with wind_speed (m/s) and power_kw, for a turbine not in the library")
    p.add_argument("--nominal-power-kw", type=float, help="rated power; default is the maximum of the power curve")
    p.add_argument("--rotor-diameter", type=float, help="metres (optional, used with --power-curve)")
    p.add_argument("--hub-height", type=float, required=True, help="metres")
    p.add_argument("--n-turbines", type=int, required=True)
    p.add_argument("--roughness", type=float, default=0.1,
                   help="roughness length in m (about 0.0002 offshore, 0.1 open farmland)")
    p.add_argument("--register", help="CSV with columns month (YYYY-MM) and mwh")
    p.add_argument("--out-dir", default="data/processed")
    args = p.parse_args()

    if bool(args.turbine_type) == bool(args.power_curve):
        p.error("give exactly one of --turbine-type or --power-curve")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    weather = load_weather(args.weather, args.roughness)
    turbine = build_turbine(args)
    power_mw, rated_mw = run_wind_farm(weather, turbine, args.n_turbines)
    monthly = monthly_energy(power_mw, rated_mw)

    hourly = power_mw.rename_axis("timestamp_utc").reset_index()
    hourly["timestamp_utc"] = hourly["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    hourly.to_csv(out_dir / f"{args.name}_hourly_power.csv", index=False)
    monthly.to_csv(out_dir / f"{args.name}_monthly_energy.csv")

    print(monthly.round(3).to_string())
    print(f"Annual energy: {monthly['energy_mwh'].sum():.0f} MWh")
    if rated_mw:
        print(f"Rated power: {rated_mw:.1f} MW, "
              f"annual capacity factor: {monthly['energy_mwh'].sum() / (rated_mw * len(power_mw)):.3f}")

    if args.register:
        cmp = compare_with_register(monthly, args.register)
        cmp.to_csv(out_dir / f"{args.name}_monthly_compare.csv")


if __name__ == "__main__":
    main()
