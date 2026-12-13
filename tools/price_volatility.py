"""Price volatility by month and hour of day, for raw and/or hourly prices.

Input: a CSV (or DataFrame) whose index is a timestamp string, with a price column and a
bidding-zone column. Column names are configurable.

Command line:
    python price_volatility.py prices.csv                         # hourly prices only
    python price_volatility.py prices.csv --versions raw hourly   # both, named _raw and _hourly
    python price_volatility.py prices.csv --price-col da_price --zone-col zone --zones DK_1 DK_2

In a notebook:
    from price_volatility import analyse
    res = analyse(prices, price_col="price_eur_mwh", zone_col="bidding_zone",
                  versions={"raw": None, "hourly": "1h"}, out_dir="plots", show=True)
    res["hourly"]["by_month"]

Add report=True to analyse() to print the report (prices table, volatility by month and by
hour, saved plots), or call print_report(res) later.

`versions` maps a label to a resample rule: None keeps the original resolution (for example
15-minute prices), "1h" takes the hourly mean. The label is used in titles and file names.

Outputs (in --out-dir), for each label:
    price_volatility_<zone>_<label>.png, volatility_by_month_<label>.csv,
    volatility_by_hour_<label>.csv
"""
import argparse
from pathlib import Path

import pandas as pd

DEFAULT_VERSIONS = {"raw": None, "hourly": "1h"}


def load_prices(source, index_col=0):
    """Read a CSV path, or copy a DataFrame."""
    if isinstance(source, (str, Path)):
        return pd.read_csv(source, index_col=index_col)
    return source.copy()


def prepare(df, price_col="price_eur_mwh", zone_col="bidding_zone",
            tz="Europe/Copenhagen", resample=None):
    """String index -> local-time datetime index, then (optionally) the mean per period.

    Returns a long DataFrame with the columns: time, zone, price, month, hour.
    """
    missing = {price_col, zone_col} - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}; found {list(df.columns)}")
    df = df[[zone_col, price_col]].rename(columns={zone_col: "zone", price_col: "price"})
    # If the strings carry no UTC offset, they are treated as UTC.
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(tz)
    df.index.name = "time"
    df = df.sort_index()
    if resample:
        out = df.groupby("zone")["price"].resample(resample).mean().reset_index()
    else:
        out = df.reset_index()
    out["month"] = out["time"].dt.month
    out["hour"] = out["time"].dt.hour
    return out


def volatility_table(long_df, by):
    """Mean, std, range, 10-90% band and count of negative prices per group."""
    return (long_df.groupby(["zone", by])["price"]
            .agg(mean="mean", std="std", min="min", max="max",
                 p10=lambda s: s.quantile(.1), p90=lambda s: s.quantile(.9),
                 neg_periods=lambda s: (s < 0).sum())
            .round(2))


def plot_zone(long_df, zone, label, out_dir, show=False):
    import matplotlib.pyplot as plt

    g = long_df[long_df["zone"] == zone]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))

    g.boxplot(column="price", by="month", ax=ax[0], showfliers=False)
    ax[0].set(title=f"{zone} ({label}): price by month", xlabel="month", ylabel="EUR/MWh")

    q = g.groupby("hour")["price"].quantile([.1, .9]).unstack()
    mean = g.groupby("hour")["price"].mean()
    ax[1].plot(mean.index, mean, label="mean")
    ax[1].fill_between(q.index, q[0.1], q[0.9], alpha=.25, label="10-90%")
    ax[1].set(title=f"{label}: price by hour of day", xlabel="hour", ylabel="EUR/MWh")
    ax[1].legend()

    pv = g.pivot_table(index="month", columns="hour", values="price", aggfunc="mean")
    im = ax[2].imshow(pv, aspect="auto", origin="lower")
    ax[2].set(title=f"{label}: mean price, month x hour", xlabel="hour", ylabel="month")
    ax[2].set_yticks(range(len(pv.index)), pv.index)
    ax[2].set_xticks(range(0, len(pv.columns), 3), pv.columns[::3])
    fig.colorbar(im, ax=ax[2], label="EUR/MWh")

    fig.suptitle("")
    fig.tight_layout()
    path = Path(out_dir) / f"price_volatility_{zone}_{label}.png"
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return path


def analyse(source, price_col="price_eur_mwh", zone_col="bidding_zone", zones=None,
            tz="Europe/Copenhagen", versions=None, out_dir="plots", show=False,
            report=False):
    """Run the analysis for every version. Returns {label: {"by_month", "by_hour", "plots"}}."""
    versions = versions or {"hourly": "1h"}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_prices(source)
    results = {}
    for label, rule in versions.items():
        long_df = prepare(raw, price_col, zone_col, tz, rule)
        if zones:
            long_df = long_df[long_df["zone"].isin(zones)]
            if long_df.empty:
                raise ValueError(f"No data for zones {zones}")
        by_month = volatility_table(long_df, "month")
        by_hour = volatility_table(long_df, "hour")
        by_month.to_csv(out_dir / f"volatility_by_month_{label}.csv")
        by_hour.to_csv(out_dir / f"volatility_by_hour_{label}.csv")
        # the prices table at this resolution, in the original column names
        price_table = (long_df.rename(columns={"zone": zone_col, "price": price_col})
                       [["time", zone_col, price_col]])
        price_table.to_csv(out_dir / f"prices_{label}.csv", index=False)
        plots = [plot_zone(long_df, z, label, out_dir, show) for z in long_df["zone"].unique()]
        results[label] = {"prices": price_table, "by_month": by_month,
                          "by_hour": by_hour, "plots": plots}
    if report:
        print_report(results)
    return results


def print_report(results, head=5):
    """Print the report: prices table, volatility by month and by hour, and saved plots."""
    try:
        from IPython.display import display
    except ImportError:
        display = print
    for label, r in results.items():
        print(f"\n=== {label} ===")
        print(f"Prices table ({len(r['prices'])} rows), first {head}:")
        display(r["prices"].head(head))
        print("Volatility by month:")
        display(r["by_month"])
        print("Volatility by hour of day:")
        display(r["by_hour"])
        print("Saved plots:", *r["plots"], sep="\n  ")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", help="CSV with a timestamp index, a price column and a zone column")
    p.add_argument("--price-col", default="price_eur_mwh")
    p.add_argument("--zone-col", default="bidding_zone")
    p.add_argument("--zones", nargs="+", help="only these bidding zones")
    p.add_argument("--versions", nargs="+", choices=list(DEFAULT_VERSIONS), default=["hourly"],
                   help="raw = original resolution, hourly = hourly mean (default: hourly)")
    p.add_argument("--tz", default="Europe/Copenhagen", help="local time zone for month/hour")
    p.add_argument("--out-dir", default="plots")
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")          # command line: save files, never open windows
    res = analyse(a.csv, a.price_col, a.zone_col, a.zones, a.tz,
                  {v: DEFAULT_VERSIONS[v] for v in a.versions}, a.out_dir)
    print_report(res)


if __name__ == "__main__":
    main()
