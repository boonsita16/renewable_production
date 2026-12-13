"""Download ENTSO-E day-ahead prices for one or more bidding zones.

Command line:
    python download_da_prices.py --zones DK_1 --start 2025-01-01 --end 2025-12-31
    python download_da_prices.py --zones DK_1 DK_2 --start 2025-01-01 --end 2025-12-31 --hourly

From a notebook or another script:
    from download_da_prices import fetch_da_prices, save_csv
    df = fetch_da_prices(["DK_1"], "2025-01-01", "2025-12-31")
    save_csv(df, ["DK_1"], "2025-01-01", "2025-12-31")

The API token is read from the ENTSOE_API_KEY environment variable, or else from a
text file (--token-file, default: ../../entsoe-api.txt from the working directory).
Both start and end dates are inclusive. Timestamps are saved in UTC.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient

DEFAULT_TOKEN_FILE = Path.cwd().parent.parent / "entsoe-api.txt"
OUT_DIR = Path("data/raw")


def read_token(token_file=DEFAULT_TOKEN_FILE):
    token = os.environ.get("ENTSOE_API_KEY")
    if token:
        return token.strip()
    return Path(token_file).read_text(encoding="utf-8").strip()


def fetch_da_prices(zones, start, end, tz="Europe/Copenhagen", hourly=False,
                    token_file=DEFAULT_TOKEN_FILE):
    """Return a DataFrame with timestamp_utc, price_eur_mwh and bidding_zone.

    start and end are dates such as "2025-01-01"; the end day is included.
    hourly=True averages sub-hourly prices to hourly means.
    """
    client = EntsoePandasClient(api_key=read_token(token_file))
    start_ts = pd.Timestamp(start, tz=tz)
    # ENTSO-E treats end as exclusive. DateOffset keeps the local midnight on DST days.
    end_ts = pd.Timestamp(end, tz=tz) + pd.DateOffset(days=1)

    frames, failed = [], []
    for zone in zones:
        try:
            prices = client.query_day_ahead_prices(zone, start=start_ts, end=end_ts)
        except Exception as e:  # keep going so one bad zone does not lose the others
            print(f"Error fetching {zone}: {e}")
            failed.append(zone)
            continue

        prices = prices.tz_convert("UTC")
        steps = prices.index.to_series().diff().dropna()
        if (steps < pd.Timedelta("1h")).any():
            print(f"{zone}: some prices are sub-hourly (for example 15-minute). "
                  "Use --hourly if you need hourly values.")
        if hourly:
            prices = prices.resample("1h").mean()

        df_zone = prices.rename("price_eur_mwh").rename_axis("timestamp_utc").reset_index()
        df_zone["bidding_zone"] = zone
        frames.append(df_zone)
        print(f"{zone}: {len(df_zone)} rows")

    if not frames:
        raise RuntimeError(f"No data downloaded. Failed zones: {failed}")

    df = pd.concat(frames, ignore_index=True)
    # String timestamps in UTC are unambiguous and load cleanly into SQL.
    df["timestamp_utc"] = df["timestamp_utc"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return df


def save_csv(df, zones, start, end, out_dir=OUT_DIR):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"da_prices_{'_'.join(zones)}_{start}_{end}.csv"
    df.to_csv(path, index=False)
    return path


def main():
    parser = argparse.ArgumentParser(description="Download ENTSO-E day-ahead prices.")
    parser.add_argument("--zones", nargs="+", default=["DK_1"],
                        help="bidding zone codes, e.g. DK_1 DK_2 SE_3 NO_2")
    parser.add_argument("--start", default="2025-01-01", help="first day, YYYY-MM-DD")
    parser.add_argument("--end", default="2025-12-31", help="last day (included), YYYY-MM-DD")
    parser.add_argument("--tz", default="Europe/Copenhagen", help="time zone of start and end")
    parser.add_argument("--hourly", action="store_true", help="average sub-hourly prices to hourly")
    parser.add_argument("--token-file", default=str(DEFAULT_TOKEN_FILE))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    df = fetch_da_prices(args.zones, args.start, args.end, tz=args.tz,
                         hourly=args.hourly, token_file=args.token_file)
    path = save_csv(df, args.zones, args.start, args.end, out_dir=args.out_dir)
    print(df.head())
    print(f"Saved {len(df)} rows to {path}")


if __name__ == "__main__":
    main()
