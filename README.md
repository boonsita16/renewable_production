# renewable_production
Wind and solar production model, using windpowerlib and pvlib, validated against actuals.

The aim is to model an onshore wind farm, an offshore wind farm, and a solar farm with historical weather data and calculate annual yield. Then calculate the capture rate against the baseload price.

2025 Data sources:
1. ENTSO-E Transparency Platform: Day-ahead prices and wind and solar energy production (hourly and 15-min)
2. Open-Meteo historical API: Weather data (hourly)
3. Danish Energy Agency Master Data Register of Wind Turbines: Wind farm data and production data (monthly)

Selected wind and solar farms:
OFFSHORE WIND FARM
Name:  Norddjurs
Turbine model, count: SWT 3.6-120, 111
Lat, lon: 56.577906° N, 11.184753° E
2025 annual production (GWh): 1529.29
Nameplate capacity: 400 MW
https://en.wikipedia.org/wiki/Anholt_Offshore_Wind_Farm

ONSHORE WIND FARM
Name: Viborg
Turbine model, count: V136-4.2 MW, 3
Lat, lon: 56.370991° N, 9.442570° E
2025 annual production (GWh): 25.77
Vindpark Tolstrup in Viborg Municipality, which consists of 3 turbines (total installed capacity of 12.6 MW), operated by Eurowind Energy


SOLAR FARM
Name: Glejbjerg Solar Park
Capacity MW: 148.2
Module count: 238368
Inverter Counts: 572
Lat, lon: 55.5221, 8.8277
Expected annual production (GWh): 153
Tilt, azimuth, tracking assumption: 20, 180 (assume), fixed-tilt mounting system


# Wind and solar farms in Denmark: yield and day-ahead value, 2025

I investigated the yearly power yield from a model using only public weather data, and what that power is worth on the day-ahead market. So I modelled three farms for 2025 and priced the output with DK1 day-ahead prices.

| Farm | Size | Model |
|---|---|---|
| Solar, Glejbjerg | 148.2 MWp | pvlib |
| Offshore wind, Norddjurs | 111 turbines (Siemens SWT-3.6-120) | windpowerlib |
| Onshore wind, Viborg | 3 × Vestas V136-4.2 | windpowerlib |

Everything is in one notebook, `wind_solar_farms.ipynb`, and it reads top to bottom: weather, prices, solar, offshore, onshore, and a comparison of the three.

## What I found

**Solar.** The model gives 154.1 GWh for the year, 0.7% above the 153 GWh expected. That is a capacity factor of 11.9% on the panel capacity (14.2% on the inverter capacity), about 1,040 full-load hours. There is no measured production for this farm, so this is a plausibility check, not a validation. At day-ahead prices, the farm would have earned about 7.24 MEUR. It sold at 47.0 EUR/MWh when the average price was 81.1, a capture rate of 0.58. Solar produces when everyone's solar produces, so it sells into the cheap hours, called cannibalisation.

**Wind.** The first, uncalibrated models are too optimistic: the offshore farm is 26% above the monthly production data, and the onshore farm is 56% above. The shape over the year is right (the correlation is high), but the level is too high. I then tried two simple corrections, a wind-speed factor and a wake loss, and picked the pair that fits best. The numbers from the calibrated runs are printed in the notebook (sections 5 and 6).

**What I would not claim.** The two correction factors are fitted to just 12 monthly values, so they fix the yearly total but not the seasons. The error is largest in summer on both wind farms, which points to things the model does not have (maintenance, outages, curtailment, wake losses that depend on wind speed). Treat the factors as a level correction for 2025, not as a measured wind bias.

## How it works

1. **Weather.** Hourly ERA5 data from Open-Meteo for each farm. The files cover the local calendar year 2025, stored in UTC (2024-12-31 23:00 to 2025-12-31 22:00).
2. **Power.**
   - Solar: pvlib PVWatts with a fixed 20° tilt facing south, DC/AC ratio 1.2, 14% system losses, and 2.5% electricity loss after the meter.
   - Wind: one windpowerlib model run with the farm's weather, multiplied by the number of turbines. The wind is taken from the weather height closest to hub height (100 m) and scaled with a logarithmic profile.
3. **Check against production data.** Monthly model energy against the monthly production I had for each wind farm: annual bias, monthly MAPE and correlation.
4. **Value.** Hourly power times the hourly DK1 day-ahead price. I report revenue, captured price, baseload price, capture rate and what switching off at negative prices would add. The 15-minute prices (since October 2025) are averaged to hourly to match the weather.

## What is in the folder

```
wind_solar_farms.ipynb     the whole analysis
weather_fetch.py           download hourly weather from Open-Meteo
weather_check.py           check a weather file for gaps and missing values
weather_plots.py           plots of the weather data
download_da_prices.py      download day-ahead prices from ENTSO-E
price_volatility.py        price volatility by month and hour of day
solar_model.py             the solar model and a sensitivity table, also usable from the command line
wind_model.py              wind farm model and the comparison with production data
wind_farm_layout.py        turbine coordinates, calibration sweep and farm run
data/                      raw prices, turbine coordinates and monthly production files
```

## Running it

```
conda create -n windsolar python=3.11
conda activate windsolar
pip install pandas numpy plotly matplotlib seaborn pvlib windpowerlib entsoe-py openmeteo-requests requests-cache retry-requests
jupyter lab
```

- **Weather:** put the three weather CSV files next to the notebook, or run the commented `fetch_weather` lines in section 2 (needs internet).
- **Prices:** `download_da_prices.py` needs an ENTSO-E API token, either in the `ENTSOE_API_KEY` environment variable or in a text file (see the top of the script).
- **Turbine power curve:** the V136-4.2 curve (`v136_4200_power_curve.csv`) comes from a Vestas document marked as restricted, so it is not in this repository. You need your own copy with the columns `wind_speed` (m/s) and `power_kw`.
- Run all cells from the top. Section 3 defines the helper functions that the later sections use.

## Limits

- The value is **gross day-ahead revenue only**: no balancing or imbalance cost, grid tariffs, PPA or subsidies, and no operating cost.
- The solar farm location is approximate (Vejen municipality), and the tilt, azimuth, DC/AC ratio and losses are assumptions.
- ERA5 is a grid of about 25 km, so every farm gets one weather series. The turbine layout only gives the number of turbines.
- The wake loss is one flat percentage, not a layout-based wake model.

## What I would do next

- Replace the flat wake loss with a layout-based one (for example PyWake).
- Get independent corrections: wind bias against measurements or the Global Wind Atlas, availability from outage data.
- Test the calibration on another year instead of the same 12 months.
- Add a battery or storage case for the solar farm, since a capture rate of 0.58 shows what the cheap midday hours cost it.

