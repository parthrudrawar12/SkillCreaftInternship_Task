# Task 04 - US traffic accident analysis (run: python accident_analysis.py)
import matplotlib
matplotlib.use('Agg')

# # Task 04 – Traffic Accident Analysis
# **SkillCraft Technology – Data Science / Data Analytics**
# 
# Dataset: **US Accidents** (original Kaggle dataset, ~7.7 million records, 2016–2023)
# Link: https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
# 
# **Goal:** analyse accident data to find patterns related to **road conditions, weather and time of day**, and visualise **accident hotspots** and **contributing factors**.

import warnings; warnings.filterwarnings("ignore")
import os, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep")
os.makedirs("outputs", exist_ok=True)

def save(name):
    plt.tight_layout()
    plt.savefig(f"outputs/{name}.png", dpi=150)
    plt.close('all')

# ## 1. Load the data
# The full file is ~3 GB, so it is read in chunks and a **random sample** is kept (default 10% ≈ 770k rows) so it runs on a normal laptop.
# Set `SAMPLE_FRAC = 1.0` to use every row if you have enough RAM.

SAMPLE_FRAC = 0.10
RANDOM_STATE = 42

wanted = ["Severity", "Start_Time", "Start_Lat", "Start_Lng", "Distance(mi)", "City", "State",
          "Temperature(F)", "Humidity(%)", "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)",
          "Weather_Condition", "Amenity", "Bump", "Crossing", "Give_Way", "Junction", "No_Exit",
          "Railway", "Roundabout", "Station", "Stop", "Traffic_Calming", "Traffic_Signal",
          "Sunrise_Sunset"]

path = sorted(glob.glob("data/*.csv"))
assert path, "No CSV found in data/ - download the dataset first (see README)."
path = path[0]
header = pd.read_csv(path, nrows=0).columns
cols = [c for c in wanted if c in header]

parts = []
for chunk in pd.read_csv(path, usecols=cols, chunksize=500_000):
    parts.append(chunk.sample(frac=SAMPLE_FRAC, random_state=RANDOM_STATE) if SAMPLE_FRAC < 1 else chunk)
df = pd.concat(parts, ignore_index=True)
print("File :", path)
print("Rows kept:", len(df), "| Columns:", df.shape[1])
df.head()

# ## 2. Data cleaning

df.info()

miss = (df.isnull().mean() * 100).round(2)
miss[miss > 0].sort_values(ascending=False)

# --- time features
df["Start_Time"] = pd.to_datetime(df["Start_Time"], format="mixed", errors="coerce")
df = df.dropna(subset=["Start_Time", "Start_Lat", "Start_Lng"])
df["Year"] = df["Start_Time"].dt.year
df["Month"] = df["Start_Time"].dt.month
df["Hour"] = df["Start_Time"].dt.hour
df["DayOfWeek"] = df["Start_Time"].dt.day_name()
df["IsWeekend"] = df["Start_Time"].dt.dayofweek >= 5

def part_of_day(h):
    if 5 <= h < 12: return "Morning"
    if 12 <= h < 17: return "Afternoon"
    if 17 <= h < 21: return "Evening"
    return "Night"
df["PartOfDay"] = df["Hour"].map(part_of_day)

# --- weather: group the many raw labels into a few categories
def weather_group(w):
    if pd.isnull(w): return "Unknown"
    w = w.lower()
    if any(k in w for k in ["snow", "sleet", "ice", "freezing", "wintry", "hail"]): return "Snow/Ice"
    if any(k in w for k in ["rain", "drizzle", "shower", "thunder", "storm"]): return "Rain/Storm"
    if any(k in w for k in ["fog", "mist", "haze", "smoke", "dust", "sand"]): return "Fog/Haze"
    if "cloud" in w or "overcast" in w: return "Cloudy"
    if any(k in w for k in ["clear", "fair", "sunny"]): return "Clear"
    return "Other"
df["Weather"] = df["Weather_Condition"].map(weather_group)

# --- numeric weather: fill missing with median, cap impossible values
for c in ["Temperature(F)", "Humidity(%)", "Visibility(mi)", "Wind_Speed(mph)", "Precipitation(in)"]:
    if c in df:
        df[c] = df[c].fillna(df[c].median())
df["Visibility(mi)"] = df["Visibility(mi)"].clip(upper=20)
df["Wind_Speed(mph)"] = df["Wind_Speed(mph)"].clip(upper=100)

print("Duplicates removed:", df.duplicated().sum())
df = df.drop_duplicates()
df.shape

# ## 3. Overview

fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.countplot(x="Severity", data=df, ax=ax[0]); ax[0].set_title("Accidents by severity (1 = least, 4 = most)")
df["Year"].value_counts().sort_index().plot(kind="bar", ax=ax[1], color="#4c72b0"); ax[1].set_title("Accidents per year (sample)")
df["Month"].value_counts().sort_index().plot(kind="bar", ax=ax[2], color="#55a868"); ax[2].set_title("Accidents per month")
save("01_overview")

# ## 4. Time of day patterns

fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
hourly = df["Hour"].value_counts().sort_index()
ax[0].bar(hourly.index, hourly.values, color="#4c72b0")
ax[0].set_xticks(range(0, 24)); ax[0].set_xlabel("Hour of day"); ax[0].set_title("Accidents by hour (rush-hour peaks)")
order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
sns.countplot(x="DayOfWeek", data=df, order=order, ax=ax[1], color="#dd8452")
ax[1].set_title("Accidents by day of week"); ax[1].tick_params(axis="x", rotation=30)
save("02_time_patterns")

heat = df.pivot_table(index="DayOfWeek", columns="Hour", values="Severity", aggfunc="count").reindex(order)
plt.figure(figsize=(14, 4.5))
sns.heatmap(heat, cmap="YlOrRd"); plt.title("Accident count: day of week × hour")
save("03_day_hour_heatmap")

fig, ax = plt.subplots(1, 2, figsize=(13, 4))
if "Sunrise_Sunset" in df:
    sns.countplot(x="Sunrise_Sunset", data=df.dropna(subset=["Sunrise_Sunset"]), ax=ax[0]); ax[0].set_title("Day vs night")
sns.barplot(x="PartOfDay", y="Severity", data=df, order=["Morning", "Afternoon", "Evening", "Night"], errorbar=None, ax=ax[1])
ax[1].set_title("Average severity by part of day"); ax[1].set_ylim(1, 3)
save("04_day_night_severity")

# ## 5. Weather conditions

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
df["Weather"].value_counts().plot(kind="barh", ax=ax[0], color="#4c72b0"); ax[0].set_title("Accidents by weather group")
sns.barplot(x="Weather", y="Severity", data=df, errorbar=None, ax=ax[1], order=df.groupby("Weather")["Severity"].mean().sort_values().index)
ax[1].set_ylim(1, 3); ax[1].set_title("Average severity by weather"); ax[1].tick_params(axis="x", rotation=30)
save("05_weather")

df["VisBin"] = pd.cut(df["Visibility(mi)"], [-0.1, 1, 3, 6, 10, 20], labels=["<1", "1-3", "3-6", "6-10", "10+"])
df["TempBin"] = pd.cut(df["Temperature(F)"], [-100, 32, 50, 70, 90, 150], labels=["≤32°F", "32-50", "50-70", "70-90", "90+"])
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
sns.barplot(x="VisBin", y="Severity", data=df, errorbar=None, ax=ax[0]); ax[0].set_title("Severity vs visibility (mi)"); ax[0].set_ylim(1, 3)
sns.barplot(x="TempBin", y="Severity", data=df, errorbar=None, ax=ax[1]); ax[1].set_title("Severity vs temperature"); ax[1].set_ylim(1, 3)
sns.countplot(x="Month", hue="Weather", data=df[df["Weather"].isin(["Snow/Ice", "Rain/Storm", "Fog/Haze"])], ax=ax[2])
ax[2].set_title("Bad-weather accidents by month")
save("06_visibility_temperature")

# ## 6. Road conditions and contributing factors

road = [c for c in ["Junction", "Crossing", "Traffic_Signal", "Stop", "Give_Way", "Railway", "Roundabout",
                    "Station", "Amenity", "Bump", "No_Exit", "Traffic_Calming"] if c in df]
share = (df[road].astype(bool).mean() * 100).sort_values()
plt.figure(figsize=(8, 5))
share.plot(kind="barh", color="#c44e52"); plt.xlabel("% of accidents near this road feature")
plt.title("Road features present at accident location")
save("07_road_features")

sev = {c: df.loc[df[c].astype(bool), "Severity"].mean() - df.loc[~df[c].astype(bool), "Severity"].mean() for c in road}
sev = pd.Series(sev).sort_values()
plt.figure(figsize=(8, 5))
sev.plot(kind="barh", color=np.where(sev > 0, "#c44e52", "#55a868"))
plt.axvline(0, color="k", lw=.8); plt.xlabel("Avg severity: with feature − without feature")
plt.title("Which road features go with more/less severe accidents?")
save("08_road_feature_severity")

num = [c for c in ["Severity", "Temperature(F)", "Humidity(%)", "Visibility(mi)", "Wind_Speed(mph)",
                   "Precipitation(in)", "Distance(mi)", "Hour"] if c in df]
plt.figure(figsize=(8, 6))
sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation of numeric factors with severity")
save("09_correlation")

# ## 7. Accident hotspots

top_states = df["State"].value_counts().head(10)
top_cities = df["City"].value_counts().head(15)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
top_states[::-1].plot(kind="barh", ax=ax[0], color="#4c72b0"); ax[0].set_title("Top 10 states")
top_cities[::-1].plot(kind="barh", ax=ax[1], color="#dd8452"); ax[1].set_title("Top 15 cities")
save("10_top_states_cities")

# Hotspot map of the contiguous US (density of accident locations)
us = df[df["Start_Lat"].between(24, 50) & df["Start_Lng"].between(-125, -66)]
plt.figure(figsize=(13, 7))
hb = plt.hexbin(us["Start_Lng"], us["Start_Lat"], gridsize=140, bins="log", cmap="inferno", mincnt=1)
plt.colorbar(hb, label="log10(number of accidents)")
plt.title("Accident hotspots across the US"); plt.xlabel("Longitude"); plt.ylabel("Latitude")
save("11_hotspot_map_us")

# Zoom on the top 4 cities
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
for a, city in zip(ax.ravel(), top_cities.index[:4]):
    c = df[df["City"] == city]
    c = c[(c["Start_Lat"] - c["Start_Lat"].median()).abs() < 0.5]
    c = c[(c["Start_Lng"] - c["Start_Lng"].median()).abs() < 0.5]
    h = a.hexbin(c["Start_Lng"], c["Start_Lat"], gridsize=40, cmap="YlOrRd", mincnt=1)
    a.set_title(f"{city} ({len(c):,} accidents)")
save("12_city_hotspots")

# Optional interactive map (needs: pip install folium)
try:
    import folium
    from folium.plugins import HeatMap
    pts = us.sample(min(len(us), 30000), random_state=RANDOM_STATE)[["Start_Lat", "Start_Lng"]].values.tolist()
    m = folium.Map(location=[39.5, -98.35], zoom_start=4, tiles="CartoDB positron")
    HeatMap(pts, radius=8, blur=10).add_to(m)
    m.save("outputs/accident_heatmap.html")
    print("Interactive map saved: outputs/accident_heatmap.html")
except ImportError:
    print("folium not installed - skipping interactive map (optional).")

# ## 8. Key findings

peak = df["Hour"].value_counts().head(3).index.tolist()
print("Peak hours               :", sorted(peak))
print("Weekday vs weekend share : {:.0%} / {:.0%}".format(1 - df["IsWeekend"].mean(), df["IsWeekend"].mean()))
print("Most common weather group:", df["Weather"].value_counts().index[0])
print("Most severe weather group:", df.groupby("Weather")["Severity"].mean().idxmax())
print("Top state / city         :", top_states.index[0], "/", top_cities.index[0])
print("Most frequent road feature:", share.index[-1])

# **What to look for in your results (typical for US Accidents)**
# - **Time:** two clear rush-hour peaks (~7–9 AM and ~4–6 PM) on weekdays; far fewer accidents on weekends.
# - **Weather:** most accidents happen in *clear* weather simply because most driving does; but snow/ice, fog and low visibility are linked with higher severity.
# - **Road features:** junctions, traffic signals and crossings account for a large share of accidents.
# - **Hotspots:** accidents cluster around large metro areas and along major highways (e.g. California, Florida, Texas).
# 
# **Recommendations:** extra enforcement/signal timing at peak hours and junctions, winter-weather warnings, and targeted safety work in the top hotspot cities.
# 
# *(Confirm every figure with the output of your own run before quoting it in a report.)*
