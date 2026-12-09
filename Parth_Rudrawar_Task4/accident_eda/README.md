# Task 04 – Traffic Accident Analysis – SkillCraft Technology

**Dataset (original Kaggle):** US Accidents – https://www.kaggle.com/datasets/sobhanmoosavi/us-accidents
Download the CSV into `data/` (about 3 GB; the code samples 10% by default so it runs on a normal laptop).

## Run
```bash
pip install -r requirements.txt
jupyter notebook Accident_Analysis.ipynb     # or: python accident_analysis.py
```
Charts (and an optional interactive heatmap `accident_heatmap.html`) are saved to `outputs/`.

## Covers
- Cleaning: time parsing, weather grouping, missing values, duplicates
- Time of day: hour, weekday, day vs night, heatmap
- Weather: weather group, visibility, temperature vs frequency and severity
- Road conditions: junctions, signals, crossings etc. – share and severity effect
- Hotspots: top states and cities, US hexbin map, city zoom maps, folium heatmap
- Key findings and recommendations
