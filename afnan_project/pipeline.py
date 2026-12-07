
# import libraries
#
from __future__ import annotations


import csv
import json
import re
import shutil
import sqlite3
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data"
REF = ROOT / "reference"
DB_PATH = DATA / "nyc_infrastructure.sqlite"
SCHEMA_PATH = ROOT / "schema.sql"

sqlite3.register_adapter(np.int64, int)
sqlite3.register_adapter(np.int32, int)
sqlite3.register_adapter(np.float64, float)

OPEN_311 = "2022-01-01T00:00:00"
FIRST_WEEK = "2022-01-03"

PAGE_SIZE = 50_000

BOROUGH_CODE = {
    "MANHATTAN": 1,
    "BRONX": 2,
    "BROOKLYN": 3,
    "QUEENS": 4,
    "STATEN ISLAND": 5,
}
BOROUGH_NAME = {
    1: "Manhattan",
    2: "Bronx",
    3: "Brooklyn",
    4: "Queens",
    5: "Staten Island",
}

COMPLAINT_TYPES = [
    "Street Condition",
    "Sidewalk Condition",
    "Highway Condition",
    "Street Light Condition",
    "Traffic Signal Condition",
    "Curb Condition",
    "Bridge Condition",
    "Street Sign - Damaged",
    "Street Sign - Dangling",
    "Street Sign - Missing",
]

TYPE_GROUPS = {
    "Street Condition": "Street Condition",
    "Sidewalk Condition": "Sidewalk Condition",
    "Highway Condition": "Highway Condition",
    "Street Light Condition": "Street Light Condition",
    "Traffic Signal Condition": "Traffic Signal Condition",
    "Curb Condition": "Curb Condition",
    "Bridge Condition": "Bridge Condition",
    "Street Sign - Damaged": "Street Sign",
    "Street Sign - Dangling": "Street Sign",
    "Street Sign - Missing": "Street Sign",
}

GROUP_ORDER = [
    "Street Condition", 
    "Sidewalk Condition", 
    "Highway Condition",
    "Curb Condition", 
    "Bridge Condition",
    "Street Light Condition",
    "Traffic Signal Condition",
    "Street Sign",
]

COUNT_FEATURES = [
    "weekofyear",
    "borough_code",
    "freeze_thaw_days",
    "precip",
    "snow",
    "share_fair_or_poor",
    "population",
    "lag52_filled",

]

BOOST_FEATURES = COUNT_FEATURES + [
    "lag1",
    "lag2",
    "lag4",
    "roll4",
    "boro_cd",
    "type_code",
    "month",
]

UNFIXED_FEATURES = [
    "type_code",
    "is_pothole",
    "borough_code",
    "share_fair_or_poor",
    "month",
    "freeze_thaw_days",
    "precip",
    "backlog",
]

def _download(url, dest, timeout: int = 240, progress=False): # download data from the web
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".part")

    for _ in range(5): 
        try: 
            request = urllib.request.Request(url, headers={"User-Agent": "cs210-nyc-infrastructure"})
            with urllib.request.urlopen(request, timeout=timeout) as response, temp.open("wb") as handle:
                if progress:
                    lines = 0
                    next_report = 1_000
                    while True:
                        chunk = response.read(64 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                        lines += chunk.count(b"\n")
                        while lines >= next_report:
                            print(f"requests311: {next_report:,} lines received", flush=True)
                            next_report += 1_000
                else:
                    shutil.copyfileobj(response, handle)
            temp.replace(dest)
            return
        except Exception as error: 
            time.sleep(2 ** _)
    raise RuntimeError(f"Download failed for {url[:120]}: {error}")

def _csv_rows(path: Path) -> int: # count the number of rows in a CSV file
    with path.open(newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        return sum(1 for _ in reader)

def _download_pages(kind, url_for_offset, where, header_token) -> list[Path]: # download pages from the web
    done = DATA / f"{kind}.done"
    if done.exists(): 
        pages = sorted(DATA.glob(f"{kind}_*.csv"))
        print(f"{kind}: using {len(pages)} cached pages")
        return pages
    pages = []
    for page in range(40): 
        path = DATA / f"{kind}_{page:03d}.csv"
        offset = page * PAGE_SIZE
        if path.exists(): 
            first = path.open().readline()
            rows = _csv_rows(path) if header_token in first else 0
            if rows >= PAGE_SIZE:
                pages.append(path)
                continue
        print(f"{kind}: downloading page {page + 1}")
        _download(url_for_offset(where, offset), path, progress=(kind == "requests311"))
        first = path.open().readline()
        if header_token not in first:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"{kind} page {page} was not a CSV")
        rows = _csv_rows(path)
        print(f"{kind}: page {page + 1} has {rows:,} rows")
        pages.append(path)
        if rows < PAGE_SIZE:
            done.write_text(str(page + 1))
            return pages
    raise RuntimeError(f"{kind} did not finish within 40 pages")



def parse_population_text(text: str) -> pd.DataFrame: # parse the population text file
    cleaned = text.replace("\f", "\n")
    chunks = re.split(r"(?=(?:Bronx|Brooklyn|Manhattan|Queens|Staten Island) Community District \d+)", cleaned)
    rows = []

    for chunk in chunks: 
        match = re.match(r"\s*(Bronx|Brooklyn|Manhattan|Queens|Staten Island) Community District (\d+)", chunk)
        if not match: 
            continue
        borough = match.group(1)
        number = int(match.group(2))
        age = chunk.split("MUTUALLY")[0]
        line = next((ln for ln in age.splitlines() if ln.strip().startswith("Total population")), None)
        if line is None:
            continue
        numbers = re.findall(r"\d{1,3}(?:,\d{3})+", line)
        if len(numbers) < 2:
            continue
        population = int(numbers[1].replace(",", ""))
        code = BOROUGH_CODE[borough.upper()]
        rows.append(
            {
                "boro_cd": code * 100 + number,
                "borough_code": code,
                "district_number": number,
                "population": population,
            }
        )

    return pd.DataFrame(rows).drop_duplicates("boro_cd")

def url_offset_pavement(where: str, offset: int) -> str: # create the URL for the pavement data
        query = urllib.parse.urlencode({ 
            "$select": "boroughname,systemrating,locationgeometry_stlength,inspection",
            "$where": where,
            "$limit": PAGE_SIZE,
            "$offset": offset,
        })
        return "https://data.cityofnewyork.us/resource/6yyb-pb25.csv?" + query

def url_offset_311(where: str, offset: int) -> str: # create the URL for the 311 data
        query = urllib.parse.urlencode(
            {
                "$select": ",".join(
                    [
                        "unique_key",
                        "created_date",
                        "closed_date",
                        "due_date",
                        "agency",
                        "agency_name",
                        "complaint_type",
                        "descriptor",
                        "status",
                        "community_board",
                        "borough",
                        "latitude",
                        "longitude",
                        "incident_zip",
                        "cross_street_1",
                        "cross_street_2",
                    ]
                ),
                "$where": where,
                "$order": "unique_key",
                "$limit": PAGE_SIZE,
                "$offset": offset,
            }
        )
        return "https://data.cityofnewyork.us/resource/erm2-nwe9.csv?" + query

def load_sources(): 
    """ Download weather, districts, population, pavement, and 311"""

    DATA.mkdir(parents=True, exist_ok=True)
    REF.mkdir(parents=True, exist_ok=True)

    # Download weather data
    dest = DATA / "weather.json"

    if not dest.exists(): 
        end = (pd.Timestamp.now(tz="America/New_York") - pd.Timedelta(days=1)).date() 
        last_error = None
        for _ in range(5): 
            query = urllib.parse.urlencode(
                {
                    "latitude": "40.7829",
                    "longitude": "-73.9654",
                    "start_date": "2021-01-01",
                    "end_date": end.isoformat(),
                    "daily": "temperature_2m_min,temperature_2m_max,precipitation_sum,snowfall_sum",
                    "temperature_unit": "fahrenheit",
                    "timezone": "America/New_York",
                }
            )
            url = "https://archive-api.open-meteo.com/v1/archive?" + query
            try: 
                print(f"weather: downloading Central Park daily series through {end.isoformat()}")
                _download(url, dest, timeout=120) 
                break 
            except Exception as error: 
                last_error = error
                dest.unlink(missing_ok=True)
                end = end - pd.Timedelta(days=2).to_pytimedelta() # push end back by 2 days
    
        if not dest.exists(): 
            raise RuntimeError(f"Weather download failed: {last_error}")
        
    payload = json.loads(dest.read_text())
    daily = payload["daily"]
    weather_frame = pd.DataFrame(
        {
            "weather_date": daily["time"],
            "tmin": daily["temperature_2m_min"],
            "tmax": daily["temperature_2m_max"],
            "precip": daily["precipitation_sum"],
            "snow": daily["snowfall_sum"],
        }
    )
    weather_frame["freeze_thaw"] = ((weather_frame["tmin"] < 32) & (weather_frame["tmax"] > 32)).astype(int)

    # Download districts data
    dest = DATA / "districts.geojson"
    if not dest.exists(): 
        print("districts: downloading community district boundaries")
        _download("https://data.cityofnewyork.us/resource/5crt-au7u.geojson?$limit=100", dest, timeout=120)
    districts_payload = json.loads(dest.read_text())


    # Download population data
    dest = REF / "nyc-cd-decennial-2020-2010.pdf"

    if not dest.exists(): 
        raise FileNotFoundError(f"Missing census profile PDF at {dest}")
    text_path = DATA / "population.txt"
    DATA.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        ["pdftotext", "-layout", str(dest), str(text_path)],
        check=True,
        capture_output=True,
    )

    population_frame = parse_population_text(text_path.read_text(errors="replace"))

    if len(population_frame) != 59:
        raise RuntimeError(f"Expected 59 community districts in the census profile, found {len(population_frame)}")
    bronx_1 = int(population_frame.loc[population_frame["boro_cd"] == 201, "population"].iloc[0])
    if bronx_1 != 100929: # check to see if parsing correctly parsed Bronx data
        raise RuntimeError(f"Bronx Community District 1 parsed as {bronx_1}, expected 100929")

    # Download pavement data
    where = "systemrating > 0 AND ismultipass='0'" # has to be rated
    pavement_pages = _download_pages("pavement", url_offset_pavement, where, "boroughname")
    
    # Download 311 data
    complaints = ", ".join("'" + name.replace("'", "''") + "'" for name in COMPLAINT_TYPES)
    where = f"created_date >= '{OPEN_311}' AND complaint_type in ({complaints})"    

    request_pages = _download_pages("requests311", url_offset_311, where, "unique_key")

    return weather_frame, districts_payload, population_frame, pavement_pages, request_pages

def community_board(value):  # map '12 MANHATTAN' to boro_cd 112. Unspecified boards return None.
    if not value: return None

    text = re.sub(r"\s+", " ", str(value).strip().upper())
    match = re.match(r"^(\d{1,2})\s+([A-Z ]+)$", text)

    if not match:
        return None

    number = int(match.group(1))
    borough = match.group(2).strip()
    if borough not in BOROUGH_CODE or not 1 <= number <= 18:
        return None
    return BOROUGH_CODE[borough] * 100 + number


def convert_timestamp(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", format="mixed") # convert into real timestamp data


def week_start(timestamps): 
    return timestamps.dt.to_period("W-SUN").dt.start_time.dt.normalize() # start time = Monday of that week

def last_complete_monday(max_created): # find the last complete Monday
    start = week_start(pd.Series([max_created])).iloc[0]
    if max_created.normalize() < start + pd.Timedelta(days=6):
        return start - pd.Timedelta(days=7)
    return start

def calendar_weeks(last_monday): # create a list of weeks
    weeks = pd.date_range(FIRST_WEEK, last_monday, freq="W-MON")
    return [week.strftime("%Y-%m-%d") for week in weeks]

def make_weekly_weather(daily): # create a weekly weather frame
    frame = daily.copy()
    frame["weather_date"] = pd.to_datetime(frame["weather_date"])
    frame["week_start"] = week_start(frame["weather_date"]).dt.strftime("%Y-%m-%d")
    grouped = frame.groupby("week_start", as_index=False).agg(
        freeze_thaw_days=("freeze_thaw", "sum"),
        precip=("precip", "sum"),
        snow=("snow", "sum"),
        tmin_avg=("tmin", "mean"),
        days_observed=("weather_date", "count"),
    )
    grouped["weather_source"] = "central_park_observed"
    return grouped

def add_seasonal_weather(weekly, future_weeks):

    # Copy last year's week onto a future week the archive does not cover yet.
    frame = weekly.set_index("week_start")
    for week in future_weeks:
        if week in frame.index and int(frame.at[week, "days_observed"]) >= 7:
            continue
        prior = (pd.Timestamp(week) - pd.Timedelta(days=364)).strftime("%Y-%m-%d")
        if prior not in frame.index:
            continue
        copied = frame.loc[prior].copy()
        copied["weather_source"] = "seasonal_prior_year"
        frame.loc[week] = copied
    return frame.reset_index()

def round_coordinates(value): # round the coordinates to 5 decimal places
    if isinstance(value, list):
        if value and isinstance(value[0], (int, float)) and not isinstance(value[0], bool):
            return [round(float(item), 5) for item in value]
        return [round_coordinates(item) for item in value]
    return value

def norm_street(value): # normalize the street names
    if value is None or pd.isna(value):
        return None
    text = re.sub(r"\s+", " ", str(value).upper().strip())
    if text in {"", "N/A", "NA", "NONE", "UNKNOWN", ".", "-", "NULL"} or len(text) < 2:
        return None
    return text[:80]

def short_text(value): # shorten the text to 80 characters
    if value is None or pd.isna(value): 
        return None

    text = str(value).strip()
    if text == "" or text.lower() == "nan":
        return None
    return text[:80]

def mark_came_back(frame): # Flag a request when the same cross streets had a close in the prior 90 days.
    flag = np.zeros(len(frame), dtype=np.int64)
    work = frame.loc[:, ["borough_code", "type_group", "cross_street_1", "cross_street_2", "created_at", "closed_at"]].copy()
    work["_i"] = np.arange(len(frame))
    work = work.dropna(subset=["cross_street_1", "cross_street_2", "created_at"])
    if work.empty:
        return flag
    ninety = np.timedelta64(90, "D")
    grouped = work.groupby(["borough_code", "type_group", "cross_street_1", "cross_street_2"], sort=False)
    for _, group in grouped:
        if len(group) < 2:
            continue 

        group = group.sort_values("created_at")
        created = group["created_at"].to_numpy()
        closed = group["closed_at"].to_numpy()
        closed_ok = np.sort(closed[~pd.isna(closed)])
        if closed_ok.size == 0:
            continue
        low = np.searchsorted(closed_ok, created - ninety, side="right")
        high = np.searchsorted(closed_ok, created, side="left")
        hit = high > low
        if hit.any():
            flag[group["_i"].to_numpy()[hit]] = 1
    return flag

def share(band, total, group): # calculate the share of a band
    return float(group.loc[group["band"] == band, "length_ft"].sum()) / total
    
def rating_band(rating): # map the rating to a band
    if rating is None: 
        return None
    if rating >= 8: 
        return "good"
    if rating >=4: 
        return "fair"
    if rating > 0:
        return "poor"
    return None

def clean_sources(weather, districts, population, pavement_pages, request_pages): 
    
    # prepare complaints  
    print(f"Reading {len(request_pages)} request pages")
    request_frames = [pd.read_csv(path, dtype=str) for path in request_pages]
    stacked_requests = pd.concat(request_frames, ignore_index=True)
    audit = {"downloaded": len(stacked_requests)}

    # remove duplicates
    stacked_requests = stacked_requests.drop_duplicates("unique_key")
    audit["duplicates_removed"] = audit["downloaded"] - len(stacked_requests)

    # convert timestamps
    stacked_requests["created_at"], stacked_requests["closed_at"], stacked_requests["due_at"] = convert_timestamp(stacked_requests["created_date"]), convert_timestamp(stacked_requests["closed_date"]), convert_timestamp(stacked_requests["due_date"])
    bad_dates = int(stacked_requests["created_at"].isna().sum())
    stacked_requests = stacked_requests.loc[stacked_requests["created_at"].notna()].copy()
    audit["bad_created_date"] = bad_dates

    # map complaint types
    stacked_requests["type_group"] = stacked_requests["complaint_type"].map(TYPE_GROUPS)
    unknown_vals = int(stacked_requests["type_group"].isna().sum())
    stacked_requests = stacked_requests.loc[stacked_requests["type_group"].notna()].copy()
    audit["unknown_type"] = unknown_vals

    # map community board to boro_cd
    stacked_requests["boro_cd"] = stacked_requests["community_board"].map(community_board)
    audit["unspecified_district"] = int(stacked_requests["boro_cd"].isna().sum())
    stacked_requests = stacked_requests.loc[stacked_requests["boro_cd"].notna()].copy()
    stacked_requests["boro_cd"] = stacked_requests["boro_cd"].astype(int)
    stacked_requests["borough_code"] = stacked_requests["boro_cd"] // 100

    # map weeks starting on Mondays
    stacked_requests["week_dt"] = week_start(stacked_requests["created_at"])
    stacked_requests["week_start"] = stacked_requests["week_dt"].dt.strftime("%Y-%m-%d")

    stacked_requests["is_pothole"] = stacked_requests["descriptor"].fillna("").str.upper().str.contains("POTHOLE").astype(int)

    # map cross streets
    stacked_requests["cross_street_1"] = stacked_requests["cross_street_1"].map(norm_street)
    stacked_requests["cross_street_2"] = stacked_requests["cross_street_2"].map(norm_street)

    stacked_requests["latitude"] = pd.to_numeric(stacked_requests["latitude"], errors="coerce")
    stacked_requests["longitude"] = pd.to_numeric(stacked_requests["longitude"], errors="coerce")

    stacked_requests["descriptor"] = stacked_requests["descriptor"].fillna("").str.slice(0, 120)
    stacked_requests["descriptor"] = stacked_requests["descriptor"].where(stacked_requests["descriptor"].str.len() > 0, None)

    for column in ("agency", "agency_name", "status", "incident_zip"):
        stacked_requests[column] = stacked_requests[column].map(short_text)
    print("flagging came-back complaints")

    # flag came-back complaints
    stacked_requests["came_back"] = mark_came_back(stacked_requests)

    audit["came_back"] = int(stacked_requests["came_back"].sum())
    audit["kept"] = int(len(stacked_requests))
    

    # clean pavement data
    pavement_frame = pd.concat([pd.read_csv(path) for path in pavement_pages], ignore_index=True)

    pavement_frame["rating"] = pd.to_numeric(pavement_frame["systemrating"], errors="coerce")
    pavement_frame["length_ft"] = pd.to_numeric(pavement_frame["locationgeometry_stlength"], errors="coerce")

    pavement_frame = pavement_frame.loc[(pavement_frame["rating"] > 0) & (pavement_frame["length_ft"] > 0)].copy()

    # map rating bands
    pavement_frame["band"] = pavement_frame["rating"].map(rating_band)
    pavement_frame["borough_code"] = pavement_frame["boroughname"].str.upper().map(BOROUGH_CODE)
    pavement_frame = pavement_frame.loc[pavement_frame["borough_code"].notna() & pavement_frame["band"].notna()].copy()
    pavement_frame["inspection"] = pd.to_datetime(pavement_frame["inspection"], errors="coerce")
    street_rows = []

    for code, group in pavement_frame.groupby("borough_code"):
        total = float(group["length_ft"].sum())
        street_rows.append({
             "borough_code": int(code),
             "miles_rated": total / 5280.0,
             "mean_rating": float(np.average(group["rating"], weights=group["length_ft"])),
             "share_good": share("good", total, group),
             "share_fair": share("fair", total, group),
             "share_poor": share("poor", total, group),
             "share_fair_or_poor": share("fair", total, group) + share("poor", total, group),
             "newest_inspection": group["inspection"].max().strftime("%Y-%m-%d"),
             "segment_count": int(len(group)),
             "grain": "borough",
        })

    pavement = pd.DataFrame(street_rows)

    # One row per community district. Parks and airports (district number above 18) are left out.
    population_by_cd = population.set_index("boro_cd")
    district_rows = []


    for feature in districts["features"]:
        props = feature["properties"]
        boro_cd = int(props.get("boro_cd") or props.get("BoroCD"))
        borough_code, number = boro_cd // 100, boro_cd % 100

        if borough_code not in BOROUGH_NAME or not 1 <= number <= 18 or boro_cd not in population_by_cd.index:
            continue

        shape_area = float(props["shape_area"]) if props.get("shape_area") not in(None, "") else None
        pop = int(population_by_cd.at[boro_cd, "population"])
        density = pop / (shape_area / 27_878_400.0) if pop and shape_area else None # population density per area
        
        district_rows.append({
            "boro_cd": boro_cd,
            "borough_code": borough_code,
            "district_number": number,
            "district_name": f"{BOROUGH_NAME[borough_code]} CD {number}",
            "shape_area": shape_area,
            "population": pop,
            "pop_vintage": "2020 Census, NYC DCP Population Division, September 2021",
            "density_per_sq_mi": density,
            "geometry": json.dumps(round_coordinates(feature["geometry"])),
        })

    districts_frame = pd.DataFrame(district_rows) # gather district data 

    before = len(stacked_requests)
    stacked_requests = stacked_requests.loc[stacked_requests["boro_cd"].isin(districts_frame["boro_cd"])].copy()

    audit["district_not_in_map"] = before - len(stacked_requests)

    agencies = (
        stacked_requests.loc[stacked_requests["agency"].notna(), ["agency", "agency_name"]]
        .drop_duplicates("agency")
    )

    last_monday = last_complete_monday(stacked_requests["created_at"].max())

    weeks = calendar_weeks(last_monday)
    if len(weeks) <= 16:
        raise RuntimeError("Not enough complete weeks to hold out 12 weeks and train")

    # generate future weeks 
    future_weeks = [
        (pd.Timestamp(weeks[-1]) + pd.Timedelta(days=7 * step)).strftime("%Y-%m-%d")
        for step in range(1, 5)
    ]

    weekly = add_seasonal_weather(make_weekly_weather(weather), future_weeks)

    return stacked_requests, audit, pavement, districts_frame, weather, weekly, weeks, future_weeks, agencies

def insert_frame(conn, sql, frame, columns):
    # insert all of the frames into our sqlite datbase 
    if frame.empty:
        return
    cursor = conn.cursor()
    for start in range(0, len(frame), 20_000):
        part = frame.iloc[start:start + 20_000][columns]
        values = part.to_numpy(dtype=object)
        values = np.where(pd.isna(values), None, values)
        cursor.executemany(sql, values.tolist())
    conn.commit()

# update the complaint table to set the left_unfixed column
UNFIXED_SQL = """
UPDATE complaint
SET left_unfixed = CASE
  WHEN closed_at IS NOT NULL AND closed_at < created_at THEN NULL
  WHEN closed_at IS NOT NULL AND due_at IS NOT NULL AND closed_at > due_at THEN 1
  WHEN closed_at IS NOT NULL AND due_at IS NOT NULL THEN 0
  WHEN closed_at IS NOT NULL AND closed_at > datetime(created_at, '+14 days') THEN 1
  WHEN closed_at IS NOT NULL THEN 0
  WHEN due_at IS NOT NULL AND due_at < ? THEN 1
  WHEN due_at IS NULL AND datetime(created_at, '+14 days') < ? THEN 1
  ELSE NULL
END
"""

# update the complaint table to set the hours_to_close column
HOURS_SQL = """
UPDATE complaint
SET hours_to_close = ROUND((julianday(closed_at) - julianday(created_at)) * 24, 2)
WHERE closed_at IS NOT NULL
  AND closed_at >= created_at
"""

# insert into the weekly_demand table
WEEKLY_SQL = """
INSERT INTO weekly_demand (
  boro_cd, complaint_type, week_start, complaint_count, rate_per_10k, unfixed_count, came_back_count
)
SELECT
  d.boro_cd,
  g.complaint_type,
  c.week_start,
  COALESCE(a.complaint_count, 0),
  CASE
    WHEN d.population > 0 THEN COALESCE(a.complaint_count, 0) * 10000.0 / d.population
  END,
  COALESCE(a.unfixed_count, 0),
  COALESCE(a.came_back_count, 0)
FROM community_district AS d
CROSS JOIN type_group_list AS g
CROSS JOIN week_calendar AS c
LEFT JOIN (
  SELECT
    boro_cd,
    type_group AS complaint_type,
    week_start,
    COUNT(*) AS complaint_count,
    COALESCE(SUM(left_unfixed), 0) AS unfixed_count,
    COALESCE(SUM(came_back), 0) AS came_back_count
  FROM complaint
  GROUP BY boro_cd, type_group, week_start
) AS a
  ON a.boro_cd = d.boro_cd
 AND a.complaint_type = g.complaint_type
 AND a.week_start = c.week_start
"""

def push_database(complaints, audit, pavement, districts, daily_weather, weekly_weather, weeks, future_weeks, agencies):
    # future_weeks is already stored on weekly_weather.
    DATA.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA_PATH.read_text()) # create the tables in the database

    conn.executemany(
        "INSERT INTO borough (borough_code, borough_name) VALUES (?, ?)",
        list(BOROUGH_NAME.items()),
    )
    insert_frame(
        conn,
        """
        INSERT INTO community_district (
          boro_cd, borough_code, district_number, district_name, shape_area,
          population, pop_vintage, density_per_sq_mi, geometry
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        districts,
        [
            "boro_cd", "borough_code", "district_number", "district_name", "shape_area",
            "population", "pop_vintage", "density_per_sq_mi", "geometry",
        ],
    )
    conn.executemany(
        "INSERT INTO agency (agency_code, agency_name) VALUES (?, ?)",
        list(agencies.itertuples(index=False, name=None)),
    )
    conn.executemany(
        "INSERT INTO complaint_type (complaint_type, type_group) VALUES (?, ?)",
        list(TYPE_GROUPS.items()),
    )
    conn.executemany(
        "INSERT INTO type_group_list (complaint_type) VALUES (?)",
        [(name,) for name in dict.fromkeys(TYPE_GROUPS.values())],
    )
    conn.executemany(
        "INSERT INTO week_calendar (week_start) VALUES (?)",
        [(week,) for week in weeks],
    )
    insert_frame(
        conn,
        """
        INSERT INTO weather_day (weather_date, tmin, tmax, precip, snow, freeze_thaw)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        daily_weather,
        ["weather_date", "tmin", "tmax", "precip", "snow", "freeze_thaw"],
    )
    insert_frame(
        conn,
        """
        INSERT INTO weather_week (
          week_start, freeze_thaw_days, precip, snow, tmin_avg, days_observed, weather_source
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        weekly_weather,
        ["week_start", "freeze_thaw_days", "precip", "snow", "tmin_avg", "days_observed", "weather_source"],
    )
    insert_frame(
        conn,
        """
        INSERT INTO district_pavement (
          borough_code, miles_rated, mean_rating, share_good, share_fair, share_poor,
          share_fair_or_poor, newest_inspection, segment_count, grain
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        pavement,
        [
            "borough_code", "miles_rated", "mean_rating", "share_good", "share_fair",
            "share_poor", "share_fair_or_poor", "newest_inspection", "segment_count", "grain",
        ],
    )

    complaints["created_at_text"] = complaints["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    complaints["closed_at_text"] = complaints["closed_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    complaints["due_at_text"] = complaints["due_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    print(f"requests: inserting {len(complaints):,} rows")
    insert_frame(
        conn,
        """
        INSERT INTO complaint (
          unique_key, created_at, closed_at, due_at, agency_code, complaint_type, type_group,
          descriptor, status, boro_cd, borough_code, incident_zip, cross_street_1, cross_street_2,
          latitude, longitude, week_start, is_pothole, came_back
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        complaints,
        [
            "unique_key", "created_at_text", "closed_at_text", "due_at_text", "agency",
            "complaint_type", "type_group", "descriptor", "status", "boro_cd", "borough_code",
            "incident_zip", "cross_street_1", "cross_street_2", "latitude", "longitude",
            "week_start", "is_pothole", "came_back",
        ],
    )

    as_of = (pd.Timestamp(weeks[-1]) + pd.Timedelta(days=6)).strftime("%Y-%m-%d") + " 23:59:59"
    print("sql: labeling unfixed requests and hours to close")
    conn.execute(UNFIXED_SQL, (as_of, as_of))
    conn.execute(HOURS_SQL)
    conn.commit()

    print("sql: building the district-week table")
    conn.execute(WEEKLY_SQL)
    conn.commit()
    weekly_total = conn.execute("SELECT COALESCE(SUM(complaint_count), 0) FROM weekly_demand").fetchone()[0]
    complaint_total = conn.execute(
        "SELECT COUNT(*) FROM complaint WHERE week_start IN (SELECT week_start FROM week_calendar)"
    ).fetchone()[0]
    if int(weekly_total) != int(complaint_total):
        raise RuntimeError(f"Weekly counts {weekly_total} do not match complaints {complaint_total}")

    conn.executemany(
        "INSERT INTO load_audit (step, row_count, note) VALUES (?, ?, ?)",
        [(step, int(count), "") for step, count in audit.items()],
    )
    conn.commit()
    conn.close()
    print(f"database: {DB_PATH}")

def history_count(counts, weeks_back): # get count of a week many weeks back before the current week 
    index = len(counts) - weeks_back 
    if index < 0: 
        return None
    return float(counts[index])

def seasonal_count(counts, weeks_ahead):  # get count of complaints last year at this time
    index = len(counts) - 1 + weeks_ahead - 52 
    if index < 0 or index >= len(counts): 
        return None

    return float(counts[index]) 

def weekly_features(conn): # create a weekly dataframe with features that will be train/tested on 

    weekly = pd.read_sql_query( # join the weekly_demand table with the community_district table, district_pavement table, and weather_week table
         """
        SELECT w.boro_cd, w.complaint_type, w.week_start, w.complaint_count,
               d.borough_code, d.population, p.share_fair_or_poor,
               wx.freeze_thaw_days, wx.precip, wx.snow
        FROM weekly_demand w
        JOIN community_district d ON d.boro_cd = w.boro_cd
        LEFT JOIN district_pavement p ON p.borough_code = d.borough_code
        LEFT JOIN weather_week wx ON wx.week_start = w.week_start
        """,
        conn,
    )

    weekly = weekly.sort_values(["boro_cd", "complaint_type", "week_start"])
    grouped = weekly.groupby(["boro_cd", "complaint_type"], sort=False)["complaint_count"]

    # fill weekly dataframe with features
    weekly["lag1"] = grouped.shift(1)
    weekly["lag2"] = grouped.shift(2)
    weekly["lag4"] = grouped.shift(4)
    weekly["lag52"] = grouped.shift(52)
    weekly["roll4"] = grouped.transform(lambda series: series.shift(1).rolling(4, min_periods=1).mean())
    weekly["lag52_filled"] = weekly["lag52"].fillna(weekly["roll4"]).fillna(0) # backup number for missing data
    stamp = pd.to_datetime(weekly["week_start"])
    weekly["weekofyear"] = stamp.dt.isocalendar().week.astype(int)
    weekly["month"] = stamp.dt.month.astype(int)

    codes = {name: index for index, name in enumerate(GROUP_ORDER)}
    weekly["type_code"] = weekly["complaint_type"].map(codes).astype(int)
    for column in ("freeze_thaw_days", "precip", "snow", "share_fair_or_poor", "lag1", "lag2", "lag4", "roll4"):
        weekly[column] = weekly[column].fillna(0)
    weekly["population"] = weekly["population"].fillna(weekly["population"].median())
    
    return weekly

def per_10k(count, population): # calculate the rate per 10,000 population
    if population and population > 0: 
        return float(count) * 10000.0 / float(population)

    return None
def train_count(conn, weeks, future_weeks):
    # fit both the count models, keep the one that is more accurate and save guesses 

    print("model: training weekly request forecast")

    panel = weekly_features(conn)
    holdout = set(weeks[-12:]) # latest 12 weeks (used for testing)
    train, test = panel.loc[panel["week_start"].isin(weeks[4:-12])].copy(), panel.loc[panel["week_start"].isin(holdout)].copy()
    y_train, y_test = train["complaint_count"].to_numpy(dtype=float), test["complaint_count"].to_numpy(dtype=float)
    baseline_test = test["lag52_filled"].to_numpy(dtype=float)
    mae_base = float(mean_absolute_error(y_test, baseline_test))

    scaler = StandardScaler()
    poisson = PoissonRegressor(alpha=1.0, max_iter=400)
    poisson.fit(scaler.fit_transform(train[COUNT_FEATURES]), y_train)
    poisson_test = np.clip(poisson.predict(scaler.transform(test[COUNT_FEATURES])), 0, None)
    mae_poisson = float(mean_absolute_error(y_test, poisson_test))
    
    boosting = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.08,
        max_iter=200,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        early_stopping=True,
        random_state=210,
    )
    boosting.fit(train[BOOST_FEATURES].to_numpy(dtype=float), y_train)
    boosting_test = np.clip(boosting.predict(test[BOOST_FEATURES].to_numpy(dtype=float)), 0, None)
    mae_boost = float(mean_absolute_error(y_test, boosting_test))

    selected = "seasonal_baseline"
    best = mae_base
    chosen = baseline_test

    if mae_poisson < best: 
        selected, best, chosen = "poisson_regression", mae_poisson, poisson_test
    if mae_boost < best:
        selected, best, chosen = "hist_gradient_boosting", mae_boost, boosting_test
    print(f"model: holdout MAE baseline {mae_base:.3f}, poisson {mae_poisson:.3f}, boosting {mae_boost:.3f}; using {selected}")

    forecast = test[["boro_cd", "complaint_type", "week_start", "population"]].copy()
    forecast["predicted_count"] = chosen
    forecast["model_name"] = selected
    forecast["is_holdout"] = 1
    forecast["predicted_rate_per_10k"] = [
        per_10k(count, population)
        for count, population in zip(forecast["predicted_count"], forecast["population"])
    ]

    rows = list(forecast[["boro_cd", "complaint_type", "week_start", "predicted_count", "predicted_rate_per_10k", "model_name", "is_holdout"]].itertuples(index=False, name=None))
    counts = {
        key: group["complaint_count"].to_numpy(dtype=float)
        for key, group in panel.groupby(["boro_cd", "complaint_type"], sort=False)
    }
    latest = (
        panel.sort_values("week_start")
        .groupby(["boro_cd", "complaint_type"], as_index=False)
        .tail(1)
        .set_index(["boro_cd", "complaint_type"])
    )
    weather = pd.read_sql_query("SELECT * FROM weather_week", conn).set_index("week_start")
    next_week_rows, next_week_keys = [], []

    for (boro_cd, complaint_type), series in counts.items(): 

        info = latest.loc[(boro_cd, complaint_type)]
        population = float(info["population"])

        for step, week in enumerate(future_weeks, start=1):
            predicted = seasonal_count(series, step)
            if predicted is None: 
                predicted = float(series[-4:].mean())

            if step == 1 and selected != "seasonal_baseline": 
                wx = weather.loc[week] if week in weather.index else None
                next_week_rows.append({
                    "weekofyear": int(pd.Timestamp(week).isocalendar().week),
                    "borough_code": int(info["borough_code"]),
                    "freeze_thaw_days": float(wx["freeze_thaw_days"]) if wx is not None else 0.0,
                    "precip": float(wx["precip"]) if wx is not None else 0.0,
                    "snow": float(wx["snow"]) if wx is not None else 0.0,
                    "share_fair_or_poor": float(info["share_fair_or_poor"]),
                    "population": population,
                    "lag52_filled": float(seasonal_count(series, 1) or series[-4:].mean()),
                    "lag1": history_count(series, 1) or 0.0,
                    "lag2": history_count(series, 2) or 0.0,
                    "lag4": history_count(series, 4) or 0.0,
                    "roll4": float(series[-4:].mean()),
                    "boro_cd": int(boro_cd),
                    "type_code": int(info["type_code"]),
                    "month": int(pd.Timestamp(week).month),
                })
                next_week_keys.append((int(boro_cd), complaint_type, week, population, selected))
                continue

            rows.append((int(boro_cd), complaint_type, week, float(predicted), per_10k(predicted, population), "seasonal_baseline", 0))
    
    if next_week_rows and selected == "poisson_regression":
        future_frame = pd.DataFrame(next_week_rows)
        predicted_next = np.clip(poisson.predict(scaler.transform(future_frame[COUNT_FEATURES])), 0, None)
    elif next_week_rows and selected == "hist_gradient_boosting": 
        future_frame = pd.DataFrame(next_week_rows)
        predicted_next = np.clip(boosting.predict(future_frame[BOOST_FEATURES].to_numpy(dtype=float)), 0, None)
    else: predicted_next = []

    for (boro_cd, complaint_type, week, population, model_name), value in zip(next_week_keys, predicted_next):
        rows.append((boro_cd, complaint_type, week, float(value), per_10k(value, population), model_name, 0))

    # insert data into load_forecast
    conn.executemany(
        """
        INSERT INTO load_forecast (
          boro_cd, complaint_type, week_start, predicted_count, predicted_rate_per_10k, model_name, is_holdout
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.executemany(
        "INSERT INTO model_metric (model_name, metric_name, metric_value, baseline_value, notes) VALUES (?, ?, ?, ?, ?)",
        [
            ("seasonal_baseline", "mae", mae_base, mae_base, "Last 12 complete weeks. Same district, 52 weeks earlier."),
            ("poisson_regression", "mae", mae_poisson, mae_base, "Poisson regression on scaled week, weather, pavement, population, and last year."),
            ("hist_gradient_boosting", "mae", mae_boost, mae_base, "Poisson loss, with short lags and district identity."),
            ("load_forecast", "selected_model", best, mae_base, selected),
        ],
    )
    conn.commit()

def request_backlog(conn): 

    # access number of opened and closed requests per district per day
    opened = pd.read_sql_query(
        """
        SELECT boro_cd, substr(created_at, 1, 10) AS day, COUNT(*) AS opened
        FROM complaint 
        GROUP By 1, 2 
        """, 
        conn, 
    )

    closed = pd.read_sql_query(
        """
        SELECT boro_cd, substr(closed_at, 1, 10) AS day, COUNT(*) AS closed
        FROM complaint 
        WHERE closed_at IS NOT NULL
        GROUP BY 1, 2
        """, 
        conn
    )

    frames = []

    # gather backlog data for each district per day
    for boro_cd, group in opened.groupby("boro_cd"): 
        index = pd.date_range(group["day"].min(), group["day"].max(), freq="D")
        opened_daily = group.assign(day = pd.to_datetime(group["day"])).set_index("day")["opened"]
        closed_group = closed.loc[closed["boro_cd"] == boro_cd]

        if len(closed_group): 
            closed_daily = closed_group.assign(day=pd.to_datetime(closed_group["day"])).set_index("day")["closed"]
        else: closed_daily = pd.Series(dtype=float)

        stock = ( opened_daily.reindex(index, fill_value=0).cumsum() - closed_daily.reindex(index, fill_value=0).cumsum()).shift(1).fillna(0).clip(lower=0)
        frames.append(pd.DataFrame({"boro_cd": int(boro_cd), "day": index.strftime("%Y-%m-%d"), "backlog": stock.to_numpy()}))

    return pd.concat(frames, ignore_index=True)

def sample_labeled(frame, size): 

    # gather a sample of labeled requests for the past-due score model (keep proportions the same as the larger dataset)
    if len(frame) <= size: return frame

    pieces = []

    for _, group in frame.groupby("left_unfixed"): 
        take = max(1, int(round(len(group) * size / len(frame))))
        pieces.append(group.sample(n=min(take, len(group)), random_state=210))

    sample = pd.concat(pieces)
    if len(sample) > size: sample = sample.sample(n=size, random_state=210)

    return sample

def train_unfixed_score(conn, holdout_start): 

    # fits past-due models and picks the best one, saving probabilities per request as well
    print("model: training the past-due score")

    complaints = pd.read_sql_query(
         """
        SELECT c.unique_key, c.created_at, c.boro_cd, c.borough_code, c.type_group,
               c.is_pothole, c.left_unfixed, c.week_start,
               p.share_fair_or_poor, w.freeze_thaw_days, w.precip
        FROM complaint c
        LEFT JOIN district_pavement p ON p.borough_code = c.borough_code
        LEFT JOIN weather_week w ON w.week_start = c.week_start
        WHERE c.created_at >= ?
           OR c.left_unfixed IS NOT NULL
        """,
        conn,
        params=[holdout_start],
    )

    # prepare complaints for training
    complaints["day"] = complaints["created_at"].str.slice(0,10)
    complaints["month"] = complaints["created_at"].str.slice(5,7).astype(int)
    codes = {name: index for index, name in enumerate(GROUP_ORDER)}
    complaints["type_code"] = complaints["type_group"].map(codes).astype(int)
    complaints = complaints.merge(request_backlog(conn), on=["boro_cd", "day"], how="left")
    complaints["backlog"] = complaints["backlog"].fillna(0)
    for column in ("share_fair_or_poor", "freeze_thaw_days", "precip"):
        complaints[column] = complaints[column].fillna(0)

    labeled = complaints.loc[complaints["left_unfixed"].notna()].copy()
    labeled["left_unfixed"] = labeled["left_unfixed"].astype(int)
    train, test = labeled.loc[labeled["created_at"] < holdout_start], labeled.loc[labeled["created_at"] >= holdout_start]
    fit = sample_labeled(train, 250_000) # sample 250,000 labeled requests for training

    y_fit, y_test = fit["left_unfixed"].to_numpy(dtype=int), test["left_unfixed"].to_numpy(dtype=int)
    if len(test) == 0 or len(np.unique(y_test)) < 2:
        raise RuntimeError("The holdout does not contain both past-due and on-time requests")

    type_rate = fit.groupby("type_group")["left_unfixed"].mean()
    overall = float(fit["left_unfixed"].mean())
    baseline = test["type_group"].map(type_rate).fillna(overall).to_numpy(dtype=float)
    ap_base = float(average_precision_score(y_test, baseline))

    scaler = StandardScaler()
    logistic = LogisticRegression(max_iter=400, solver="liblinear")
    logistic.fit(scaler.fit_transform(fit[UNFIXED_FEATURES]), y_fit)
    logistic_prob = logistic.predict_proba(scaler.transform(test[UNFIXED_FEATURES]))[:, 1]
    ap_logistic = float(average_precision_score(y_test, logistic_prob))
    auc_logistic = float(roc_auc_score(y_test, logistic_prob))

    boosting = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=150,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        early_stopping=True,
        random_state=210,
    )

    boosting.fit(fit[UNFIXED_FEATURES].to_numpy(dtype=float), y_fit)
    boost_prob = boosting.predict_proba(test[UNFIXED_FEATURES].to_numpy(dtype=float))[:, 1]
    ap_boost = float(average_precision_score(y_test, boost_prob))
    auc_boost = float(roc_auc_score(y_test, boost_prob))

    selected = "type_rate_baseline"
    best = ap_base

    if ap_logistic > best: 
        selected, best = "logistic_regression", ap_logistic
    if ap_boost > best: 
        selected, best = "hist_gradient_boosting_classifier", ap_boost
    
    print(f"model: holdout average precision baseline {ap_base:.3f}, logistic {ap_logistic:.3f}, boosting {ap_boost:.3f}; using {selected}")
    
    score_frame = complaints.loc[complaints["created_at"] >= holdout_start].copy()
    if selected == "logistic_regression": 
        probability = logistic.predict_proba(scaler.transform(score_frame[UNFIXED_FEATURES]))[:, 1]
    elif selected == "hist_gradient_boosting_classifier":
        probability = boosting.predict_proba(score_frame[UNFIXED_FEATURES].to_numpy(dtype=float))[:, 1]
    else: 
        probability = score_frame["type_group"].map(type_rate).fillna(overall).to_numpy(dtype=float)
    
    conn.executemany(
        "INSERT INTO unfixed_score (unique_key, probability, model_name) VALUES (?, ?, ?)",
        list(zip(score_frame["unique_key"], probability, [selected] * len(score_frame))),
    )

    note = f"Fit on {len(fit):,} labeled requests from before {holdout_start}. Scored on the later weeks."
    conn.executemany(
        "INSERT INTO model_metric (model_name, metric_name, metric_value, baseline_value, notes) VALUES (?, ?, ?, ?, ?)",
        [
            ("type_rate_baseline", "average_precision", ap_base, ap_base, "Each complaint group's rate before the holdout."),
            ("logistic_regression", "average_precision", ap_logistic, ap_base, note),
            ("logistic_regression", "roc_auc", auc_logistic, None, note),
            ("hist_gradient_boosting_classifier", "average_precision", ap_boost, ap_base, note),
            ("hist_gradient_boosting_classifier", "roc_auc", auc_boost, None, note),
            ("unfixed_score", "selected_model", best, ap_base, selected),
        ],
    )

    conn.commit()

def train_models(weeks, future_weeks): 

    # connect to the database and fill result tables from trained models
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS load_forecast (
          boro_cd INTEGER NOT NULL REFERENCES community_district(boro_cd),
          complaint_type TEXT NOT NULL,
          week_start TEXT NOT NULL,
          predicted_count REAL NOT NULL,
          predicted_rate_per_10k REAL,
          model_name TEXT NOT NULL,
          is_holdout INTEGER NOT NULL,
          PRIMARY KEY (boro_cd, complaint_type, week_start)
        );
        CREATE TABLE IF NOT EXISTS unfixed_score (
          unique_key TEXT PRIMARY KEY REFERENCES complaint(unique_key),
          probability REAL NOT NULL,
          model_name TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS model_metric (
          model_name TEXT NOT NULL,
          metric_name TEXT NOT NULL,
          metric_value REAL,
          baseline_value REAL,
          notes TEXT,
          PRIMARY KEY (model_name, metric_name)
        );
        """
    )
    conn.execute("DELETE FROM load_forecast")
    conn.execute("DELETE FROM unfixed_score")
    conn.execute("DELETE FROM model_metric")
    conn.commit()
    try:
        train_count(conn, weeks, future_weeks)
        train_unfixed_score(conn, weeks[-12])
    finally:
        conn.close()


if __name__ == "__main__":
    weather, districts, population, pavement_pages, request_pages = load_sources()
    complaints, audit, pavement, districts, daily_weather, weekly_weather, weeks, future_weeks, agencies = clean_sources(weather, districts, population, pavement_pages, request_pages)
    push_database(complaints, audit, pavement, districts, daily_weather, weekly_weather, weeks, future_weeks, agencies)
    train_models(weeks, future_weeks)

    print("Pipeline completed successfully")