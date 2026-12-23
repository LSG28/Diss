
import pickle
from pathlib import Path
import pandas as pd

path = Path(__file__).parent / "input" / "teams.pkl"

with open(path, "rb") as f:
    teams = pickle.load(f)

records = []

for team_name, team in teams.items():
    for player in team.players.values():
        for injury in player.injuries:
            records.append({
                "team": team_name,
                "player": player.name,
                "date": injury.timestamp,
                "type": str(injury.type)
            })

df = pd.DataFrame(records)
df["date"] = pd.to_datetime(
    df["date"], dayfirst=True, errors="coerce"
)

print("\n=== INJURY SUMMARY ===")
print("Total records:", len(df))
print("Missing dates:", df["date"].isna().sum())
print("Unique players injured:", df["player"].nunique())

print("\n=== BY TEAM ===")
print(df.groupby("team").agg(
    injuries=("date", "size"),
    injured_players=("player", "nunique"),
    unique_player_dates=("date", "nunique")
))

print("\n=== INJURIES PER PLAYER ===")
print(df.groupby("player").size().describe())

print("\n=== INJURY TYPES ===")
print(df["type"].value_counts().head(15))

print("\n=== DUPLICATE PLAYER-DATES ===")
print(
    df.duplicated(subset=["player", "date"]).sum()
)

print("\n=== INJURIES BY MONTH ===")
print(
    df.groupby(df["date"].dt.to_period("M"))
      .size()
      .to_string()
)

print("\n=== SAMPLE RECORDS ===")
print(df.head(10).to_string(index=False))




import json

# Convert the injury type strings into body-region records
expanded = []

for _, row in df.iterrows():
    injury_types = json.loads(row["type"])

    for body_region, severity in injury_types.items():
        expanded.append({
            "team": row["team"],
            "player": row["player"],
            "date": row["date"],
            "body_region": body_region,
            "severity": severity
        })

injury_df = pd.DataFrame(expanded)

# Remove identical reports on the same day
injury_df = injury_df.drop_duplicates(
    subset=["player", "date", "body_region", "severity"]
)

injury_df = injury_df.sort_values(
    ["player", "body_region", "date"]
)

# Identify gaps between consecutive reports
injury_df["gap_days"] = (
    injury_df.groupby(["player", "body_region"])["date"]
    .diff()
    .dt.days
)

# A new episode starts after a gap of more than 7 days
injury_df["new_episode"] = (
    injury_df["gap_days"].isna()
    | (injury_df["gap_days"] > 7)
)

injury_df["episode_number"] = (
    injury_df.groupby(["player", "body_region"])["new_episode"]
    .cumsum()
)

episodes = (
    injury_df.groupby(
        ["team", "player", "body_region", "episode_number"]
    )
    .agg(
        start_date=("date", "min"),
        end_date=("date", "max"),
        reports=("date", "nunique")
    )
    .reset_index()
)

print("\n=== ESTIMATED INJURY EPISODES ===")
print("Total episodes:", len(episodes))

print("\nEpisodes by team:")
print(episodes.groupby("team").size())

print("\nEpisodes per player:")
print(episodes.groupby("player").size().describe())

print("\nEpisode durations:")
episodes["duration_days"] = (
    episodes["end_date"] - episodes["start_date"]
).dt.days + 1

print(episodes["duration_days"].describe())

print("\nEpisodes by body region:")
print(episodes["body_region"].value_counts())

print("\nLongest episodes:")
print(
    episodes.sort_values("duration_days", ascending=False)
    .head(10)
    .to_string(index=False)
)


for threshold in [3, 7, 14, 21, 28]:
    temp = injury_df.copy()

    temp["new_episode"] = (
        temp["gap_days"].isna()
        | (temp["gap_days"] > threshold)
    )

    temp["episode_number"] = (
        temp.groupby(["player", "body_region"])["new_episode"]
        .cumsum()
    )

    total = (
        temp.groupby(
            ["player", "body_region", "episode_number"]
        )
        .ngroups
    )

    print(f"{threshold}-day threshold: {total} episodes")



import json

# Number of reported body regions per injury record
df["body_region_count"] = df["type"].apply(
    lambda x: len(json.loads(x))
)

print("\n=== BODY REGIONS PER REPORT ===")
print(df["body_region_count"].value_counts().sort_index())

# Injuries concentrated among particular players
print("\n=== TOP PLAYERS BY INJURY REPORTS ===")
print(
    df.groupby(["team", "player"])
      .agg(
          reports=("date", "size"),
          distinct_dates=("date", "nunique"),
          first_report=("date", "min"),
          last_report=("date", "max"),
          mean_regions=("body_region_count", "mean")
      )
      .sort_values("reports", ascending=False)
      .head(10)
      .to_string()
)

# Number of days with any injury report
print("\n=== DISTINCT PLAYER-DAYS WITH INJURIES ===")
print(
    df.drop_duplicates(["player", "date"])
      .groupby("team")
      .size()
)
