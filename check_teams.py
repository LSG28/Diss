import pickle
from pathlib import Path

path = Path(__file__).parent / "input" / "teams.pkl"

with open(path, "rb") as f:
    teams = pickle.load(f)

print("Teams:", list(teams.keys()))

for team_name, team in teams.items():
    print(f"\n{team_name}")
    print("Number of players:", len(team.players))

    total_injuries = sum(
        len(player.injuries)
        for player in team.players.values()
    )

    print("Recorded injuries:", total_injuries)

    if team.players:
        player = next(iter(team.players.values()))

        print("Example player:", player.name)
        print("Daily load observations:", len(player.daily_load))
        print("Session observations:", len(player.srpe))
        print("Injury records:", len(player.injuries))
        print("Date range:", player.daily_load.index.min(),
              "to", player.daily_load.index.max())


# check