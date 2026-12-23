
import json
from pathlib import Path

import pandas as pd

root = Path(__file__).parent
features = root / "input" / "features"
players = root / "input" / "players"

print("\n=== FEATURE FILES ===")

for path in sorted(features.iterdir()):
    print(f"\nFile: {path.name}")

    if path.suffix == ".json":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)

        print("Type:", type(data).__name__)

        if isinstance(data, dict):
            print("Keys:", list(data.keys())[:20])
            print("Sample:", str(data)[:500])
        else:
            print("Sample:", str(data)[:500])

    elif path.suffix == ".csv":
        df = pd.read_csv(path, nrows=5)
        print("Columns:", df.columns.tolist())
        print(df.head(3).to_string(index=False))

print("\n=== PARQUET FILES ===")

count = 0

for path in players.rglob("*.parquet"):
    print(f"\nFile: {path.relative_to(root)}")

    try:
        df = pd.read_parquet(path)
        print("Shape:", df.shape)
        print("Columns:", df.columns.tolist())
        print(df.head(3).to_string(index=False))
    except Exception as e:
        print("Could not read:", repr(e))

    count += 1
    if count >= 3:
        break

if count == 0:
    print("No files ending in .parquet found.")
