import json
from pathlib import Path

path = Path("input/features/session.json")

with open(path, encoding="utf-8") as f:
    data = json.load(f)

print("Type:", type(data).__name__)

if isinstance(data, dict):
    print("Keys:", list(data.keys()))
    for key, value in list(data.items())[:2]:
        print(f"\nKey: {key}")
        print("Value type:", type(value).__name__)
        print("Sample:", str(value)[:500])
else:
    print("Sample:", str(data)[:1000])