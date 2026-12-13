
import json
from pathlib import Path

for filename in ["help_center.json", "golden_set.json"]:
    path = Path("data") / filename

    with open(path, "r", encoding="utf-8") as file:
        content = json.load(file)

    print("\nFILE:", filename)
    print("Data type:", type(content).__name__)

    if isinstance(content, list):
        print("Number of records:", len(content))
        print("First record:", content[0] if content else "Empty")
    elif isinstance(content, dict):
        print("Keys:", list(content.keys()))
        print("Sample:", str(content)[:1500])
