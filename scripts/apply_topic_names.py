# Replace keyword topic labels with readable names in the site data and results/topics.csv
import csv
import json
import sys
from pathlib import Path

import pandas as pd

NAMES = Path("results/topic_names.csv")
SITE = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("site/data")
TOPICS_CSV = Path("results/topics.csv")


def load(path):
    return json.loads(path.read_text())


def dump(obj, path):
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))


def rename_cards(cards, old_to_new):
    for c in cards:
        c["topic"] = old_to_new.get(c["topic"], c["topic"])
    return cards


def main():
    with open(NAMES) as f:
        name = {int(r["topic"]): r["name"] for r in csv.DictReader(f)}

    m = load(SITE / "map.json")
    missing = [t["id"] for t in m["topics"] if t["id"] not in name]
    if missing:
        sys.exit(f"no name for topics {missing}")
    old_to_new = {t["label"]: name[t["id"]] for t in m["topics"]}
    for t in m["topics"]:
        t["label"] = name[t["id"]]
    dump(m, SITE / "map.json")

    topics = load(SITE / "topics.json")
    for t in topics:
        t["label"] = name[t["id"]]
    dump(topics, SITE / "topics.json")

    for p in sorted((SITE / "feeds").glob("*.json")):
        feed = load(p)
        dump({k: rename_cards(v, old_to_new) for k, v in feed.items()}, p)

    shards = sorted((SITE / "related").glob("*.json"))
    for p in shards:
        rel = load(p)
        dump({k: rename_cards(v, old_to_new) for k, v in rel.items()}, p)

    if TOPICS_CSV.exists():
        df = pd.read_csv(TOPICS_CSV)
        df["label"] = df["topic"].map(name)
        df.to_csv(TOPICS_CSV, index=False)

    print(f"renamed {len(name)} topics in map, topics, {len(list((SITE / 'feeds').glob('*.json')))} feeds, "
          f"{len(shards)} related shards and {TOPICS_CSV}")


if __name__ == "__main__":
    main()