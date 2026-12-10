# Convert arXiv metadata into a Parquet file
import json
import time
from collections import Counter
from pathlib import Path
from statistics import median
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

RAW = Path("data/raw/arxiv-metadata-oai-snapshot.json")
OUT = Path("data/papers.parquet")
CHUNK = 200_000

# Define the schema for the Parquet file
SCHEMA = pa.schema([
    ("id", pa.string()),
    ("title", pa.string()),
    ("abstract", pa.string()),
    ("categories", pa.list_(pa.string())),
    ("primary_category", pa.string()),
    ("authors_parsed", pa.list_(pa.list_(pa.string()))),
    ("doi", pa.string()),
    ("published", pa.timestamp("us", tz="UTC")),
    ("update_date", pa.timestamp("us")),
])

def clean(text):
    return " ".join((text or "").split())

# Parsing record from raw JSON
def parse_record(line):
    r = json.loads(line)
    cats = r["categories"].split()
    return {
        "id": r["id"],
        "title": clean(r["title"]),
        "abstract": clean(r["abstract"]),
        "categories": cats,
        "primary_category": cats[0],
        "authors_parsed": r["authors_parsed"],
        "doi": r.get("doi"),
        "published": r["versions"][0]["created"],
        "update_date": r["update_date"],
    }

def write_chunk(rows, writer):
    df = pd.DataFrame(rows)
    df["published"] = pd.to_datetime(
        df["published"].str.replace(" GMT", ""), format="%a, %d %b %Y %H:%M:%S", utc=True)
    df["update_date"] = pd.to_datetime(df["update_date"])
    table = pa.Table.from_pandas(df, preserve_index=False).cast(SCHEMA)
    if writer is None:
        writer = pq.ParquetWriter(OUT, SCHEMA, compression="zstd")
    writer.write_table(table)
    return writer

def main():
    start = time.time()
    writer, rows, n = None, [], 0
    word_counts, cat_counts = [], Counter()

    with RAW.open(encoding="utf-8") as f:
        for line in f:
            rec = parse_record(line)
            rows.append(rec)
            word_counts.append(len(rec["abstract"].split()))
            cat_counts[rec["primary_category"]] += 1
            n += 1
            if len(rows) == CHUNK:
                writer = write_chunk(rows, writer)
                rows = []
                print(f"{n:,} papers written ({time.time() - start:.0f}s)", flush=True)

    if rows:
        writer = write_chunk(rows, writer)
    writer.close()

    years = pd.read_parquet(OUT, columns=["published"])["published"].dt.year
    print(f"\nTotal papers: {n:,}")
    print(f"Published years: {years.min()} to {years.max()}")
    print(f"Median abstract length: {median(word_counts):.0f} words")
    print("Top 10 primary categories:")
    for cat, c in cat_counts.most_common(10):
        print(f"  {cat:12s} {c:,}")
    print(f"File size: {OUT.stat().st_size / 1e9:.2f} GB, took {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()