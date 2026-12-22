# Export compact paper metadata for serving
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PAPERS = Path("data/papers.parquet")
TOPICS = Path("data/topics/paper_topics.parquet")
OUT = Path("data/serve/meta.parquet")


def authors_str(a):
    if a is None:
        return ""
    a = list(a)
    names = [" ".join(p for p in (x[1], x[0]) if p) if len(x) > 1 else str(x[0]) for x in a[:3]]
    return ", ".join(names) + (" et al." if len(a) > 3 else "")


def main():
    t0 = time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    topic = pd.read_parquet(TOPICS, columns=["topic"])["topic"].to_numpy()
    pf = pq.ParquetFile(PAPERS)
    writer, start = None, 0
    cols = ["id", "title", "abstract", "authors_parsed", "primary_category", "published"]
    for batch in pf.iter_batches(batch_size=200_000, columns=cols):
        df = batch.to_pandas()
        out = pd.DataFrame({
            "id": df["id"],
            "title": df["title"],
            "authors": df["authors_parsed"].map(authors_str),
            "abstract": df["abstract"].str.slice(0, 300),
            "primary_category": df["primary_category"],
            "published": df["published"].dt.tz_convert(None),
            "topic": topic[start:start + len(df)].astype("int32"),
        })
        start += len(df)
        table = pa.Table.from_pandas(out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(OUT, table.schema, compression="zstd")
        writer.write_table(table)
    writer.close()
    print(f"{start:,} papers -> {OUT} ({OUT.stat().st_size / 1e6:.0f} MB) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
