# Try the serving engine locally and time each call
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.engine import Engine


def show(title, recs, ms):
    print(f"\n=== {title} ({ms:.0f} ms) ===")
    for r in recs:
        print(f" [{r['id']}] {r['title'][:80]}")
        print(f"     {r['date']} | {r['topic'][:40]} | why: {'; '.join(r['why'])}")


def main():
    eng = Engine()
    saved = sys.argv[1:] or ["1602.05629", "1705.07874"]
    calls = [
        ("recommend: saved papers", lambda: eng.recommend(saved=saved, k=8)),
        ("recommend: saved papers again (warm)", lambda: eng.recommend(saved=saved, k=8)),
        ("recommend: text only", lambda: eng.recommend(text="explainable federated learning for mammography", k=5)),
        ("related to 'Attention Is All You Need'", lambda: eng.related("1706.03762", k=5)),
        ("trending (all topics)", lambda: eng.trending(k=5)),
    ]
    for name, fn in calls:
        t = time.time()
        recs = fn()
        show(name, recs, (time.time() - t) * 1000)


if __name__ == "__main__":
    main()
