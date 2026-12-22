# Crawl reference lists of all arXiv works from OpenAlex (resumable, stops at daily budget)
import json
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from probe_openalex_arxiv import FILTER, SELECT, arxiv_id, get

OUT = Path("data/openalex/graph")
STATE = OUT / "state.json"
WORKERS = 4
COST = 0.0001
SAFETY_USD = 0.01

lock = threading.Lock()
stop = threading.Event()
budget = {"left": 0, "used": 0}


def oa_int(url):
    return int(url.rsplit("/", 1)[-1][1:])


def save_state(state):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(STATE)


def take_request():
    with lock:
        if budget["left"] <= 0:
            stop.set()
            return False
        budget["left"] -= 1
        budget["used"] += 1
        return True


def get_page(**params):
    for attempt in range(6):
        try:
            return get("/works", **params)[0]
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                time.sleep(2 ** attempt)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            time.sleep(2 ** attempt)
    raise RuntimeError("gave up after 6 tries (budget used up or API down)")


def crawl_year(year, state):
    path = OUT / f"{year}.jsonl"
    while not stop.is_set():
        with lock:
            st = state[year]
            if st["done"]:
                return
            cursor = st["cursor"]
        if not take_request():
            return
        try:
            page = get_page(filter=f"{FILTER},publication_year:{year}", select=SELECT,
                            per_page=200, cursor=cursor)
        except urllib.error.HTTPError as e:
            if e.code == 400 and cursor != "*":
                print(f"  {year}: cursor expired, restarting year", flush=True)
                with lock:
                    st["cursor"], st["n"] = "*", 0
                continue
            print(f"  {year}: stopping ({e})", flush=True)
            stop.set()
            return
        except Exception as e:
            print(f"  {year}: stopping ({e})", flush=True)
            stop.set()
            return

        lines = []
        for w in page["results"]:
            ax = arxiv_id(w)
            if ax:
                refs = [oa_int(r) for r in (w.get("referenced_works") or [])]
                lines.append(json.dumps({"oa": oa_int(w["id"]), "ax": ax,
                                         "y": w.get("publication_year"), "refs": refs}) + "\n")
        with open(path, "a") as f:
            f.write("".join(lines))

        nxt = page["meta"].get("next_cursor")
        with lock:
            st["n"] += len(page["results"])
            st["cursor"] = nxt
            st["done"] = nxt is None or not page["results"]
            save_state(state)
            if budget["used"] % 250 == 0:
                done = sum(s["n"] for s in state.values())
                total = sum(s["total"] for s in state.values())
                print(f"  {budget['used']:,} pages this run | {done:,} / {total:,} works "
                      f"({done / total:.0%})", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    usage = get("/rate-limit")[0]["rate_limit"]
    budget["left"] = max(0, int((usage["daily_remaining_usd"] - SAFETY_USD) / COST))
    print(f"budget left today: ${usage['daily_remaining_usd']:.3f} -> up to {budget['left']:,} pages", flush=True)

    if STATE.exists():
        state = json.loads(STATE.read_text())
    else:
        groups = get("/works", filter=FILTER, group_by="publication_year")[0]["group_by"]
        state = {str(g["key"]): {"cursor": "*", "done": False, "n": 0, "total": g["count"]} for g in groups}
        save_state(state)

    todo = sorted((y for y, s in state.items() if not s["done"]), key=lambda y: -state[y]["total"])
    print(f"{len(todo)} years to crawl, biggest first", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(lambda y: crawl_year(y, state), todo))

    done = sum(s["n"] for s in state.values())
    total = sum(s["total"] for s in state.values())
    left = [y for y, s in state.items() if not s["done"]]
    print(f"\nthis run: {budget['used']:,} pages (~${budget['used'] * COST:.2f}) in {time.time() - t0:.0f}s")
    print(f"progress: {done:,} / {total:,} works ({done / total:.0%}), {len(left)} years unfinished")
    print("ALL DONE" if not left else "Stopped for today. Re-run the same command after 09:00 JST to continue.")


if __name__ == "__main__":
    main()
