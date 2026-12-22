# Quick load test of POST /recommend (API must be running)
import json
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = "http://localhost:8000/recommend"
PROFILES = [["1602.05629", "1705.07874"], ["1706.03762"], ["1810.04805", "2005.14165"],
            ["1512.03385"], ["2006.11239"], ["1312.6114", "1406.2661"]]


def call(_):
    body = json.dumps({"saved": random.choice(PROFILES), "k": 20}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t = time.time()
    urllib.request.urlopen(req, timeout=60).read()
    return (time.time() - t) * 1000


for conc in (1, 4, 16):
    t = time.time()
    with ThreadPoolExecutor(conc) as ex:
        lat = sorted(ex.map(call, range(200)))
    dur = time.time() - t
    print(f"concurrency {conc:>2}: {200 / dur:5.1f} req/s | p50 {lat[100]:.0f} ms | p95 {lat[190]:.0f} ms")
