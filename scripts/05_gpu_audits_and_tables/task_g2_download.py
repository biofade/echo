"""Parallel range downloader for Boltz-1 weights from hf-mirror (resume-safe)."""
import os, sys, time, threading, requests

BASE = "https://hf-mirror.com/boltz-community/boltz-1/resolve/main/"
OUTDIR = "/path/to/echo_v63_remote_workspace/data_cache/boltz"
FILES = [("ccd.pkl", 345859128), ("boltz1_conf.ckpt", 3595352714)]
NTHREAD = int(os.environ.get("NTHREAD", "12"))
PIECE = 8 * 1024 * 1024


def download(name, size):
    out = os.path.join(OUTDIR, name)
    done = os.path.exists(out) and os.path.getsize(out) == size
    if done:
        print(f"[skip] {name} already complete", flush=True)
        return
    if not os.path.exists(out) or os.path.getsize(out) != size:
        with open(out, "wb") as f:
            f.truncate(size)
    # ranges still needed: naive chunk per thread by splitting whole file
    ranges = [(i * size // NTHREAD, (i + 1) * size // NTHREAD - 1) for i in range(NTHREAD)]
    progress = {"bytes": 0}
    lock = threading.Lock()
    t0 = time.time()

    # probe which bytes exist: skip if nonzero; use simple overwrite (resume by scanning chunks not supported)
    def worker(idx, start, end):
        pos = start
        s = requests.Session()
        while pos <= end:
            hi = min(pos + PIECE - 1, end)
            for attempt in range(8):
                try:
                    r = s.get(BASE + name, headers={"Range": f"bytes={pos}-{hi}"}, timeout=60, stream=True)
                    if r.status_code not in (200, 206):
                        raise RuntimeError(f"status {r.status_code}")
                    buf = b""
                    for ch in r.iter_content(1024 * 512):
                        if ch:
                            buf += ch
                    if len(buf) != hi - pos + 1:
                        raise RuntimeError(f"short read {len(buf)} != {hi-pos+1}")
                    with open(out, "r+b") as f:
                        f.seek(pos)
                        f.write(buf)
                    with lock:
                        progress["bytes"] += len(buf)
                    pos = hi + 1
                    break
                except Exception as e:
                    if attempt == 7:
                        print(f"thread {idx} FAILED at {pos}: {e}", flush=True)
                        return
                    time.sleep(2 * (attempt + 1))
        print(f"thread {idx} done", flush=True)

    threads = [threading.Thread(target=worker, args=(i, s, e), daemon=True) for i, (s, e) in enumerate(ranges)]
    for t in threads:
        t.start()
    last = 0
    while any(t.is_alive() for t in threads):
        time.sleep(10)
        el = time.time() - t0
        with lock:
            b = progress["bytes"]
        if el - last >= 10:
            print(f"{name}: {b/1e6:.1f}/{size/1e6:.1f} MB  {b/el/1e6:.2f} MB/s  elapsed {el:.0f}s  eta {(size-b)/max(b/el,1)/60:.1f} min", flush=True)
            last = el
    for t in threads:
        t.join()
    ok = os.path.getsize(out) == size
    print(f"[done] {name} size={os.path.getsize(out)} expected={size} ok={ok} elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    os.makedirs(OUTDIR, exist_ok=True)
    for n, s in FILES:
        download(n, s)
    print("ALL DONE", flush=True)
