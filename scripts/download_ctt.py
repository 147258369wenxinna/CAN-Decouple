#!/usr/bin/env python3
"""Download can-train-and-test CSV files from Bitbucket.

Resumable: skips files whose size already matches the API, retries on
connection resets, and only writes a file after a complete download.

Usage:
    python3 scripts/download_ctt.py --out data/raw/ctt
    python3 scripts/download_ctt.py --out data/raw/ctt --all
    python3 scripts/download_ctt.py --out data/raw/ctt --vehicles \
        2011-chevrolet-impala --dry-run
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request

API = ("https://api.bitbucket.org/2.0/repositories/"
       "brooke-lampe/can-dataset/src/master/")
UA = {"User-Agent": "ctt-dl/1.0"}
VEHICLES = [
    "2011-chevrolet-impala",
    "2011-chevrolet-traverse",
    "2016-chevrolet-silverado",
    "2017-subaru-forester",
]


def log(msg):
    print(time.strftime("[%H:%M:%S]"), msg, flush=True)


def get_json(url, retries=5):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001 - network errors vary
            log(f"list retry {i + 1}/{retries}: {e}")
            time.sleep(min(60, 3 * (2 ** i)))
    raise RuntimeError(f"cannot list {url}")


def list_dir(path):
    """Return all entries in a directory, following Bitbucket pagination."""
    url = API + urllib.parse.quote(path) + "/"
    out = []
    while url:
        data = get_json(url)
        out.extend(data.get("values", []))
        url = data.get("next")
    return out


def download(url, dst, expected=None, retries=5):
    """Download one file. Returns 'skip', 'ok', or raises after retries."""
    if os.path.exists(dst):
        size = os.path.getsize(dst)
        if expected is None or size == expected:
            return "skip"
        log(f"  size mismatch ({size} != {expected}), re-download")
        os.remove(dst)

    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    part = dst + ".part"
    for i in range(retries):
        try:
            offset = os.path.getsize(part) if os.path.exists(part) else 0
            req = urllib.request.Request(url, headers=UA)
            if offset:
                req.add_header("Range", f"bytes={offset}-")
            with urllib.request.urlopen(req, timeout=180) as r:
                # 206 means the server resumed; 200 means start over.
                mode = "ab" if (offset and r.status == 206) else "wb"
                if mode == "wb":
                    offset = 0
                with open(part, mode) as f:
                    while True:
                        chunk = r.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        offset += len(chunk)
            if expected is not None and os.path.getsize(part) != expected:
                raise IOError(
                    f"incomplete: {os.path.getsize(part)} != {expected}")
            os.replace(part, dst)
            return f"ok {offset / 1e6:.1f}MB"
        except Exception as e:  # noqa: BLE001 - retry on any network error
            log(f"  dl retry {i + 1}/{retries}: {e}")
            time.sleep(min(60, 5 * (2 ** i)))
    raise RuntimeError(f"failed {dst} (partial kept: {part})")


def walk(path, out, csv_only, stats, dry_run=False):
    for v in list_dir(path):
        p = v["path"]
        if v["type"] == "commit_directory":
            walk(p, out, csv_only, stats, dry_run)
            continue
        if csv_only and not p.lower().endswith(".csv"):
            continue
        stats["n"] += 1
        stats["bytes"] += v.get("size", 0)
        if dry_run:
            continue
        dst = os.path.join(out, p)
        status = download(
            API + urllib.parse.quote(p), dst, v.get("size"))
        if status == "skip":
            stats["skip"] += 1
        else:
            stats["ok"] += 1
        if stats["n"] % 10 == 0 or status != "skip":
            log(f"{status:>12}  {p}  "
                f"({stats['ok']} ok / {stats['skip']} skip)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/ctt")
    ap.add_argument("--all", action="store_true",
                    help="download .log and other files too")
    ap.add_argument("--csv-only", action="store_true",
                    help="default behavior; kept for compatibility")
    ap.add_argument("--vehicles", nargs="*", default=VEHICLES)
    ap.add_argument("--dry-run", action="store_true",
                    help="only count files and bytes")
    args = ap.parse_args()

    stats = {"n": 0, "bytes": 0, "ok": 0, "skip": 0}
    t0 = time.time()
    for veh in args.vehicles:
        log(f"== {veh}")
        walk(veh, args.out, not args.all, stats, args.dry_run)
    dt = time.time() - t0
    log(f"done: {stats['n']} files, "
        f"{stats['bytes'] / 1e9:.2f} GB, "
        f"{stats['ok']} downloaded, {stats['skip']} skipped, "
        f"{dt / 60:.1f} min")
    if args.dry_run:
        log("dry run only; nothing written")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        log("interrupted; rerun the same command to resume")
        sys.exit(130)
