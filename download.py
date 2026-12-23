"""Fetch Caramel-2's weight files from Hugging Face, at one pinned revision, and check them.

Standard library only. A stopped download carries on where it was: run it again.
"""

import argparse
import errno
import hashlib
import http.client
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/naklecha/caramel-2/resolve/c9d3330b16626cbbf49339387c67386326aed792/"
FILES = [  # name, size in bytes, SHA-256
    ("LICENSE", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    ("NOTICE", 517, "fbcaaf333db910e44f017df16ef68cc35e75f0e822a4a09b4f06dd9e67404ce1"),
    ("config.json", 4171, "8e1d5c0363d9cc824d7ac4030c7e67234c4a518566d9ad15b9275b634d2b937e"),
    ("tokenizer.json", 3676772, "f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20"),
    ("voices.safetensors", 1789343, "d7d9b56e15e1a2be6a4200cfae415a86f3c91ef6122a85a1a35ff747dd6f76f1"),
    ("vocoder.safetensors", 182957428, "ca9f684d651c06ce388a091300afac81675102c10a11b39f4454adc721fe1e73"),
    ("model.safetensors", 2201743416, "8b450164f911c252e4bf3c6814acc4baf7c1c77d9c991fa0c129da07a87ff08a"),
]
TRIES = 5


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def human(n):
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} kB"


def fetch(url, name, size, sha, folder):
    done, part = folder / name, folder / (name + ".part")
    if done.is_file() and done.stat().st_size == size and sha256(done) == sha:
        print(f"{name}: already there, checked")
        return
    for attempt in range(1, TRIES + 1):
        have = part.stat().st_size if part.is_file() else 0
        if have > size:
            part.unlink()
            have = 0
        try:
            if have < size:
                headers = {"User-Agent": "caramel-2-download"}
                if have:
                    headers["Range"] = f"bytes={have}-"
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                    if have and r.status != 206:        # the server can't carry on: from the start
                        have = 0
                    shown = 0.0
                    with open(part, "ab" if have else "wb") as out:
                        while chunk := r.read(1 << 20):
                            out.write(chunk)
                            have += len(chunk)
                            if time.monotonic() - shown > 1 or have >= size:
                                shown = time.monotonic()
                                print(f"\r{name}: {human(have)} of {human(size)}   ", end="", flush=True)
                print()
            got = part.stat().st_size
            if got == size:
                if sha256(part) == sha:
                    os.replace(part, done)
                    print(f"{name}: checked")
                    return
                part.unlink()
                print(f"{name}: the hash is wrong, fetching it again")
            elif got > size:
                part.unlink()
                print(f"{name}: too long, fetching it again")
            else:
                print(f"{name}: stopped early, carrying on")
        except urllib.error.HTTPError as e:
            if e.code in (404, 410):
                sys.exit(f"{name} isn't at its address any more: {url}")
            print(f"\n{name}: the server answered {e.code}")
        except (OSError, http.client.HTTPException) as e:
            if getattr(e, "errno", None) == errno.ENOSPC:
                sys.exit("\nThe disk is full. Make some room and run this again, it carries on.")
            print(f"\n{name}: {e}")
        if attempt < TRIES:
            time.sleep(2 * attempt)
    sys.exit(f"Could not fetch {name}. Run this again to carry on.")


def main():
    ap = argparse.ArgumentParser(description="Download and check Caramel-2's weights.")
    ap.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent / "weights", help="where to put them")
    args = ap.parse_args()
    print("Files from Hugging Face (naklecha/caramel-2), by Cloudy, Apache 2.0:")
    for name, size, _ in FILES:
        print(f"  {name:22}{human(size):>10}")
    print(f"  {'total':22}{human(sum(f[1] for f in FILES)):>10}")
    args.dest.mkdir(parents=True, exist_ok=True)
    for name, size, sha in FILES:
        fetch(BASE + name, name, size, sha, args.dest)
    print(f"All files are in {args.dest}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run it again to carry on.")
