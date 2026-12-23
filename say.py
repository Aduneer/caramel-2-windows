"""Say a line with Caramel-2 and save it as a WAV file.

  python say.py "Hello" --voice caramel-2-female --out hello.wav
"""

import argparse
import sys
from pathlib import Path

from server import HERE, MAX_CHARS, SEED, STYLES, VOICES, explain, load, say


def main():
    ap = argparse.ArgumentParser(description="Say a line with Caramel-2 and save it as a 48 kHz mono WAV.")
    ap.add_argument("text", help="what to say (English). Pauses: <p:200> <p:500> <p:900>")
    ap.add_argument("--voice", choices=VOICES, default=VOICES[0])
    ap.add_argument("--style", choices=STYLES, default="normal")
    ap.add_argument("--out", type=Path, default=Path("out.wav"))
    ap.add_argument("--steps", type=int, default=16, choices=range(4, 17), metavar="4-16",
                    help="more is slower (default 16)")
    ap.add_argument("--seed", type=int, default=SEED, help="another number, another take")
    ap.add_argument("--weights", type=Path, default=HERE / "weights", help="folder that download.py filled")
    args = ap.parse_args()
    text = args.text.strip()
    if not text:
        ap.error("there is no text")
    if len(text) > MAX_CHARS:
        ap.error(f"keep it under {MAX_CHARS} characters; long lines go wrong more often")
    print("Loading the model...", flush=True)
    try:
        engine = load(args.weights)
        data = say(engine, text, args.voice, args.style, args.steps, args.seed)
        args.out.write_bytes(data)
    except (RuntimeError, OSError) as e:
        sys.exit(explain(e))
    print(f"Saved {args.out} ({(len(data) - 44) / 2 / 48000:.1f} s)")


if __name__ == "__main__":
    main()
