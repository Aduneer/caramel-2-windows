"""Say a text with Caramel-2 and save it as a WAV file.

  python say.py "Hello" --voice caramel-2-female --out hello.wav
  python say.py --file story.txt --out story.wav
"""

import argparse
import sys
from pathlib import Path

from server import HERE, MAX_CHARS, SEED, STYLES, VOICES, explain, load, say, too_long


def main():
    ap = argparse.ArgumentParser(description="Say a text with Caramel-2 and save it as a 48 kHz mono WAV.")
    ap.add_argument("text", nargs="?", help=f"what to say (English, up to {MAX_CHARS} characters). "
                                            "Pauses: <p:200> <p:500> <p:900>")
    ap.add_argument("--file", type=Path, help="or: a text file (UTF-8) to read out")
    ap.add_argument("--voice", choices=VOICES, default=VOICES[0])
    ap.add_argument("--style", choices=STYLES, default="normal")
    ap.add_argument("--out", type=Path, default=Path("out.wav"))
    ap.add_argument("--steps", type=int, default=16, choices=range(4, 17), metavar="4-16",
                    help="more is slower (default 16)")
    ap.add_argument("--seed", type=int, default=SEED, help="another number, another take")
    ap.add_argument("--weights", type=Path, default=HERE / "weights", help="folder that download.py filled")
    args = ap.parse_args()
    if (args.text is None) == (args.file is None):
        ap.error("give either a text or --file")
    try:
        text = (args.file.read_text(encoding="utf-8-sig") if args.file else args.text).strip()
    except (OSError, UnicodeDecodeError) as e:
        ap.error(f"can't read {args.file}: {e}")
    if not text:
        ap.error("there is no text")
    if len(text) > MAX_CHARS:
        ap.error(too_long(text))
    print("Loading the model...", flush=True)
    try:
        engine = load(args.weights)
        print("Speaking..." if len(text) < 1000 else "Speaking... A long text can take some minutes.", flush=True)
        data = say(engine, text, args.voice, args.style, args.steps, args.seed)
        args.out.write_bytes(data)
    except (RuntimeError, ValueError, OSError) as e:
        sys.exit(explain(e))
    print(f"Saved {args.out} ({(len(data) - 44) / 2 / 48000:.1f} s)")


if __name__ == "__main__":
    main()
