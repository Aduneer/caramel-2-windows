"""Caramel-2 behind a small HTTP server, on an NVIDIA card. Only this computer can reach it (127.0.0.1).

  GET  /        a page to type text and hear it
  POST /speak   {"text": "...", "style": "normal", "voice": "caramel-2-female"}
                -> 48 kHz mono WAV
  POST /stream  the same, plus "steps" (4-16, default 10)
                -> raw 16-bit 48 kHz mono, sent while it is being spoken
  GET  /health  -> "ok" once the model is loaded (503 while it loads)
  POST /quit    -> exits now, freeing the GPU memory

It exits by itself after --ttl seconds without a request (default 10 minutes; 0 keeps it running).

It can also be used from Python, without the server: see load() and say().
"""

import argparse
import io
import json
import math
import os
import queue
import sys
import threading
import time
import traceback
import wave
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))           # so that `python -I` finds the files next to this one too

from download import FILES              # noqa: E402

VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = ("normal", "thinking", "happy", "excited", "serious", "shout")
SEED = 697
MAX_CHARS = 400
MAX_BODY = 65536                        # bytes in a request
MAX_WAITING = 8                         # lines that may wait their turn
NEW_CARD = 10                           # CUDA "compute capability" from which a card needs a CUDA 13 build (RTX 50)
TORCH_CU130 = (r".\.venv\Scripts\python.exe -m pip install --force-reinstall torch==2.14.1 "
               "--index-url https://download.pytorch.org/whl/cu130")
TORCH_CU126 = TORCH_CU130.replace("cu130", "cu126")


class Leveler:
    """Caramel's own mastering needs the whole line; here a high-pass and a gain stand in for it. The gain starts
    from `usual` (what this voice needed before) and leans on the line's own level as more of it is heard."""

    def __init__(self, usual=1.9):
        from scipy import signal
        self.signal = signal
        self.sos = signal.butter(2, 72, btype="highpass", fs=48000, output="sos")
        self.zi = signal.sosfilt_zi(self.sos) * 0
        self.usual, self.gain, self.frames = usual, None, []

    def __call__(self, chunk, last=False):
        """A piece of the vocoder's sound -> 16-bit PCM bytes."""
        import numpy as np
        y, self.zi = self.signal.sosfilt(self.sos, np.asarray(chunk, np.float64), zi=self.zi)
        n = len(y) // 960                       # 20 ms: only those with speech in them count
        frames = self.frames
        frames.extend(np.mean(y[:n * 960].reshape(n, 960) ** 2, axis=1))
        peak = max(frames, default=0)
        loud = [f for f in frames if f > peak * 0.03]
        heard = len(loud) * 0.02
        own = min(6.0, max(0.7, 0.14 / (np.sqrt(np.mean(loud)) or 1e-9))) if peak > 1e-6 else self.usual
        to = float(np.exp((np.log(self.usual) * 0.4 + np.log(own) * heard) / (0.4 + heard)))
        ramp = np.linspace(self.gain or to, to, len(y))
        self.gain = to
        pcm = 0.86 * np.tanh(y * ramp / 0.86)   # rounds off a peak instead of clipping it
        if last:                                # it may stop within a breath: let it out, then a moment of nothing
            k = min(len(pcm), 960)
            pcm[len(pcm) - k:] *= np.linspace(1, 0, k)
            pcm = np.concatenate([pcm, np.zeros(5760)])
        return (pcm * 32767).astype("<i2").tobytes()


def missing_weights(weights):
    """What to tell someone whose model isn't (all) there; None if it is."""
    bad = [name for name, size, _ in FILES
           if not (weights / name).is_file() or (weights / name).stat().st_size != size]
    if bad:
        return (f"The model isn't downloaded yet (missing or incomplete in {weights}: {', '.join(bad)}).\n"
                r"Run: .\.venv\Scripts\python.exe download.py")
    return None


def explain(error):
    """An error in words for whoever is at the keyboard."""
    text = str(error)
    if "out of memory" in text.lower():
        return ("Not enough free memory on the graphics card: Caramel needs about 3 GB. "
                "Close games and other programs that use the card, then try again.")
    return text or type(error).__name__


def load(weights=HERE / "weights"):
    """The engine, warmed up. Needs an NVIDIA card. RuntimeError says what is wrong."""
    weights = Path(weights)
    problem = missing_weights(weights)
    if problem:
        raise RuntimeError(problem)
    try:
        import numpy                    # noqa: F401
        import scipy.signal             # noqa: F401
        import torch
        from caramel_torch import CaramelEngine
    except ImportError as e:
        raise RuntimeError(f"A package is missing ({e}). Follow \"Install\" in README.md, "
                           "and start this with the Python in .venv.") from e
    except OSError as e:
        raise RuntimeError(f"PyTorch doesn't load ({e}). Often Microsoft's Visual C++ runtime is missing: "
                           "https://aka.ms/vs/17/release/vc_redist.x64.exe") from e
    if not torch.version.cuda:
        raise RuntimeError(f"This PyTorch was built without CUDA. Replace it with:\n{TORCH_CU126}\n"
                           "(for an RTX 50 card or newer, use cu130 instead of cu126)")
    if not torch.cuda.is_available():
        raise RuntimeError("No usable NVIDIA graphics card found. Caramel needs one. If you have one, update its "
                           "driver from nvidia.com and restart.")
    if torch.cuda.get_device_capability()[0] >= NEW_CARD and int(torch.version.cuda.split(".")[0]) < 13:
        raise RuntimeError("This graphics card needs a newer build of PyTorch (and NVIDIA driver 580 or later). "
                           f"Replace it with:\n{TORCH_CU130}")
    try:
        free = torch.cuda.mem_get_info()[0]
        if free < 3e9:
            print(f"[voice] warning: only {free / 1e9:.1f} GB free on the graphics card, Caramel needs about 3 GB. "
                  "It may fail or be very slow.", flush=True)
        engine = CaramelEngine(weights)
        # gets the card going now, not on the first real line
        for _ in speak_pieces(engine, "Hi there, nice to meet you.", VOICES[0], "normal", 10, Leveler()):
            pass
    except Exception as e:
        raise RuntimeError(f"Caramel didn't start: {explain(e)}") from e
    return engine


def speak_pieces(engine, text, voice, style, steps, level, seed=SEED, cancelled=lambda: False):
    """The line as it's spoken, as 16-bit PCM in 320 ms pieces."""
    import torch
    state, pending = {}, []
    for patch in engine.patches(text, voice, seed, steps, style):
        if cancelled():
            return
        # Sent once the next one's there: so the last is known as the last. Not the first pair, which is waited for.
        if len(pending) == 2:
            yield level(engine.vocoder.decode(torch.cat(pending, 1), state))
            pending.clear()
        pending.append(patch)
    if pending and not cancelled():
        yield level(engine.vocoder.decode(torch.cat(pending, 1), state), last=True)


def wav(pcm):
    """16-bit 48 kHz mono PCM -> the bytes of a WAV file."""
    f = io.BytesIO()
    with wave.open(f, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes(pcm)
    return f.getvalue()


def say(engine, text, voice=VOICES[0], style="normal", steps=16, seed=SEED):
    """One line -> the bytes of a WAV file. `engine` is what load() gave. ValueError says what can't be said."""
    text = text.strip()
    if not text:
        raise ValueError("there is no text")
    if len(text) > MAX_CHARS:
        raise ValueError(f"the text is too long: {len(text)} characters, up to {MAX_CHARS} work")
    if voice not in VOICES:
        raise ValueError("voice must be one of: " + ", ".join(VOICES))
    if style not in STYLES:
        raise ValueError("style must be one of: " + ", ".join(STYLES))
    if steps not in range(4, 17):
        raise ValueError("steps must be a whole number from 4 to 16")
    return wav(b"".join(speak_pieces(engine, text, voice, style, steps, Leveler(), seed=seed)))


class Job:
    def __init__(self, kind, text, voice, style, steps):
        self.kind, self.text, self.voice, self.style, self.steps = kind, text, voice, style, steps
        self.out = queue.Queue()        # bytes, then None; or an exception
        self.cancel = False             # the client hung up


class Server(ThreadingHTTPServer):
    # Windows would otherwise let a second program listen on a port that is taken.
    allow_reuse_address = os.name != "nt"


def main():
    ap = argparse.ArgumentParser(description="Caramel-2 as a local HTTP server with a small web page (127.0.0.1 only).")
    ap.add_argument("--weights", type=Path, default=HERE / "weights", help="folder that download.py filled")
    ap.add_argument("--port", type=int, default=7861)
    ap.add_argument("--ttl", type=int, default=600, help="exit after this many idle seconds; 0: never")
    ap.add_argument("--no-browser", action="store_true", help="don't open the page in the browser")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # so an emoji in a line can't break the log
    problem = missing_weights(args.weights)
    if problem:
        sys.exit(problem)

    url = f"http://127.0.0.1:{args.port}"
    hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    origins = {"http://" + h for h in hosts}
    page = (HERE / "page.html").read_bytes()
    jobs = queue.Queue(MAX_WAITING)
    last_used = time.monotonic()
    health = (503, "loading")           # (200, "ok") once the model is there; (500, why) if it can't load
    stream_gain = {}                    # per voice and tone: the level the last streamed line needed

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"       # for a stream in chunks: only a whole one gets the closing chunk
        timeout = 30                        # seconds a client may leave its connection hanging

        def _send(self, code, body, ctype="text/plain; charset=utf-8", headers=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            for name, value in headers:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def _refused(self):
            """Keeps other websites out: they can send requests to this address, or point a name of theirs at it
            (DNS rebinding). Programs send no Origin; a browser does, on every POST from another site."""
            origin = self.headers.get("Origin")
            if self.headers.get("Host", "").lower() in hosts and (origin is None or origin in origins):
                return False
            self._send(403, b"refused: only this computer's own page and programs may ask")
            return True

        def do_GET(self):
            nonlocal last_used
            if self._refused():
                return
            if self.path == "/":
                self._send(200, page, "text/html; charset=utf-8", [
                    ("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                     "style-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'"),
                    ("Cache-Control", "no-store")])
            elif self.path == "/health":
                last_used = time.monotonic()
                self._send(health[0], health[1].encode())
            else:
                self._send(404, b"not found")

        def do_POST(self):
            nonlocal last_used
            if self._refused():
                return
            last_used = time.monotonic()
            if self.path == "/quit":
                self._send(200, b"bye")
                threading.Thread(target=lambda: (time.sleep(0.2), os._exit(0)), daemon=True).start()
                return
            if self.path not in ("/speak", "/stream"):
                self._send(404, b"not found")
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= MAX_BODY:
                    self._send(413, b"the request is too long")
                    return
                req = json.loads(self.rfile.read(length) or b"{}")
                text = str(req.get("text", "")).strip()[:MAX_CHARS]
                style = req.get("style", "normal") if req.get("style") in STYLES else "normal"
                voice = str(req.get("voice", VOICES[0]))
                steps = int(req.get("steps", 10))
                if not text:
                    raise ValueError("no text")
                if voice not in VOICES:
                    raise ValueError("voice must be one of: " + ", ".join(VOICES))
            except Exception as e:
                self._send(400, str(e).encode())
                return
            if health[0] != 200:
                self._send(503, b"the model is still loading")
                return
            job = Job(self.path[1:], text, voice, style, steps)
            try:
                jobs.put_nowait(job)
            except queue.Full:
                self._send(503, b"busy: too many lines are waiting already, try again in a moment")
                return
            first = job.out.get()           # the file, or a stream's first piece: an error can still be told
            if isinstance(first, Exception):
                self._send(500, explain(first).encode())
                return
            if job.kind == "speak":
                self._send(200, first, "audio/wav")
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("X-Rate", "48000")
                self.send_header("Connection", "close")
                chunked = self.request_version != "HTTP/1.0"
                if chunked:
                    self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                item = first
                while item is not None and not isinstance(item, Exception):
                    self.wfile.write(b"%x\r\n%b\r\n" % (len(item), item) if chunked else item)
                    item = job.out.get()
                if item is None and chunked:       # after an error it's left out: the client sees the line broke off
                    self.wfile.write(b"0\r\n\r\n")
            except OSError:
                job.cancel = True                  # the client stopped listening

        def log_message(self, *a):
            pass

    def run(job):
        """/stream: pieces as they are made, 10 steps. /speak: the whole line as a WAV file, 16 steps."""
        t = time.monotonic()
        steps = 16 if job.kind == "speak" else max(4, min(16, job.steps))
        # Per tone too: after a shouted line, a calm one would have come out far too quiet.
        key = (job.voice, job.style)
        usual = stream_gain.get(key, stream_gain.get((job.voice, "normal"), 1.9))
        level, total, pieces = Leveler(usual), 0, []
        for pcm in speak_pieces(engine, job.text, job.voice, job.style, steps, level, cancelled=lambda: job.cancel):
            total += len(pcm) // 2
            (pieces.append if job.kind == "speak" else job.out.put)(pcm)
        if total > 48000 and level.gain:
            stream_gain[key] = math.exp(0.7 * math.log(usual) + 0.3 * math.log(level.gain))
        if job.kind == "speak":
            job.out.put(wav(b"".join(pieces)))
        print(f"[voice] {job.kind}: {total / 48000:.1f} s in {time.monotonic() - t:.1f} s, "
              f"{job.voice} {job.style}", flush=True)

    def idle_exit():
        while True:
            time.sleep(min(15, args.ttl))
            if not jobs.unfinished_tasks and time.monotonic() - last_used > args.ttl:
                print("[voice] idle, stopping to free the graphics card", flush=True)
                os._exit(0)

    # The port first: if it's taken, that is said at once, and the page can show that the model is loading.
    try:
        web = Server(("127.0.0.1", args.port), Handler)
    except OSError as e:
        sys.exit(f"Can't use port {args.port} ({e.strerror}). Another program has it. If that is Caramel, already "
                 f"running, open {url} in your browser. Otherwise choose another one, for example --port 7865")
    threading.Thread(target=web.serve_forever, daemon=True).start()
    if not args.no_browser:
        print(f"[voice] about to open {url} in your browser (start with --no-browser to skip that)", flush=True)
        time.sleep(1.5)
        webbrowser.open(url)

    print("[voice] loading the model, this can take a minute or more...", flush=True)
    t = time.monotonic()
    try:
        engine = load(args.weights)
    except Exception as e:
        if e.__cause__:
            traceback.print_exception(e.__cause__)
        health = (500, explain(e))
        time.sleep(5)                   # long enough for an open page to ask, and show why
        sys.exit(explain(e))
    last_used = time.monotonic()
    health = (200, "ok")
    print(f"[voice] ready in {time.monotonic() - t:.1f} s on {url}  (Ctrl+C stops it)", flush=True)
    if args.ttl > 0:
        threading.Thread(target=idle_exit, daemon=True).start()

    # The HTTP threads only pass jobs in and bytes out. The model works on this one thread, one line at a time.
    while True:
        try:
            job = jobs.get(timeout=0.5)     # a timeout, so Ctrl+C gets through on Windows
        except queue.Empty:
            continue
        try:
            run(job)
        except Exception as e:
            traceback.print_exc()
            job.out.put(e)
        finally:
            if job.kind == "stream":
                job.out.put(None)
            last_used = time.monotonic()
            jobs.task_done()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
