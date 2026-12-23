# Caramel-2 on Windows

[Caramel-2](https://github.com/naklecha/caramel-2) is a 1.1B English text-to-speech model by
[Cloudy](https://cloudy.so), distilled from VoxCPM2 by OpenBMB. The model, its voices and the original code are theirs.

This folder runs it natively on Windows with an NVIDIA card, without WSL: Cloudy's code, written for Apple's MLX, is
rewritten here in PyTorch and uses the same weights. You get a small web page, a command line, a local HTTP server
and two Python functions.

This is an unofficial port, not affiliated with Cloudy. It was made for
[Buddy](https://github.com/Aduneer/orbuddy), a local AI companion that speaks with it.



https://github.com/user-attachments/assets/67dad28e-9490-4a2a-ab95-28f4abde8c03



## What you need

- Windows with an NVIDIA card and a current driver.
- About 3 GB of free memory on the card.
- Python 3.12 (`winget install Python.Python.3.12`).
- About 5 GB of downloads (PyTorch 2.6 GB, model 2.4 GB) and about 10 GB of free disk space.

So far it has run on one machine, a laptop RTX 3060 (6 GB). Other cards are untested. AMD cards
and running on the processor are not supported.

## Install

On this page, click **Code**, then **Download ZIP**. Extract it somewhere with a short path, such as `C:\caramel`.
Right-click in the folder that has `start.cmd`, choose "Open in Terminal", and run these one at a time in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe download.py
```

**RTX 50 cards and newer:** in the second command, write `cu130` instead of `cu126`. You also need NVIDIA driver 580 or
later.

`download.py` lists the file sizes, carries on after an interruption (run it again) and checks every file against a
fixed SHA-256.

## Use

Double-click `start.cmd`. It opens a console window, then the page in your browser. The page shows when the model has
loaded, which can take a minute or more. Type a line and press **Play**. **Save as WAV** keeps what you just heard.

The server stops by itself after 10 minutes without a request, to free the card. Start it again when you need it.
Closing the console window stops it at once.

### Command line

```powershell
.\.venv\Scripts\python.exe say.py "Well <p:500> that worked." --voice caramel-2-male --style happy --out well.wav
```

Each run loads the model again. For more than a line or two, use the server.

### From Python

Run this with `.venv\Scripts\python.exe`, from this folder:

```python
from server import load, say

engine = load()     # once; raises RuntimeError with the reason if it can't
with open("hello.wav", "wb") as f:
    f.write(say(engine, "Hello!", voice="caramel-2-male", style="happy"))
```

The engine says one line at a time: don't share it between threads.

### Over HTTP

Start the server without the page:

```powershell
.\start.cmd --no-browser
```

Then, in another window:

```powershell
Invoke-WebRequest http://127.0.0.1:7861/speak -Method Post -Body '{"text":"Hi!"}' -OutFile hi.wav -UseBasicParsing
```

| Request | Result |
|---|---|
| `GET /` | the page |
| `GET /health` | `ok` once the model is loaded; status 503 while it loads |
| `POST /speak` | a 48 kHz mono WAV file (16 steps) |
| `POST /stream` | raw 16-bit 48 kHz mono, sent while it is spoken (10 steps; `"steps"` 4 to 16) |
| `POST /quit` | stops the server |

The body is JSON: `{"text": "...", "voice": "caramel-2-female", "style": "normal"}`.

## Options

In the text:

- Voices: `caramel-2-female` (default), `caramel-2-male`.
- Styles: `normal`, `thinking`, `happy`, `excited`, `serious`, `shout`.
- Pauses: `<p:200>`, `<p:500>`, `<p:900>`.

| `server.py` / `start.cmd` | |
|---|---|
| `--port 7861` | another port |
| `--ttl 600` | seconds without a request before it stops; `0` keeps it running |
| `--no-browser` | don't open the page |
| `--weights FOLDER` | where the model is |

| `say.py` | |
|---|---|
| `--voice`, `--style` | as above |
| `--out out.wav` | where to save |
| `--steps 16` | 4 to 16; more is slower |
| `--seed 697` | another number gives another take |
| `--weights FOLDER` | where the model is |

`download.py --dest FOLDER` puts the model somewhere else.

## Who can reach the server

It listens on `127.0.0.1` only, so other computers can't. Other websites in your browser can't make it speak, stop it or
read its answers. It has no password: any program on your computer can use it.

## Speed

Measured on a laptop RTX 3060 (6 GB) at 10 steps, with the model loaded and warmed up: about 3x real time (2.9 to 3.7x), and the
first audio received after about 0.2 s. Loading took 16 s. It's slower while something else uses the card. The page
shows the speed of each line on your machine.

## Known limits

- English only.
- Up to 400 characters per line; the server cuts off the rest.
- Now and then a line comes out wrong. Try again with other words, or with another `--seed` in `say.py`.
- One line is made at a time; up to 8 more wait, and beyond that the server answers 503 (busy).
- Each new `steps` value is prepared on first use: that line is slower, and more card memory stays taken until the
  server stops. Stick to one or two values.
- If the server fails in the middle of a line, `/stream` breaks off without its closing chunk, which HTTP clients report
  as an error. The console window shows why.
- This covers one take per line. Cloudy's code also makes several takes and keeps the cleanest, and has its own
  mastering and web page; none of that is here. In place of the mastering there is a high-pass filter and a volume
  adjustment.

## Uninstall

Stop the server and delete this folder. Everything is in it: the Python environment (`.venv`) and the model
(`weights`). pip keeps copies of what it downloaded; `py -3.12 -m pip cache purge` removes them (for all your Python
projects). Python itself can be removed in Windows' settings.

## What was changed

- `caramel_torch.py` is Cloudy's `caramel.py` rewritten from MLX to PyTorch, with only what is needed here: one take,
  streamed. To be fast enough on Windows, each 0.16 s step of speech is recorded once as a CUDA graph and replayed.
- `server.py`, `page.html`, `say.py`, `download.py` and `start.cmd` are additions.
- The model weights are unchanged. They are not part of this folder; `download.py` gets them from
  [Cloudy's repository on Hugging Face](https://huggingface.co/naklecha/caramel-2).

## Credits and licence

- Caramel-2: [Cloudy](https://cloudy.so), [code](https://github.com/naklecha/caramel-2),
  [weights](https://huggingface.co/naklecha/caramel-2).
- Distilled from VoxCPM2 by [OpenBMB](https://github.com/OpenBMB/VoxCPM).

Apache License 2.0, as the original. See `LICENSE` and `NOTICE`. If you pass this on, keep both and credit Cloudy
(cloudy.so).
