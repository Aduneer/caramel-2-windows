# Caramel-2 on Windows

[Caramel-2](https://github.com/naklecha/caramel-2) is a 1.1B English text-to-speech model by
[Cloudy](https://cloudy.so), distilled from VoxCPM2 by OpenBMB. The model, its voices and the original code are theirs.

This folder runs it natively on Windows with an NVIDIA card, without WSL: Cloudy's code, written for Apple's MLX, is
rewritten here in PyTorch and uses the same weights. You get a small web page, a command line, a local HTTP server
that apps such as [Open WebUI and SillyTavern](#from-other-apps-openais-speech-format) can speak with, and two Python
functions.

This is an unofficial port, not affiliated with Cloudy. It was made for
[Buddy](https://github.com/Aduneer/orbuddy), a local AI companion that speaks with it.

| On a laptop RTX 3060 (6 GB) | |
|---|---|
| First sound | after about 0.2 s |
| Speed | about 3x real time: 10.5 minutes of speech in 3 minutes |
| Memory on the card | about 3 GB |
| Loading the model | 16 s |
| Voices | a female and a male one, in six styles, English only |

That is the only machine it has been measured on. [How it was measured](#speed)



https://github.com/user-attachments/assets/67dad28e-9490-4a2a-ab95-28f4abde8c03



## What you need

- Windows with an NVIDIA card and a current driver.
- About 3 GB of free memory on the card.
- Python 3.12 (`winget install Python.Python.3.12`).
- About 5 GB of downloads (PyTorch 2.6 GB, model 2.4 GB) and about 11 GB of free disk space while it installs. About
  7 GB stays in the folder.

So far it has run on one machine, a laptop RTX 3060 (6 GB). Other cards are untested. AMD cards
and running on the processor are not supported.

## Install

1. Download the `caramel-2-windows` ZIP from the
   [latest release](https://github.com/Aduneer/caramel-2-windows/releases/latest). (**Code**, then **Download ZIP** on
   this page gives you the newest files instead, released or not.)
2. Right-click the ZIP, choose **Extract All**, and pick a place with a short path, such as `C:\caramel`.
3. Double-click `install.cmd` in the folder that has `start.cmd`.

It checks your card, its driver and the free disk space, says what it will download, and asks before it begins. It
needs no admin rights and installs nothing outside this folder. If Python 3.12 is missing, it tells you how to get it.
If anything breaks off, double-click it again: it carries on. (A broken-off PyTorch download starts over; the model's
carries on where it was.)

Windows may warn about a file from the internet: "More info", then "Run anyway". Both `.cmd` files are short, so you can
read them first in Notepad.

**Updating from an older copy:** put the new files over the old ones and run `install.cmd` again. It only fetches what is
missing.

### By hand

`install.cmd` does the same as these four commands, run one at a time in PowerShell in this folder:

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
loaded, which can take a minute or more. Type or paste a text of up to 10,000 characters and press **Play**; it starts
speaking right away. **Save as WAV** keeps what you just heard.

The server stops by itself after 10 minutes without a request, to free the card. Start it again when you need it.
Closing the console window stops it at once.

### Command line

```powershell
.\.venv\Scripts\python.exe say.py "Well <p:500> that worked." --voice caramel-2-male --style happy --out well.wav
```

To read out a text file: `--file story.txt` instead of the text. Each run loads the model again. For more than a few
texts, use the server.

### From Python

Run this with `.venv\Scripts\python.exe`, from this folder:

```python
from server import load, say

engine = load()     # once; raises RuntimeError with the reason if it can't
with open("hello.wav", "wb") as f:
    f.write(say(engine, "Hello!", voice="caramel-2-male", style="happy"))
```

The engine says one text at a time: don't share it between threads.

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
| `POST /v1/audio/speech` | speech for apps made for OpenAI's format, see below |
| `GET /v1/models`, `GET /v1/audio/voices` | what such apps ask to fill their lists |
| `POST /quit` | stops the server |

For `/speak` and `/stream` the body is JSON: `{"text": "...", "voice": "caramel-2-female", "style": "normal"}`.

### From other apps (OpenAI's speech format)

Many apps can use a speech server of your own if it speaks OpenAI's format. This one does. Start it with

```powershell
.\start.cmd --no-browser --ttl 0
```

so that it doesn't stop after 10 quiet minutes, and give the app the address `http://127.0.0.1:7861/v1`. If it wants an
API key, type anything: it isn't checked, and nothing leaves your computer.

**Open WebUI** (its settings as of version 0.14.3): Admin Panel, Settings, Audio, under Text-to-Speech:

- Text-to-Speech Engine: `OpenAI`
- API Base URL: `http://127.0.0.1:7861/v1`
- API Key: anything
- TTS Voice: `caramel-2-female`, or another from the list
- TTS Model: `caramel-2`

If Open WebUI runs in Docker Desktop, it reaches your computer under another name, which this server refuses unless you
allow it: start it with `--allow-host host.docker.internal` added, and use `http://host.docker.internal:7861/v1`.

**SillyTavern** (tried with version 1.20.1): Extensions, TTS, provider `OpenAI Compatible`:

- Provider Endpoint: `http://127.0.0.1:7861/v1/audio/speech` (the whole address)
- Model: `caramel-2`
- Available Voices: `caramel-2-female,caramel-2-male,caramel-2-female-happy` and whichever others you like
- Speed: leave it at 1. To hear it faster, use **Audio Playback Speed**, further up
- Then tick **Enabled**, open a chat, and pick a voice for each character at the bottom

Also tick **Narrate by paragraphs (when not streaming)**. SillyTavern waits for the whole sound before it plays: here a
greeting of 785 characters in one paragraph took 15 seconds to start, and a short paragraph about one.

The SillyTavern settings were tried in the app itself, on Windows without Docker: both voices, a style, paragraphs and
the playback speed. The ones for Open WebUI come from its source code, and requests of the same form were tried here,
but the app was not run. Neither was Docker.

What it understands:

| Field | |
|---|---|
| `input` | the text, up to 10,000 characters |
| `voice` | `caramel-2-female` or `caramel-2-male`, with a style behind it if you like: `caramel-2-male-happy` |
| `response_format` | `mp3` (default, 128 kbit/s), `wav` (48 kHz) or `pcm` (24 kHz, as OpenAI's) |
| `style`, `steps` | extras of this server: a style by name, and 4 to 16 steps (10 if left out) |
| `instructions` | only the name of a style works; other words have no effect |
| `model` | anything |

OpenAI's own voice names work too, for apps that offer nothing else, but they only choose between the two voices here
and sound like those: `alloy`, `coral`, `marin`, `nova`, `sage` and `shimmer` give the female one, `ash`, `ballad`,
`cedar`, `echo`, `fable`, `onyx` and `verse` the male one. Other names, other formats and any `speed` but 1 are answered
with an error that says what works. `mp3` and `pcm` are sent while they are made; `wav` comes when all of it is done.

With OpenAI's Python package:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:7861/v1", api_key="none")
with client.audio.speech.with_streaming_response.create(
        model="caramel-2", voice="caramel-2-male-happy", input="Hello there!") as speech:
    speech.stream_to_file("hello.mp3")
```

## Long texts

Lines of up to 400 characters are said in one go. Longer texts, up to 10,000 characters (about 11 minutes), are cut into
parts of up to 300 characters, at the end of a sentence where there is one, and said one after another in the same voice.
Playing starts with the first part. This works the same in the page, `say.py`, `say()` and every address of the server.

- Paragraphs (an empty line between them) get a longer pause than sentences. Pause tags work anywhere.
- If a short line comes in while a long text is being made, the two take turns, part by part. The short one then waits a
  few seconds at most, not for the end of the long one.
- When the listener stops or hangs up, the rest isn't made.
- `/speak` and `/stream` used to cut texts off at 400 characters without a word. Now they say all of it, and answer with
  an error (400) above 10,000. `/speak` sends its file when all of it is done, which takes minutes for a very long text:
  `/stream` is better for those.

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
| `--allow-host NAME` | also answer programs that reach it by this name, such as `host.docker.internal` |
| `--weights FOLDER` | where the model is |

| `say.py` | |
|---|---|
| `--voice`, `--style` | as above |
| `--file story.txt` | read out this text file (UTF-8) instead |
| `--out out.wav` | where to save |
| `--steps 16` | 4 to 16; more is slower |
| `--seed 697` | another number gives another take |
| `--weights FOLDER` | where the model is |

`download.py --dest FOLDER` puts the model somewhere else.

## Who can reach the server

It listens on `127.0.0.1` only, so other computers can't. Other websites in your browser can't make it speak, stop it or
read its answers. It has no password: any program on your computer can use it. `--allow-host` lets programs in
through one more name; web pages of others stay out, and it still listens on `127.0.0.1` only.

## Speed

Measured on a laptop RTX 3060 (6 GB) at 10 steps, with the model loaded and warmed up: about 3x real time (2.9 to 3.7x), and the
first audio received after about 0.2 s. Loading took 16 s. It's slower while something else uses the card. The page
shows the speed of each text on your machine. A text of 9,900 characters became 10.5 minutes of speech in 3 minutes.

## Known limits

- English only.
- Up to 10,000 characters per text.
- Now and then a line, or a part of a long text, comes out wrong. Try again with other words, or with another `--seed` in
  `say.py`. Ordinary prose works best. Headings in capitals, web addresses and legal texts full of section numbers often
  come out garbled.
- One part is made at a time. Up to 8 texts wait their turn, and beyond that the server answers 503 (busy).
- Each new `steps` value is prepared on first use: that line is slower, and more card memory stays taken until the
  server stops. Stick to one or two values.
- If the server fails in the middle of a text, `/stream` breaks off without its closing chunk, which HTTP clients report
  as an error. The console window shows why.
- `install.cmd` was tried on the one machine above, with an RTX 3060. Its choice for RTX 50 cards is untested.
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
- `server.py`, `longtext.py` (cuts long texts into parts), `page.html`, `say.py`, `download.py`, `install.py`,
  `install.cmd` and `start.cmd` are additions.
- The model weights are unchanged. They are not part of this folder; `download.py` gets them from
  [Cloudy's repository on Hugging Face](https://huggingface.co/naklecha/caramel-2).

## Credits and licence

- Caramel-2: [Cloudy](https://cloudy.so), [code](https://github.com/naklecha/caramel-2),
  [weights](https://huggingface.co/naklecha/caramel-2).
- Distilled from VoxCPM2 by [OpenBMB](https://github.com/OpenBMB/VoxCPM).
- MP3 is made by [LAME](https://lame.sourceforge.io) through [lameenc](https://github.com/chrisstaite/lameenc), which pip
  installs as a package of its own (LGPL). It isn't part of this folder's code.

Apache License 2.0, as the original. See `LICENSE` and `NOTICE`. If you pass this on, keep both and credit Cloudy
(cloudy.so).
