"""Sets up everything Caramel-2 needs, in this folder: install.cmd runs it. Safe to run again: it carries on.

Standard library only. It needs no admin rights and changes nothing outside this folder, except pip's own cache of
downloads.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from download import FILES, human
from server import HERE, NEW_CARD

TORCH = "2.14.1"
BUILDS = {  # NVIDIA's name for it: (bytes to download, oldest driver it works with)
    "cu126": (2602768778, 528),
    "cu130": (1990608063, 580),
}
OTHERS = 90e6                           # numpy, scipy and the other small packages
ROOM_VENV, ROOM_PIP, SPARE = 4.8e9, 5.4e9, 0.5e9    # on disk: installed, pip's two copies meanwhile, and a margin
DEEPEST = 160                           # characters of the longest path that gets made in here
VENV = HERE / ".venv"
PYTHON = VENV / "Scripts" / "python.exe"


def stop(message):
    sys.exit("\n" + message)


def ask(*command):
    """What a program prints; None if it isn't there or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=180)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def find_card():
    """The build of PyTorch for the NVIDIA card in this computer."""
    smi = shutil.which("nvidia-smi") or str(Path(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "nvidia-smi.exe"))
    lines = ask(smi, "--query-gpu=compute_cap,memory.total,driver_version,name", "--format=csv,noheader,nounits")
    cards = []
    for line in (lines or "").splitlines():
        cap, memory, driver, name = [x.strip() for x in line.split(",", 3)]
        if re.fullmatch(r"\d+\.\d+", cap):
            cards.append((float(cap), float(memory) if memory.isdigit() else 0, int(driver.split(".")[0]), name))
    if not cards:
        stop("No NVIDIA graphics card answered. Caramel needs one; AMD and Intel cards don't work.\n"
             "If this computer has an NVIDIA card, install its current driver from https://www.nvidia.com/drivers,\n"
             "restart, and run install.cmd again. Nothing was downloaded.")
    cap, memory, driver, name = max(cards)
    build = "cu130" if cap >= NEW_CARD else "cu126"
    print(f"Graphics card: {name}, driver {driver}")
    if cap < 5:
        stop("This card is too old for PyTorch, which Caramel runs on. Nothing was downloaded.")
    if driver < BUILDS[build][1]:
        stop(f"Its driver is too old: version {BUILDS[build][1]} or later is needed. Get the current one from\n"
             "https://www.nvidia.com/drivers, restart, and run install.cmd again. Nothing was downloaded.")
    if memory and memory < 3500:
        print(f"Careful: it has only {memory / 1024:.0f} GB of memory. Caramel needs about 3 GB free, so it may not fit.")
    return build


def check_path():
    longest = len(str(HERE)) + DEEPEST
    if longest < 260:
        return
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as key:
            if winreg.QueryValueEx(key, "LongPathsEnabled")[0]:
                return
    except OSError:
        pass
    stop(f"This folder's path is too long for Windows ({len(str(HERE))} characters, up to {259 - DEEPEST} work).\n"
         r"Move the folder somewhere shorter, such as C:\caramel, and run install.cmd there.")


def check_room(needs):
    """needs: (folder, bytes) pairs; those on one drive add up."""
    drives = {}
    for folder, size in needs:
        drives[Path(folder).resolve().anchor] = drives.get(Path(folder).resolve().anchor, 0) + size
    for drive, size in drives.items():
        free = shutil.disk_usage(drive).free
        if size and free < size + SPARE:
            stop(f"Not enough room on {drive} : {human(free)} free, about {human(size + SPARE)} needed.\n"
                 "Make some room and run install.cmd again. Nothing was downloaded.")


def run(what, *command):
    print(f"\n== {what}", flush=True)
    try:
        code = subprocess.run(command, cwd=HERE).returncode
    except OSError as e:
        stop(f"That didn't work: {e}")
    return code == 0


def pip(what, *args):
    if not run(what, PYTHON, "-m", "pip", "--disable-pip-version-check", "install", "--timeout", "60",
               "--retries", "10", *args):
        stop("That didn't work; the lines above say why. Most often the internet connection broke off, or the disk\n"
             "is full. Run install.cmd again: what is finished is kept, a download that broke off starts over.")


def main():
    print("Caramel-2 setup\n")
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        stop("This is for Windows, with Python 3.12. Double-click install.cmd, which looks for it.")
    build = find_card()
    check_path()

    venv = ask(PYTHON, "-c", "import sys, pip; print(sys.version_info[:2])") == "(3, 12)"
    wanted = f"{TORCH}+{build}"
    # imported, not just looked up: a copy that broke off half-way would still have its name there
    torch = venv and ask(PYTHON, "-c", "import torch; print(torch.__version__)") == wanted
    weights = HERE / "weights"
    model = 0
    for name, size, _ in FILES:
        for file, whole in ((weights / name, True), (weights / (name + ".part"), False)):
            have = file.stat().st_size if file.is_file() else 0
            if have == size or (have and not whole and have < size):
                size -= have
                break
        model += size
    if torch:
        check_room([(HERE, model)])
    else:                               # one of pip's copies is gone again by the time the model comes
        check_room([(HERE, ROOM_VENV + max(0, model - ROOM_PIP / 2)), (tempfile.gettempdir(), ROOM_PIP)])

    if not torch or model:
        print("\nThis will be downloaded:")
        if not torch:
            print(f"  PyTorch {wanted}, from pytorch.org{human(BUILDS[build][0]):>18}")
            print(f"  small Python packages, from pypi.org{'about ' + human(OTHERS):>18}")
        if model:
            print(f"  Caramel-2, by Cloudy, from huggingface.co{human(model):>12}")
        print(f"\nAll of it goes into {HERE}\nTo stop at any time, close this window. Run install.cmd again to carry on.")
        try:
            input("\nPress Enter to begin. ")
        except EOFError:
            pass

    if not venv:
        again = VENV.exists()
        if not run("Making a Python environment in .venv" + (" again: the one there is not usable" if again else ""),
                   sys.executable, "-m", "venv", *(["--clear"] if again else []), VENV):
            stop("Python couldn't make its environment here. If Caramel is running, close it and try again. Otherwise\n"
                 r"move this folder to a place you can write to, such as C:\caramel.")
    if torch:
        print(f"\n== PyTorch {wanted}: already there")
    else:
        pip(f"PyTorch {wanted}, the largest part. Installing it takes a few minutes after the download",
            "--force-reinstall", f"torch=={wanted}", "--index-url", f"https://download.pytorch.org/whl/{build}")
    pip("Small packages", "-r", "requirements.txt")
    if not run("The model", PYTHON, "download.py"):
        stop("The model isn't complete yet. Run install.cmd again: it carries on where it stopped.")

    print("\n== Checking that it starts", flush=True)
    check = ("import torch, scipy.signal, lameenc, caramel_torch, sys\n"
             "sys.exit(0 if torch.cuda.is_available() else 'PyTorch does not find the graphics card.')")
    if subprocess.run([PYTHON, "-c", check], cwd=HERE).returncode:
        stop("Everything is there, but it doesn't start yet; the lines above say why. If they mention a DLL, install\n"
             "Microsoft's Visual C++ runtime: https://aka.ms/vs/17/release/vc_redist.x64.exe\n"
             "Otherwise update the NVIDIA driver and restart. Then run install.cmd again.")
    print("\nDone. Double-click start.cmd to use Caramel.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop("Stopped. Run install.cmd again to carry on.")
