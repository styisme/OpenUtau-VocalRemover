Vocal Remover for OpenUtau
==========================

This package removes the accompaniment so audio to notes only transcribes the voice.

One-time setup: install the Python dependencies, because the separator is a Python
script. From this folder:

    python3 -m pip install -r requirements.txt      (Linux / macOS)
    python -m  pip install -r requirements.txt      (Windows)

ffmpeg must be on PATH for anything other than WAV input. Run

    python3 scripts/separate.py --check

to see whether everything the separator needs is present.

The models in models/ are bundled, so no download happens at runtime.
