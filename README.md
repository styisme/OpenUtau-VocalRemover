# Vocal Remover for OpenUtau

Removes the accompaniment from a song so **audio to notes** only has to deal with the
singing voice. Accompaniment is what makes the recognizer split long chords and drag
RMVPE onto the instruments; with the vocals isolated, a mixed song transcribes much
closer to what you would get from a dry take.

The separator is [UVR](https://github.com/Anjok07/ultimatevocalremovergui) MDX-Net
(`Kim_Vocal_2`) running through
[audio-separator](https://github.com/nomadkaraoke/python-audio-separator), offline on CPU.

## Install

1. Download `vocal-remover-1.0.0.oudep` from
   [Releases](https://github.com/styisme/OpenUtau-VocalRemover/releases) and use
   *Install From File* in OpenUtau's Package Manager. Once the package is listed in
   [svs-index](https://github.com/openutau/svs-index) it will show up in the package
   list directly, with no download step.
2. Install its Python dependencies once, from the installed package folder:

   ```bash
   # Linux / macOS
   python3 -m pip install -r requirements.txt
   ```

   ```powershell
   # Windows
   python -m pip install -r requirements.txt
   ```

   The package folder is `Dependencies/vocal-remover` inside OpenUtau's data
   directory (*Open* → *Open Data Folder*). `ffmpeg` must also be on `PATH` for
   non-WAV input; `pip install requirements.txt` covers the rest.
3. Open an audio file, press **Convert audio to notes** (or right-click a wave part),
   and tick **Remove accompaniment before detection**. Tick **Extract pitch using
   RMVPE** as well to get the pitch curve from the vocals too.

The option is greyed out, with a hint, while the package is not installed.

## What it costs

Separation runs on CPU and takes roughly 0.3–1× the length of the song: a 3-minute
song is a few minutes, once, before the notes appear. Larger `--segment-size` is
faster but uses about 3.4 GB of RAM; the script picks 128 or 256 automatically from
free memory.

## Notes

- The two ONNX models (121 MB together) are bundled, so the first run needs no
  download. They are the community UVR MDX-Net weights, redistributed unchanged; the
  script also understands `--install-deps`, `--check` and `--json` if you want to run
  it by hand.
- Only the vocals track is kept: `--stems vocals`. Nothing is written next to your
  project, the result goes to a temporary folder that OpenUtau deletes after the
  notes are in.
- Models are 44.1 kHz / 16-bit, as UVR produces them.

## Building the package

```bash
./build.sh          # zips vocal-remover/ into dist/vocal-remover.oudep and prints its sha256
```

`index.json` is the registry entry for this package, in the shape `svs-index` uses:
submitting it there is what makes the plugin discoverable from inside OpenUtau. Its
`url` and `hash` must be updated when a new release is published.

The plugin needs an OpenUtau build that knows the `StemSeparator` package entry point
([openutau/OpenUtau#2671](https://github.com/openutau/OpenUtau/pull/2671)).

## Licence

The packaging, manifests and build script are MIT. `scripts/separate.py` is from the
same author's tooling; the models come from the UVR project and are redistributed
under its terms.
