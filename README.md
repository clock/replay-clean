# Replay Clean

Remove the replay controls from a recorded VALORANT POV while keeping the crosshair, ammo, health and other HUD elements you want. Replay Clean works on a local screen recording and exports an H.264 MP4 with the source audio. You choose which parts of the picture to repair.

## Quick start

Install Python 3.10 or newer and put FFmpeg 5.1+ and ffprobe on your PATH. The FFmpeg build needs the libx264 encoder. From an activated Python environment, run the following commands.

```sh
git clone https://github.com/clock/replay-clean.git
cd replay-clean
python -m pip install .
replay-clean editor
```

In the browser, open your video and scrub to a representative frame. Drag tight rectangles around the replay prompts, or use **Load mask** to start from one of the JSON files in `presets/`. Save the mask beside your clip. The editor is a standalone local page and also opens directly from `replay_clean/editor.html`.

```sh
replay-clean preview replay.mp4 selection.png --mask replay-mask.json --at 2
replay-clean clean replay.mp4 cleaned.mp4 --mask replay-mask.json
```

For the common collapsed English PC layout, try `--mask presets/lotus-prompt.json`. For the open playback bar, try `--mask presets/lotus-toolbar.json`.

The pink areas show the regions the cleaner can modify. The Lotus presets correct the transparency of the empty English chat box, and the collapsed preset also corrects the replay prompt. This keeps lines and texture visible through the original panels. Use `--plain-mask` when the controls have a different style or the chat box contains messages. Check the selection around weapon and ability icons before rendering. Each mask applies to the full clip. Trim sections into separate clips when the controls open, close or move. Presets scale to the same aspect ratio. Cropping, letterboxing, language and HUD scaling can change the positions.

## Choose a repair method

**Single recording.** The default mode tracks scenery around each opaque region and looks both before and after the current frame for an unobstructed view. Where motion reveals too little, it uses edge direction and spatial inpainting. This works best on small prompts. A large open toolbar over a moving weapon can leave a visible smear.

**AI inpainting.** For an existing recording with a larger overlay, try LaMa. This mode uses a local neural network to synthesize missing texture. It runs on the CPU and can flicker when it makes different guesses on consecutive frames. Try it on a short trim first. Nearby controls share a local crop. Long bars use overlapping tiles so the weapon and floor retain more detail. Motion alignment stabilizes predictions where neighboring frames agree. The download command fetches a pinned 208 MB ONNX model and verifies its SHA-256. [Model card and license](https://huggingface.co/Carve/LaMa-ONNX)

```sh
python -m pip install ".[ai]"
replay-clean fetch-model lama_fp32.onnx
replay-clean clean replay.mp4 cleaned-ai.mp4 --mask replay-mask.json --model lama_fp32.onnx
```

**Two recordings of the same replay.** For the cleanest result over a large panel, capture the same POV twice at 1× with matching camera, resolution and recording frame rate. Keep the gameplay HUD in the first recording. Hide the UI in the second. Match the first frame against a distinctive event, such as a muzzle flash, and trim both takes to the same frame count. Check the last frames for drift. Replay Clean copies only the masked pixels from the second recording. Alignment is manual.

```sh
replay-clean clean hud-on.mp4 cleaned.mp4 --mask replay-mask.json --plate hud-hidden.mp4
```

**Capture settings.** Close the expanded timeline and disable spectator outlines when recording a fresh take. The viewer has separate HUD and minimap controls. On PC, hiding the game UI also hides the “Show Replay UI” and “Show Cursor” hints as of patch 11.07. The tool processes the picture supplied by the replay. Observer map knowledge, server-side movement, and missing original voice chat still affect how closely the result resembles live play. [Riot replay guide](https://playvalorant.com/en-us/news/dev/replays-everything-you-need-to-know/) · [Patch 11.07](https://playvalorant.com/en-gb/news/game-updates/valorant-patch-notes-11-07/)

## Footage and formats

See the [reference footage and measured layouts](docs/footage.md) for clip timestamps, sources and preset details. The code is distributed under the [MIT license](LICENSE). Game footage and model weights are separate works.

Use constant-frame-rate SDR footage with even dimensions and an output filename that is free. The exporter preserves fractional frame rates, encodes audio to AAC and checks timing before rendering. It supports screen recordings readable by FFmpeg. The mask editor uses your browser’s video codecs, so H.264 MP4 is the easiest input for both.

## Development

```sh
python -m pip install -e .
python -m unittest discover -v
```

The tests generate their own moving scenes and audio. To include the optional inference test, set `REPLAY_CLEAN_LAMA_MODEL` to the downloaded weights and install the AI extra. No game installation is required.
