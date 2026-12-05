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

The pink areas show the regions the cleaner can modify. The Lotus presets correct the transparency of the empty English chat box, and the collapsed preset also corrects the replay prompt. This keeps lines and texture visible through the original panels. Use `--plain-mask` when the controls have a different style or the chat box contains messages. Check the selection around weapon and ability icons before rendering. Each mask applies to the full clip. Trim sections into separate clips when the controls open, close or move. Presets scale to the video. With calibrated English controls, Replay Clean checks several frames for consistent glyph edges and corrects small position offsets when the match is clear. The mask editor is useful when a different language, HUD scale or game layout moves the controls.

## Fitting a recording

Start with the default layout. Replay Clean accounts for display rotation and non-square pixels, and checks for centered black bars when the mask and capture have different shapes. If the bars give no answer, the calibrated Lotus presets can use matching controls to distinguish a stretched, fitted or center-cropped layout. An ambiguous match calls for one of the explicit options below. The preview shows where the mask lands on the actual video. To specify the framing yourself, use the same option for both `preview` and `clean`.

| Recording | Option |
| --- | --- |
| Entire game centered, with bars above/below or on either side | `--layout fit` |
| Game stretched to fill the video | `--layout stretch` |
| Game enlarged to fill the video and cropped around its center | `--layout cover` |
| Game inside a stream layout or cropped off-center | `--viewport X,Y,W,H` |

A viewport describes the **full game picture** in decoded pixels. For example, `--viewport=160,90,1280,720` places a 1280 × 720 game window at (160, 90). Negative origins describe cropping. If the game itself rearranged its HUD for ultrawide, draw boxes on that capture.

## Choose a repair method

**Single recording.** The default mode tracks scenery around each opaque region and looks both before and after the current frame for an unobstructed view. It adjusts frame spacing to the capture rate, checks alignment at the edge of each hole, and follows nearby scene lines when motion reveals too little. This works best on small prompts. A large open toolbar over a moving weapon can leave a visible smear.

**AI inpainting.** For an existing recording with a larger overlay, try LaMa. This mode uses a local neural network to synthesize missing texture. It runs on the CPU and can flicker when it makes different guesses on consecutive frames. Try it on a short trim first. Nearby controls share a local crop. Long bars use overlapping tiles so the weapon and floor retain more detail. Motion alignment stabilizes predictions where neighboring frames agree. Held frames reuse the same repair when their surrounding picture is identical. The download command fetches a pinned 208 MB ONNX model and verifies its SHA-256. [Model card and license](https://huggingface.co/Carve/LaMa-ONNX)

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

The exporter accepts FFmpeg-readable SDR recordings, including 10-bit inputs. Tagged PQ and HLG captures are tone-mapped to BT.709 SDR for preview, cleanup and export. HDR input needs an FFmpeg build with the CPU `zscale` and `tonemap` filters. It uses source timestamps for variable-rate recordings, including dropped-frame gaps and long final holds. Integer and fractional constant frame rates are supported. A clean plate needs matching displayed frame times as well as dimensions.

Output keeps the source frame dimensions. Even-sized clips use H.264 4:2:0. Odd-sized clips use H.264 4:4:4, which can require a software player. AAC and ALAC audio are copied. Other audio is encoded as AAC. The browser editor depends on the codecs available in your browser. Use a new output filename for each export.

Short end-to-end checks include 320 × 180 at 12 fps, heavily compressed 854 × 480 at 24000/1001 fps, a variable-rate 853 × 481 recording, vertical and ultrawide canvases, and 3840 × 2160 at 120 fps. These are tested examples. The cleaner runs on CPU.

## Development

```sh
python -m pip install -e .
python -m unittest discover -v
```

The tests generate their own moving scenes and audio. To include the optional inference test, set `REPLAY_CLEAN_LAMA_MODEL` to the downloaded weights and install the AI extra. No game installation is required.
