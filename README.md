# Replay Clean

Remove the replay controls from a VALORANT screen recording while keeping the crosshair, abilities, ammo and game audio. Replay Clean runs locally on your CPU and exports an H.264 MP4 at the original frame dimensions and timing.

## Before and after

**Collapsed replay prompt · motion repair.** Watch the wall and weapon behind the “Show Replay UI” hint as the camera moves. Both views show the same frames at game speed. [Original Lotus footage by BGodXodus](https://www.youtube.com/watch?v=FSsNfJIkNPw&t=65s)

![Synchronized close-ups of Lotus gameplay before and after removing the replay prompt](docs/media/lotus-prompt.gif)

**Expanded toolbar · local AI repair.** This half-speed loop shows the timeline covering part of the gun and kill medal. LaMa fills that strip using the surrounding picture. Look at the medal for an example of the detail it has to estimate. [Original replay preview by Riot Games](https://cmsassets.rgpub.io/sanity/files/dsfx7636/news_live/0e78f21ca2958bdad056c2cb6b8e65b5c77e4527.webm)

![The same firefight with the replay timeline visible above and the AI-repaired view below](docs/media/riot-toolbar.gif)

## Clean your first clip

Install **Python 3.10+** and **FFmpeg 5.1+**. Both `ffmpeg` and `ffprobe` must be on your PATH, and FFmpeg needs the `libx264` encoder.

```sh
git clone https://github.com/clock/replay-clean.git
cd replay-clean
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Install the cleaner in that environment.

```sh
python -m pip install .
```

Place a screen recording named `replay.mp4` in the project folder. These commands target the collapsed English replay UI.

```sh
replay-clean preview replay.mp4 selection.png --mask presets/lotus-prompt.json
replay-clean clean replay.mp4 cleaned.mp4 --mask presets/lotus-prompt.json
```

Open **selection.png** to see the repair areas in pink. If they line up with the controls, the second command writes **cleaned.mp4**. Use a fresh output filename for each run.

- **Timeline open?** Use `presets/lotus-toolbar.json` in both commands. For a large toolbar, try the AI option below.
- **Different HUD or language?** Run `replay-clean editor`, open your clip, draw around the controls, and save the mask. Pass the saved JSON file to `--mask`.
- **Controls change mid-clip?** Split where the timeline opens or closes and use the matching mask for each section.

## Repair options

The default repair uses visible scenery from nearby frames and follows edges across small gaps. On calibrated prompts it also reverses the translucent panel shading, preserving texture that was visible through the UI.

<details>
<summary><strong>Use local AI for a larger overlay</strong></summary>

Install the AI extra and download the model once. The download is about 208 MB and the cleaner verifies its checksum. Start with a short clip to judge texture and flicker. [LaMa model card](https://huggingface.co/Carve/LaMa-ONNX)

```sh
python -m pip install ".[ai]"
replay-clean fetch-model lama_fp32.onnx
replay-clean clean replay.mp4 cleaned-ai.mp4 --mask presets/lotus-toolbar.json --model lama_fp32.onnx
```

</details>

<details>
<summary><strong>Use a second capture for an exact source of replacement pixels</strong></summary>

Record the same replay twice from the same POV at 1×. Keep the HUD you want in the first recording and hide the UI in the second. Trim them to matching first and last frames, dimensions, and frame timing. Only the selected areas take pixels from the second capture.

```sh
replay-clean clean replay.mp4 cleaned-plate.mp4 --mask presets/lotus-toolbar.json --plate hud-hidden.mp4
```

</details>

<details>
<summary><strong>Fit a cropped, stretched, or letterboxed recording</strong></summary>

Start with automatic placement. If the preview lands in the wrong place, pass the same option to both `preview` and `clean`.

| Your recording | Option |
| --- | --- |
| Centered game picture with black bars | `--layout fit` |
| Game stretched to fill the video | `--layout stretch` |
| Game enlarged and center-cropped | `--layout cover` |
| Offset game window inside a stream layout | `--viewport=160,90,1280,720` |

The viewport example places a 1280 × 720 game window at pixel (160, 90). Negative origins describe off-center crops. Use `--plain-mask` to treat each box as an ordinary opaque region when the panel style differs from the preset.

</details>

## Recording support

- **Timing and size.** Supports fractional and variable FPS, dropped-frame gaps, portrait and ultrawide canvases, display rotation, and non-square pixels. Odd-sized exports use H.264 4:4:4 and may need a software player.
- **Color and audio.** Accepts FFmpeg-readable SDR footage, including 10-bit input. Tagged PQ and HLG recordings are tone-mapped to BT.709 SDR with FFmpeg’s `zscale` and `tonemap` filters. AAC and ALAC audio are copied. Other audio is encoded to AAC.
- **Quality.** Compression and fully opaque controls limit how much detail a single recording can recover. The footage notes include source timestamps, preset measurements, and a comparison against known pixels at 360p, 720p and 1080p. [Footage and accuracy checks](docs/footage.md)

## Development

```sh
python -m pip install -e .
python -m unittest discover -v
```

The tests generate their own footage. To run the optional AI inference tests, install the AI extra and set `REPLAY_CLEAN_LAMA_MODEL` to the downloaded model path.

Replay Clean is an independent fan project. The MIT license covers the project code. The gameplay excerpts and model weights retain their respective rights and licenses. [MIT license](LICENSE)
