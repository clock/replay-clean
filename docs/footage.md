# Replay footage and mask calibration

## PC launch layout

At 1:04 in BGodXodus's PC launch-day recording, Gekko walks across Lotus in first person. A diamond around the **T** key and the words **Show Replay UI** appear on the right, above the ammo counter. At the same height on the left, the replay identifies the observed player with an agent portrait and a short player name. An empty chat input remains visible along the bottom left. The crosshair, minimap, kill feed, health, abilities and ammo are useful parts of the POV. [Watch the reference at 1:04](https://www.youtube.com/watch?v=FSsNfJIkNPw&t=64s).

The five seconds from 1:04 through 1:09 are the calibration footage for `lotus-prompt.json`. The 1920 × 1080, 60 fps sample contains 300 frames. The preset models the opacity of the prompt and empty chat panel, and uses smaller repair masks for the opaque details. On footage with the same layout, this preserves scene lines through the translucent controls. Highly compressed edges can retain a faint halo. A longer name, a translated prompt or a second “Show Cursor” hint needs adjusted regions. The mouse pointer itself can move independently.

At 3:30 in the same recording, the expanded UI replaces the hint with a wide, dark playback bar above the abilities and ammo row. It includes transport controls, time, round navigation and a speed selector. `lotus-toolbar.json` covers this view. An open speed menu, a tooltip, or the combat report extends beyond these bounds. The interval from 3:29 to 3:31 includes a jump between viewpoints. [Watch the expanded UI](https://www.youtube.com/watch?v=FSsNfJIkNPw&t=210s).

Use a fixed-layout preset on a shot with that layout. Trim at a change from expanded controls to a collapsed prompt. Check all four edges in a preview when your capture has black bars, an ultrawide canvas, a different HUD scale or a different patch. Remove the chat-input region when you want to preserve its contents.

## Reproducible developer preview

Riot's May 2025 developer update includes a pre-release first-person shot at 17.2 seconds in the short WebM preview. It shows a lower-center timeline and player card against a moving wall and weapon. `riot-dev-toolbar.json` was measured on the 1280 × 720 preview. The README shows cropped before-and-after excerpts from this shot and the Lotus recording above. The full recordings are available from their original sources. [Riot's source video](https://cmsassets.rgpub.io/sanity/files/dsfx7636/news_live/0e78f21ca2958bdad056c2cb6b8e65b5c77e4527.webm) · [Developer update](https://www.youtube.com/watch?v=_oYnSaw9A-c).

To reproduce the 48-frame input in a local media directory with curl and FFmpeg, run

```sh
curl -fL -o riot.webm https://cmsassets.rgpub.io/sanity/files/dsfx7636/news_live/0e78f21ca2958bdad056c2cb6b8e65b5c77e4527.webm
ffmpeg -ss 17.2 -i riot.webm -t 0.8 -an -c:v libx264 -crf 16 -pix_fmt yuv420p riot-dev-pov.mp4
```

The WebM inspected here has SHA-256 `fbbc39cfba17abc5869a70f1509c992bfc007d2c10e9dc4e5660ea9a7562a0c2`. The source has no audio.

## Capturing a new POV

Choose a first-person player, set playback to 1×, turn off replay outlines, collapse the timeline and record the screen. Keeping the ordinary HUD gives clips their player-POV look. For a clean second pass of the same shot, the PC setting to hide the in-game interface also hides the “Show Replay UI” and “Show Cursor” hints as of patch 11.07. The replay is reconstructed from the server's view, so a screen recording of the original match can differ in timing, map information and effects. [Riot's replay guide](https://playvalorant.com/en-us/news/dev/replays-everything-you-need-to-know/) · [Patch 11.07](https://playvalorant.com/en-us/news/game-updates/valorant-patch-notes-11-07/).

## Accuracy check on degraded recordings

For a known-answer test, we hid a visible patch next to the original player card in the five-second Lotus clip and compared the repair with the original decoded pixels. The test uses the rectangle `[205, 755, 70, 70]` at 1920 × 1080 and scales it with the clip. Each row compares the same decoded frames before and after the update. Errors are mean absolute differences per color channel on the 0–255 scale. The real UI has no clean reference.

| H.264 input | Previous repair (8422239) | Updated repair |
| --- | ---: | ---: |
| 360p, 15 fps, CRF 36 | 5.30 | 3.41 |
| 720p, 30 fps, CRF 30 | 3.39 | 3.20 |
| 1080p, 60 fps, CRF 16 | 4.55 | 3.97 |
