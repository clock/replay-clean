import argparse
from functools import lru_cache
import math
import sys
import webbrowser
from pathlib import Path

import cv2
import numpy as np

from . import engine
from .layout import AmbiguousLayout, NoVisibleRegions, load_regions, rasterize
from .weights import download_model


def region_mask(path, size, layout="auto", viewport=None):
    return rasterize(load_regions(path, size, layout, viewport), size)


def _viewport_arg(value):
    try:
        rect = tuple(map(int, value.split(",")))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use integer X,Y,W,H, for example 100,60,1280,720.") from exc
    if len(rect) != 4 or min(rect[2:]) <= 0:
        raise argparse.ArgumentTypeError("Viewport needs X,Y,W,H with positive width and height.")
    return rect


def _video_regions(args, size, pixel_aspect):
    # Decode only when auto-detecting bars or locating calibrated controls.
    @lru_cache(maxsize=3)
    def sample(seconds):
        return engine.frame_at(args.source, seconds)

    def frames():
        for pos in (0, .75, 2):
            try:
                frame = sample(pos)
            except ValueError:
                if not pos:
                    raise
                break  # Short recording
            yield frame

    try:
        regions = load_regions(args.mask, size, args.layout, args.viewport, frames(), pixel_aspect)
    except AmbiguousLayout:
        if args.plain_mask:
            raise
        from .alignment import select_layout
        candidates = []
        for layout in ("fit", "stretch", "cover"):
            try:
                candidates.append(load_regions(args.mask, size, layout, pixel_aspect=pixel_aspect))
            except NoVisibleRegions:
                continue
        regions = select_layout(candidates, size, frames())
        if regions is None:
            raise
    if not args.plain_mask and any(r.matte for r in regions):
        from .alignment import refine_regions
        regions = refine_regions(regions, size, frames())
    return regions


def main(argv=None):
    parser = argparse.ArgumentParser(description="Clean replay overlays from a screen recording.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("editor", help="Open the offline mask editor in your browser")
    fetch = commands.add_parser("fetch-model", help="Download and verify the optional LaMa ONNX weights")
    fetch.add_argument("output", type=Path)
    for name, help_text in [("preview", "Write a PNG showing the selected regions"),
                            ("clean", "Render a cleaned video")]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("source", type=Path)
        sub.add_argument("output", type=Path)
        sub.add_argument("--mask", type=Path, required=True)
        mapping = sub.add_mutually_exclusive_group()
        mapping.add_argument("--layout", choices=("auto", "fit", "stretch", "cover"), default="auto",
                             help="How the mask reference frame fits the video (default: auto)")
        mapping.add_argument("--viewport", type=_viewport_arg, metavar="X,Y,W,H",
                             help="Uncropped game rectangle in output pixels, e.g. --viewport=-120,0,1920,1080")
        sub.add_argument("--plain-mask", action="store_true",
                         help="Use geometric rectangles when the overlay style differs from the preset")
        if name == "preview":
            sub.add_argument("--at", type=float, default=0, metavar="SECONDS")
        else:
            repair = sub.add_mutually_exclusive_group()
            repair.add_argument("--model", type=Path, help="Local LaMa ONNX weights for neural inpainting")
            repair.add_argument("--plate", type=Path, help="Frame-aligned capture with viewer UI hidden")
    args = parser.parse_args(argv)
    try:
        if args.command == "fetch-model":
            download_model(args.output)
            print(args.output)
            return 0
        if args.command == "editor":
            page = Path(__file__).with_name("editor.html").resolve()
            print(page.as_uri())
            webbrowser.open(page.as_uri())
            return 0
        size, pixel_aspect = engine.probe_geometry(args.source)
        regions = _video_regions(args, size, pixel_aspect)
        mask = rasterize(regions, size)
        if args.command == "clean":
            matte = None
            if args.plate is None and not args.plain_mask:
                from .matte import OverlayMatte
                matte = OverlayMatte.from_regions(regions, size, mask)
            engine.clean(args.source, args.output, mask, plate=args.plate, model=args.model, matte=matte)
        else:
            if args.output.suffix.lower() != ".png":
                raise ValueError("Preview output must end in .png")
            if not math.isfinite(args.at) or args.at < 0:
                raise ValueError("--at must be a nonnegative number of seconds")
            frame = engine.frame_at(args.source, args.at)
            selected = mask > 0
            frame[selected] = frame[selected] * 0.5 + np.array([72, 50, 255]) * 0.5
            ok, encoded = cv2.imencode(".png", frame)
            if not ok:
                raise ValueError("Could not encode the preview.")
            with args.output.open("xb") as output:
                output.write(encoded)
        print(args.output)
        return 0
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"replay-clean: {error}", file=sys.stderr)
        return 1
