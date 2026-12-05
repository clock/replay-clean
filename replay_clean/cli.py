import argparse
import json
import math
import sys
import webbrowser
from pathlib import Path

import cv2
import numpy as np

from . import engine
from .weights import download_model


def region_mask(path, size):
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON mask object.")
    reference = data.get("reference_size")
    if not isinstance(reference, list) or len(reference) != 2 or not all(
        type(n) is int and n > 0 for n in reference
    ):
        raise ValueError("reference_size must contain two positive integers.")
    width, height = size
    rw, rh = reference
    if rw * height != rh * width:
        raise ValueError("Mask aspect ratio differs from this video. Draw a mask in the editor.")
    regions = data.get("regions")
    if not isinstance(regions, list) or not regions:
        raise ValueError("Add at least one region to the mask.")
    mask = np.zeros((height, width), np.uint8)
    for index, region in enumerate(regions, 1):
        rect = region.get("rect") if isinstance(region, dict) else None
        if not isinstance(rect, list) or len(rect) != 4 or not all(type(n) is int for n in rect):
            raise ValueError(f"Region {index} needs four integer coordinates.")
        x, y, w, h = rect
        if min(x, y) < 0 or min(w, h) < 1 or x + w > rw or y + h > rh:
            raise ValueError(f"Region {index} is empty or outside the reference frame.")
        mask[y * height // rh : math.ceil((y + h) * height / rh),
             x * width // rw : math.ceil((x + w) * width / rw)] = 255
    return mask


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
        if name == "preview":
            sub.add_argument("--at", type=float, default=0, metavar="SECONDS")
        else:
            sub.add_argument("--plain-mask", action="store_true",
                             help="Treat all regions as opaque when the overlay style differs from the preset")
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
        size = engine.probe_size(args.source)
        mask = region_mask(args.mask, size)
        if args.command == "clean":
            matte = None
            if args.plate is None and not args.plain_mask:
                from .matte import OverlayMatte
                matte = OverlayMatte.from_preset(args.mask, size, mask)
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
