"""Dry-run: capture a short segment via the production recorder code path.

Uses the same Config defaults and same FrameSource/FfmpegSegmentWriter the live
service uses, but bypasses the operating-hours sleep so we can verify resolution
and fps right now.

Run while the parking-recorder service is stopped (it owns /dev/video1).
"""

import sys
import time
from datetime import datetime
from pathlib import Path

from parking.camera import FrameSource
from parking.config import Config
from parking.recorder import FfmpegSegmentWriter

DURATION_SEC = 20  # capture ~20 s -> 100 frames at 5 fps


def main() -> int:
    cfg = Config()
    out_dir = Path("/mnt/ssd2/parking/recordings")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / ("dryrun_" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + ".mp4")

    print(f"data_dir              = {cfg.data_dir}")
    print(f"recordings_dir        = {cfg.recordings_dir}")
    print(f"requested resolution  = {cfg.camera_width}x{cfg.camera_height}")
    print(f"requested fps         = {cfg.fps}")
    print(f"output                = {out_path}")
    print()

    src = FrameSource(
        source=cfg.camera_index,
        fps=cfg.fps,
        width=cfg.camera_width,
        height=cfg.camera_height,
        brightness=-20,
        gain=20,
        backlight_compensation=1,
    )
    if not src.open():
        print("ERROR: could not open camera", file=sys.stderr)
        return 1
    actual = src.get_resolution()
    print(f"actual resolution     = {actual[0]}x{actual[1]}")
    if (actual[0], actual[1]) != (cfg.camera_width, cfg.camera_height):
        print("WARN: camera did not honour 4K request; continuing with whatever it gave us")

    # Grab one frame so we know the shape ffmpeg should expect.
    frame = src.read()
    if frame is None:
        print("ERROR: first frame read failed", file=sys.stderr)
        return 1
    h, w = frame.shape[:2]
    writer = FfmpegSegmentWriter(
        path=out_path,
        width=w,
        height=h,
        fps=cfg.fps,
        preset=cfg.encoder_preset,
        crf=cfg.encoder_crf,
    )
    writer.write(frame)

    start = time.monotonic()
    frames = 1
    while time.monotonic() - start < DURATION_SEC:
        f = src.read_throttled()
        if f is None:
            print("WARN: frame read returned None")
            continue
        writer.write(f)
        frames += 1
    elapsed = time.monotonic() - start
    writer.close()
    src.close()

    print()
    print(f"captured {frames} frames in {elapsed:.2f}s -> measured fps = {frames/elapsed:.2f}")
    print(f"file: {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
