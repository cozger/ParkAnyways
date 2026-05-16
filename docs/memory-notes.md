# Recorder Memory Profile

Assessed 2026-04-16. Process running ~12 hours, RSS stable at ~1 GB.

## Breakdown (approximate)

| Component | Estimated RAM | Notes |
|-----------|--------------|-------|
| PyTorch + YOLOv8s model | 400-500 MB | Loaded once, fixed |
| OpenCV MOG2 background model | ~280 MB | Per-pixel Gaussian mixtures for 1920x1080 |
| Python runtime + libraries | ~100 MB | OpenCV, numpy, etc. |
| Working buffers (frame, crops) | ~50-100 MB | One frame at a time, GC'd each loop |

**VmPeak: 6.8 GB** (virtual, mostly PyTorch allocator reservations — not real usage)
**VmRSS: 1 GB** (actual physical memory)

## No unbounded growth found

- Frames are processed one at a time and go out of scope each loop iteration.
- `CropDeduplicator._recent` prunes to a 30-second window — bounded.
- `VehicleTracker._tracks` retires after `max_missed` frames — bounded.
- YOLO results objects are not retained after `detect_all` returns.
- `VideoWriter` is released on segment rotation.

## Future optimization: sleep-mode teardown

During off-hours (9 PM - 6 AM), the process holds ~1 GB doing nothing but `sleep(30)`.
Could save ~700 MB by unloading YOLO model and resetting MOG2 on sleep entry:

```python
# In _record_loop, when entering sleep:
if self._detect:
    self._detector._model = None      # unload YOLO (~400 MB)
    self._motion.reset()               # reset MOG2 (~280 MB)
    self._dedup.reset()                # clear hash window
    import gc; gc.collect()
    import torch; torch.cuda.empty_cache()  # if GPU
```

Model reloads lazily on first detection call (~2-3 seconds). MOG2 warmup takes
~120 frames (~2 min at 1 FPS) which is acceptable since enforcement rarely
starts at exactly 6:00 AM.

**Not urgent** — 1 GB on a 16 GB machine at 6.4% is fine. Worth doing if other
services start competing for RAM.

## Disk cleanup (not yet implemented)

DEPLOY.md suggests a cron job for AVI retention. Not yet added:

```
0 3 * * * find /home/can/parking/data/recordings -name "*.avi" -mtime +14 -delete
```

At ~14 GB/day of recordings, this becomes necessary within ~10 days.
