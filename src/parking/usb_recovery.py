"""USB recovery cascade for the HDMI capture dongle.

The dongle's UVC streaming interface periodically wedges (kernel logs
'Failed to set UVC probe control : -110' / ETIMEDOUT on interface :1.1).
Once wedged, ``cv2.VideoCapture`` blocks ~2 minutes per attempt and ultimately
fails. Only physical replug guarantees recovery, because that power-cycles
the dongle's internal SoC.

This module is the in-process self-healing layer:

* :func:`probe_device` runs a fast non-blocking health check so we don't
  hand a wedged device to cv2 and lose two minutes per retry.
* :func:`attempt_recovery` runs an escalating cascade of software-level
  USB recovery operations through a privileged helper script invoked via
  ``sudo -n``. The cascade ends with ``USBDEVFS_RESET`` (closest software
  analog to a physical replug short of cutting VBUS).
* Callers should treat a ``None`` return from :func:`attempt_recovery`
  as "physical intervention required" and notify the operator rather than
  spin forever.
"""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path

logger = logging.getLogger(__name__)

RECOVER_SCRIPT = "/usr/local/bin/parking-usb-recover"

# How long the v4l2-ctl probe is allowed before we declare the device wedged.
# A healthy dongle answers in <100ms; a wedged one's streaming interface
# (where probe-control timeouts happen) won't answer at all.
PROBE_TIMEOUT_SEC = 3.0

# How long to wait after a recovery attempt for the kernel to re-enumerate
# and udev to recreate /dev/v4l/by-id/ symlinks.
SETTLE_AFTER_RECOVERY_SEC = 3.0

# Cascade order is least-invasive → most-invasive. We stop at the first
# method that restores the device. uvc-rebind and usb-rebind don't reset
# the dongle's USB session, so they only help with kernel-side state.
# authorized-cycle is logical; bus-reset (USBDEVFS_RESET) is the only one
# that sends a USB-wire reset, which is the closest software equivalent
# to a physical replug.
CASCADE_METHODS: tuple[str, ...] = (
    "uvc-rebind",
    "usb-rebind",
    "authorized-cycle",
    "bus-reset",
)


def probe_device(by_id_path: Path | str, timeout: float = PROBE_TIMEOUT_SEC) -> bool:
    """Return True iff the device responds to UVC streaming-format queries.

    Uses ``v4l2-ctl --list-formats-ext`` because it exercises the streaming
    interface (where wedges manifest); ``--info`` would falsely pass since
    it only touches the control interface, which stays responsive during
    a wedge.

    A wedge appears as either a subprocess timeout (the kernel's UVC probe
    request hangs waiting for the dongle) or a non-zero return code with
    no recognized format in stdout.
    """
    path = Path(by_id_path)
    if not path.exists():
        logger.debug("probe: %s does not exist", path)
        return False
    try:
        result = subprocess.run(
            ["v4l2-ctl", "--device", str(path), "--list-formats-ext"],
            timeout=timeout,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        logger.warning("probe timed out after %.1fs (device likely wedged)", timeout)
        return False
    except FileNotFoundError:
        logger.error("v4l2-ctl not installed - install v4l-utils")
        return False
    if result.returncode != 0:
        logger.warning(
            "probe rc=%d: %s",
            result.returncode,
            (result.stderr or result.stdout).strip()[:200],
        )
        return False
    if "MJPG" not in result.stdout and "YUYV" not in result.stdout:
        logger.warning("probe returned no recognized pixel format")
        return False
    return True


def _run_recovery_method(method: str) -> bool:
    """Invoke the privileged helper for a single recovery method.

    Returns True iff the helper exited 0. Does NOT verify the device
    recovered — the caller probes for that separately.
    """
    try:
        result = subprocess.run(
            ["sudo", "-n", RECOVER_SCRIPT, method],
            timeout=15,
            capture_output=True,
            text=True,
        )
    except subprocess.TimeoutExpired:
        logger.error("recovery method %s timed out", method)
        return False
    except FileNotFoundError:
        logger.error("sudo not found in PATH")
        return False
    if result.returncode != 0:
        logger.warning(
            "recovery method %s failed rc=%d: %s",
            method,
            result.returncode,
            (result.stderr or result.stdout).strip()[:300],
        )
        return False
    logger.info("recovery method %s: %s", method, result.stdout.strip())
    return True


def attempt_recovery(by_id_path: Path | str) -> str | None:
    """Run the recovery cascade until the device responds to probe.

    Returns the name of the first method that restored the device, or
    None if all methods were exhausted (physical replug required).

    The cascade is idempotent and safe to re-invoke periodically while
    waiting for the operator to replug.
    """
    path = Path(by_id_path)
    # If a previous cascade was SIGKILL'd between authorized-cycle's
    # echo 0 and echo 1, the device is stranded at authorized=0 — a poison
    # state where uvc-rebind/usb-rebind get ENODEV instantly and only the
    # repoisoning authorized-cycle runs at all. Always issue an idempotent
    # async reauthorize first and let the kernel re-enumerate before the
    # cascade proper touches anything.
    _run_recovery_method("reauthorize")
    time.sleep(SETTLE_AFTER_RECOVERY_SEC)
    for method in CASCADE_METHODS:
        logger.info("USB recovery: trying %s ...", method)
        if not _run_recovery_method(method):
            continue
        time.sleep(SETTLE_AFTER_RECOVERY_SEC)
        if probe_device(path):
            logger.info("USB recovery: %s restored the device", method)
            return method
        logger.warning("USB recovery: %s did not restore device, escalating", method)
    logger.error(
        "USB recovery: all %d methods exhausted; physical replug required",
        len(CASCADE_METHODS),
    )
    return None


def recovery_helper_available() -> bool:
    """Cheap check that the privileged helper is installed and sudo-callable."""
    try:
        result = subprocess.run(
            ["sudo", "-n", RECOVER_SCRIPT, "info"],
            timeout=5,
            capture_output=True,
            text=True,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    return result.returncode == 0
