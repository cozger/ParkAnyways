"""MOG2-based motion detection with morphological post-processing.

Detects frames where something new entered the scene (e.g., a car driving
through a parking lot). Static/parked objects are absorbed into the background.

Used by both preprocess.py (batch extraction) and detect.py (live detection).
"""

import cv2
import numpy as np


class MotionDetector:
    """Wraps OpenCV MOG2 background subtraction with configurable post-processing."""

    def __init__(
        self,
        history: int = 120,
        var_threshold: float = 40.0,
        detect_shadows: bool = True,
        min_contour_area: int = 5000,
        close_kernel_size: int = 7,
        open_kernel_size: int = 5,
        shadow_threshold: int = 200,
    ):
        self.min_contour_area = min_contour_area
        self.shadow_threshold = shadow_threshold

        self._subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history,
            varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (close_kernel_size, close_kernel_size)
        )
        self._open_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (open_kernel_size, open_kernel_size)
        )

    def detect(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        """Run motion detection on a frame.

        Returns a list of bounding boxes (x, y, w, h) for motion regions
        that exceed the minimum contour area.
        """
        # Apply background subtraction
        fg_mask = self._subtractor.apply(frame)

        # Remove shadows (MOG2 marks them as gray ~127, foreground as white 255)
        _, fg_mask = cv2.threshold(fg_mask, self.shadow_threshold, 255, cv2.THRESH_BINARY)

        # Morphological operations to clean up
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._close_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._open_kernel)

        # Find contours and filter by area
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bboxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= self.min_contour_area:
                bboxes.append(cv2.boundingRect(contour))

        return bboxes

    def has_motion(self, frame: np.ndarray) -> bool:
        """Quick check: does this frame have any significant motion?"""
        return len(self.detect(frame)) > 0

    def get_mask(self, frame: np.ndarray) -> np.ndarray:
        """Get the processed foreground mask (for debugging/visualization)."""
        fg_mask = self._subtractor.apply(frame)
        _, fg_mask = cv2.threshold(fg_mask, self.shadow_threshold, 255, cv2.THRESH_BINARY)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._close_kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._open_kernel)
        return fg_mask
