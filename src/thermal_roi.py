"""Automatic thermal-panel cropping and preview utilities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeAlias

import cv2
import numpy as np
from numpy.typing import NDArray

ThermalBox: TypeAlias = tuple[int, int, int, int]
ROI_ALGORITHM_VERSION = "automatic-border-scale-v1"


def _validate_image(image: NDArray[np.generic]) -> None:
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("image is empty or is not a NumPy array")
    if image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ValueError("image must be gray, BGR, or BGRA")
    if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
        raise ValueError("image must contain finite numeric pixels")


def detect_thermal_roi(
    image: NDArray[np.generic], *, black_threshold: int = 16
) -> ThermalBox | None:
    """Detect a thermal panel inside a dark frame or beside a vertical color scale."""
    _validate_image(image)
    if (
        isinstance(black_threshold, bool)
        or not isinstance(black_threshold, (int, np.integer))
        or not 0 <= black_threshold <= 255
    ):
        raise ValueError("black_threshold must be an integer between 0 and 255")

    intensity = image if image.ndim == 2 else np.max(image, axis=2)
    non_black = (intensity > black_threshold).astype(np.uint8)
    image_height, image_width = non_black.shape
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(
        non_black, connectivity=8
    )
    if component_count <= 1:
        return None

    largest_component = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, roi_width, roi_height, component_area = (
        int(value) for value in stats[largest_component]
    )
    if (
        roi_width < max(2, int(np.ceil(image_width * 0.2)))
        or roi_height < max(2, int(np.ceil(image_height * 0.2)))
        or component_area < image_width * image_height * 0.1
    ):
        return None
    if x != 0 or y != 0 or roi_width != image_width or roi_height != image_height:
        return (x, y, roi_width, roi_height)

    if image.ndim == 3 and image.shape[2] >= 3:
        luminance = (
            image[:, :, 0].astype(np.float64) * 0.114
            + image[:, :, 1].astype(np.float64) * 0.587
            + image[:, :, 2].astype(np.float64) * 0.299
        )
    else:
        luminance = intensity
    minimum = float(np.min(luminance))
    maximum = float(np.max(luminance))
    if maximum <= minimum:
        return None
    normalized = np.round(
        (luminance - minimum) * (255.0 / (maximum - minimum))
    ).astype(np.uint8)
    _, bright = cv2.threshold(
        normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    kernel = np.ones(
        (
            max(3, int(np.ceil(image_height / 60))),
            max(3, int(np.ceil(image_width / 150))),
        ),
        dtype=np.uint8,
    )
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, kernel)
    _, _, bright_stats, _ = cv2.connectedComponentsWithStats(bright, connectivity=8)
    if len(bright_stats) <= 1:
        return None

    minimum_panel_width = max(2, int(np.ceil(image_width * 0.5)))
    minimum_panel_height = max(2, int(np.ceil(image_height * 0.4)))
    minimum_panel_area = image_width * image_height * 0.15
    panel_candidates = [
        tuple(int(value) for value in stat)
        for stat in bright_stats[1:]
        if stat[cv2.CC_STAT_WIDTH] >= minimum_panel_width
        and stat[cv2.CC_STAT_HEIGHT] >= minimum_panel_height
        and stat[cv2.CC_STAT_AREA] >= minimum_panel_area
    ]
    if not panel_candidates:
        return None
    panel = max(panel_candidates, key=lambda stat: stat[4])
    panel_x, _, panel_width, _, _ = panel
    panel_right = panel_x + panel_width

    minimum_scale_height = max(2, int(np.ceil(image_height * 0.25)))
    maximum_scale_width = max(2, int(np.ceil(image_width * 0.12)))
    scale_candidates = [
        tuple(int(value) for value in stat)
        for stat in bright_stats[1:]
        if stat[cv2.CC_STAT_WIDTH] <= maximum_scale_width
        and stat[cv2.CC_STAT_HEIGHT] >= minimum_scale_height
        and (
            stat[cv2.CC_STAT_LEFT] >= int(image_width * 0.7)
            or stat[cv2.CC_STAT_LEFT] + stat[cv2.CC_STAT_WIDTH]
            <= int(image_width * 0.3)
        )
    ]

    for scale_x, _, scale_width, _, _ in sorted(
        scale_candidates, key=lambda stat: stat[0]
    ):
        if scale_x >= int(image_width * 0.7) and panel_right <= scale_x:
            panel_edge = (panel_right + scale_x) // 2
            if panel_edge >= minimum_panel_width:
                return (0, 0, panel_edge, image_height)
        scale_right = scale_x + scale_width
        if scale_right <= int(image_width * 0.3) and panel_x >= scale_right:
            panel_edge = (scale_right + panel_x) // 2
            if image_width - panel_edge >= minimum_panel_width:
                return (panel_edge, 0, image_width - panel_edge, image_height)
    return None


def extract_thermal_roi(
    image: NDArray[np.generic],
) -> tuple[NDArray[np.generic], ThermalBox]:
    """Automatically crop a detected panel, using the full image as final fallback."""
    _validate_image(image)
    roi = detect_thermal_roi(image)
    if roi is None:
        roi = (0, 0, int(image.shape[1]), int(image.shape[0]))
    x, y, width, height = roi
    return image[y : y + height, x : x + width].copy(), roi


def draw_thermal_roi(
    image: NDArray[np.uint8], roi: Sequence[int], *, color: tuple[int, int, int] = (0, 255, 0), thickness: int = 2
) -> NDArray[np.uint8]:
    """Draw the validated half-open thermal box on a copy of the original image."""
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("image must be a non-empty gray, BGR, or BGRA array")
    if len(roi) != 4:
        raise ValueError("roi must be (x, y, width, height)")
    x, y, width, height = roi
    if any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in roi):
        raise ValueError("ROI coordinates and dimensions must be integers")
    if x < 0 or y < 0 or width <= 0 or height <= 0 or x + width > image.shape[1] or y + height > image.shape[0]:
        raise ValueError("thermal ROI is outside the image or has zero area")
    if thickness <= 0:
        raise ValueError("thickness must be positive")
    output = image.copy()
    cv2.rectangle(output, (int(x), int(y)), (int(x + width - 1), int(y + height - 1)), color, thickness)
    return output
