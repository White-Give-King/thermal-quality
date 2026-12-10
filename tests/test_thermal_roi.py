from pathlib import Path

import cv2
import numpy as np
import pytest

from image_io import load_image
from thermal_roi import (
    detect_thermal_roi,
    draw_thermal_roi,
    extract_thermal_roi,
)


def test_extract_thermal_roi_uses_full_image_when_no_region_is_detected() -> None:
    image = np.arange(30 * 40 * 3, dtype=np.uint8).reshape(30, 40, 3)
    original = image.copy()
    crop, box = extract_thermal_roi(image)

    assert box == (0, 0, 40, 30)
    assert np.array_equal(crop, image)
    crop[0, 0] = 0
    assert np.array_equal(image, original)


def test_detect_black_border_roi_returns_non_black_content_bounds() -> None:
    image = np.zeros((40, 60, 3), dtype=np.uint8)
    image[5:35, 8:52] = (20, 50, 80)

    assert detect_thermal_roi(image) == (8, 5, 44, 30)


def test_detect_black_border_roi_ignores_disconnected_content_in_landscape_image() -> None:
    image = np.zeros((240, 640, 3), dtype=np.uint8)
    image[10:230, 110:410] = (20, 80, 150)
    image[15:25, 480:620] = 255

    assert detect_thermal_roi(image) == (110, 10, 300, 220)


def test_detect_black_border_roi_ignores_small_bright_marks() -> None:
    image = np.zeros((100, 160, 3), dtype=np.uint8)
    image[2:5, 2:6] = 255

    assert detect_thermal_roi(image) is None


@pytest.mark.parametrize("size", [30, 40])
def test_detect_black_border_roi_rejects_small_isolated_region(size: int) -> None:
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[20 : 20 + size, 25 : 25 + size] = 255

    assert detect_thermal_roi(image) is None


@pytest.mark.parametrize(
    "image",
    [
        np.full((40, 60, 3), 80, dtype=np.uint8),
        np.zeros((40, 60, 3), dtype=np.uint8),
    ],
)
def test_detect_black_border_roi_returns_none_without_clear_frame(
    image: np.ndarray,
) -> None:
    assert detect_thermal_roi(image) is None


def test_detect_black_border_roi_uses_vertical_scale_as_crop_boundary() -> None:
    image = np.full((200, 320, 3), (30, 10, 20), dtype=np.uint8)
    image[0:200, 0:220] = (20, 20, 40)
    image[35:165, 10:210] = (20, 180, 220)
    image[25:190, 280:296] = 240

    roi = detect_thermal_roi(image)

    assert roi == (0, 0, 268, 200)
    crop, detected_box = extract_thermal_roi(image)
    assert detected_box == roi
    assert np.array_equal(crop, image[:, :268])


def test_detect_black_border_roi_trims_bottom_left_corner_text() -> None:
    image = np.full((200, 320, 3), (30, 10, 20), dtype=np.uint8)
    image[:, :220] = (20, 20, 40)
    image[25:175, 10:210] = (20, 180, 220)
    image[25:190, 280:296] = 240
    cv2.putText(
        image,
        "CAMERA",
        (5, 196),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    roi = detect_thermal_roi(image)

    assert roi is not None
    assert roi[2] == 268
    assert roi[3] < 190
    crop, detected_box = extract_thermal_roi(image)
    assert detected_box == roi
    assert not np.any(np.all(crop[-16:, :100] > 220, axis=2))


def test_extract_thermal_roi_trims_corner_text_without_detected_panel() -> None:
    image = np.full((200, 320, 3), 80, dtype=np.uint8)
    cv2.putText(
        image,
        "CAMERA",
        (5, 196),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    assert detect_thermal_roi(image) is None
    crop, box = extract_thermal_roi(image)

    assert box[:3] == (0, 0, 320)
    assert 170 < box[3] < 190
    assert crop.shape == (box[3], 320, 3)


def test_empty_and_invalid_images_are_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        extract_thermal_roi(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError, match="finite"):
        extract_thermal_roi(np.full((30, 40, 3), np.nan))


def test_thermal_border_visualization() -> None:
    image = np.zeros((30, 40, 3), dtype=np.uint8)
    original = image.copy()
    drawn = draw_thermal_roi(image, (10, 5, 20, 12), thickness=1)
    assert not np.array_equal(drawn, image)
    assert np.array_equal(image, original)
    assert np.array_equal(drawn[5, 10], (0, 255, 0))
    assert np.array_equal(drawn[4, 10], (0, 0, 0))

def test_bundled_real_sample_crop_excludes_frame_scale_and_timestamp(tmp_path: Path) -> None:
    sample_dir = Path(__file__).parents[1] / "数据集" / "A7-10-19"
    sample_path = next(sample_dir.glob("*.jpg"), None)
    if sample_path is None:
        pytest.skip("bundled real-image examples are not available")

    image = load_image(sample_path).image
    thermal, box = extract_thermal_roi(image)

    assert box == (592, 0, 809, 1080)
    assert thermal.shape == (1080, 809, 3)
    assert np.array_equal(thermal, image[:, 592:1401])
    assert np.array_equal(thermal[540, 0], image[540, 592])
    assert np.array_equal(thermal[540, -1], image[540, 1400])
    assert np.all(image[540, 0:580] < 20)
    assert np.all(image[540, 1410:1900] < 20)

    crop_path = tmp_path / "real_thermal_panel.png"
    overlay_path = tmp_path / "real_thermal_panel_overlay.jpg"
    success, encoded = cv2.imencode(".png", thermal)
    assert success
    encoded.tofile(crop_path)
    overlay = draw_thermal_roi(image, box)
    success, encoded = cv2.imencode(".jpg", overlay)
    assert success
    encoded.tofile(overlay_path)
    assert crop_path.is_file() and overlay_path.is_file()
