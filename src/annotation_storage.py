"""Persistent storage for focus-quality annotation labels and cropped panels."""

from __future__ import annotations

import hashlib
import sqlite3
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from decision import LABELS

ROI_DATABASE_FILENAME = "annotations.sqlite3"


def _create_annotation_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS image_annotations (
            image_path TEXT PRIMARY KEY,
            label TEXT NOT NULL CHECK (label IN ('sharp', 'borderline', 'defocused')),
            source_path TEXT NOT NULL DEFAULT '',
            annotated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def save_image_annotation(
    database_path: str | Path, annotation: dict[str, str], *, allow_legacy: bool = False
) -> None:
    """Persist one label and its source/crop paths in the workspace database."""
    image_path = annotation.get("image_path", "")
    label = annotation.get("label", "")
    source_path = annotation.get("source_path", "")
    relative_path = Path(image_path)
    if not image_path or relative_path.is_absolute() or ".." in relative_path.parts:
        raise ValueError("annotation image_path must stay inside the output directory")
    if label not in LABELS and not (allow_legacy and label == "borderline"):
        raise ValueError(f"unsupported focus-quality label: {label}")
    if not source_path:
        raise ValueError("annotation source_path cannot be empty")

    target = Path(database_path)
    try:
        with closing(sqlite3.connect(target)) as connection, connection:
            _create_annotation_table(connection)
            if not allow_legacy:
                connection.execute(
                    "DELETE FROM image_annotations "
                    "WHERE source_path = ? AND label = 'borderline' AND image_path != ?",
                    (str(Path(source_path).resolve()), relative_path.as_posix()),
                )
            connection.execute(
                """
                INSERT INTO image_annotations (image_path, label, source_path)
                VALUES (?, ?, ?)
                ON CONFLICT(image_path) DO UPDATE SET
                    label = excluded.label,
                    source_path = excluded.source_path,
                    annotated_at = CURRENT_TIMESTAMP
                """,
                (relative_path.as_posix(), label, str(Path(source_path).resolve())),
            )
    except sqlite3.Error as exc:
        raise OSError(f"could not write annotation database {target}: {exc}") from exc


def load_image_annotations(database_path: str | Path) -> list[dict[str, str]]:
    """Load label records from a workspace database."""
    target = Path(database_path)
    try:
        with closing(sqlite3.connect(target)) as connection, connection:
            _create_annotation_table(connection)
            rows = connection.execute(
                "SELECT image_path, label, source_path FROM image_annotations"
            ).fetchall()
    except sqlite3.Error as exc:
        raise OSError(f"could not read annotation database {target}: {exc}") from exc
    return [
        {"image_path": str(image_path), "label": str(label), "source_path": str(source_path)}
        for image_path, label, source_path in rows
    ]


def load_image_annotations_for_sources(
    database_path: str | Path, source_paths: list[str]
) -> list[dict[str, str]]:
    """Load records matching the supplied source paths, ignoring Unicode case."""
    def compare(left: str, right: str) -> int:
        left, right = left.casefold(), right.casefold()
        return (left > right) - (left < right)

    target = Path(database_path)
    try:
        with closing(sqlite3.connect(target)) as connection, connection:
            connection.create_collation("source_casefold", compare)
            _create_annotation_table(connection)
            connection.execute(
                "CREATE TEMP TABLE requested_sources "
                "(path TEXT COLLATE source_casefold PRIMARY KEY)"
            )
            connection.executemany(
                "INSERT OR IGNORE INTO requested_sources (path) VALUES (?)",
                ((path,) for path in source_paths),
            )
            rows = connection.execute(
                "SELECT image_path, label, source_path FROM image_annotations "
                "WHERE EXISTS (SELECT 1 FROM requested_sources "
                "WHERE requested_sources.path = image_annotations.source_path)"
            ).fetchall()
    except sqlite3.Error as exc:
        raise OSError(f"could not read annotation database {target}: {exc}") from exc
    return [
        {"image_path": str(image_path), "label": str(label), "source_path": str(source_path)}
        for image_path, label, source_path in rows
    ]


def write_png(path: str | Path, image: np.ndarray) -> None:
    """Write a PNG image, including on Windows paths containing non-ASCII characters."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"could not encode thermal panel: {target}")
    encoded.tofile(target)


def save_panel_label(
    output_dir: str | Path,
    database_path: str | Path,
    source_path: str | Path,
    label: str,
    panel: np.ndarray,
) -> dict[str, str]:
    """Save a cropped panel and persist its annotation in the workspace database."""
    if label not in LABELS:
        raise ValueError(f"unsupported focus-quality label: {label}")
    source = str(Path(source_path).resolve())
    target_dir = Path(output_dir).resolve()
    token = hashlib.sha1(source.encode("utf-8")).hexdigest()[:12]
    relative_path = Path("images") / f"{Path(source).stem}_{token}.png"
    row = {
        "image_path": relative_path.as_posix(),
        "label": label,
        "source_path": source,
    }
    write_png(target_dir / relative_path, panel)
    save_image_annotation(database_path, row)
    return row.copy()
