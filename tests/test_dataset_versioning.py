from __future__ import annotations

import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest

from annotation_storage import save_image_annotation, save_panel_label
from dataset import load_annotations
from dataset_versioning import DatasetVersionStore
from webui_service import WebUIService, _validate_training_options


def _write_image(path: Path, value: int = 100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((16, 16, 3), value, dtype=np.uint8))


def _config() -> dict[str, object]:
    return {"image": {"max_dimension": 12000, "float_range": None}}


def _store(tmp_path: Path) -> tuple[DatasetVersionStore, Path]:
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True)
    return DatasetVersionStore(data_root, data_root), data_root


def _seed_baseline(data_root: Path) -> None:
    crop = data_root / "images" / "baseline.png"
    _write_image(crop, 5)
    save_image_annotation(
        data_root / "annotations.sqlite3",
        {"image_path": "images/baseline.png", "label": "sharp", "source_path": str(crop)},
    )
    DatasetVersionStore(data_root, data_root).ensure_initialized()


def test_legacy_borderline_relabel_preserves_snapshot_and_enables_new_version(
    tmp_path: Path, monkeypatch
) -> None:
    import webui_service

    data_root = tmp_path / "data"
    source = data_root / "images_source" / "frame.png"
    _write_image(source)
    save_panel_label(
        data_root, data_root / "annotations.sqlite3", source, "sharp",
        np.full((16, 16, 3), 100, dtype=np.uint8),
    )
    with sqlite3.connect(data_root / "annotations.sqlite3") as connection:
        connection.execute("UPDATE image_annotations SET label = 'borderline'")
    DatasetVersionStore(data_root, data_root).ensure_initialized()
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    monkeypatch.setattr(
        service.jobs, "start",
        lambda options, **kwargs: {
            "job_id": "test", "status": "queued", "output": options["output"],
        },
    )

    session = service.start_annotation(data_root)
    assert service.annotation_status(session["session_id"])["label"] is None
    with pytest.raises(ValueError, match="旧的临界标注"):
        service.create_annotation_version(data_root)
    assert service.save_label(session["session_id"], "defocused")["saved"]["label"] == "defocused"
    status = service.create_annotation_version(data_root)
    assert status["active_version"] == 1
    old_db = data_root / "dataset_versions" / "versions" / "v0000" / "annotations.sqlite3"
    new_db = data_root / "dataset_versions" / "versions" / "v0001" / "annotations.sqlite3"
    with sqlite3.connect(old_db) as connection:
        assert connection.execute("SELECT label FROM image_annotations").fetchone()[0] == "borderline"
    assert load_annotations(new_db, image_root=data_root / "dataset_versions" / "assets")["label"].tolist() == ["defocused"]


def test_snapshot_with_unresolved_legacy_labels_cannot_be_published(
    tmp_path: Path, monkeypatch
) -> None:
    import webui_service

    data_root = tmp_path / "data"
    database = data_root / "annotations.sqlite3"
    for index in range(2):
        source = data_root / "images_source" / f"frame-{index}.png"
        _write_image(source, 50 + index)
        save_panel_label(data_root, database, source, "sharp", np.full((16, 16, 3), 50 + index, dtype=np.uint8))
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE image_annotations SET label = 'borderline'")
    store = DatasetVersionStore(data_root, data_root)
    store.ensure_initialized()
    with sqlite3.connect(database) as connection:
        connection.execute("DELETE FROM image_annotations")

    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    monkeypatch.setattr(
        service.jobs, "start",
        lambda options, **kwargs: {
            "job_id": "test", "status": "queued", "output": options["output"],
        },
    )
    session = service.start_annotation(data_root)["session_id"]
    service.save_label(session, "sharp")
    with pytest.raises(ValueError, match="1 条旧临界标注"):
        service.create_annotation_version(data_root)
    assert store.status()["active_version"] == 0
    service.save_label(session, "defocused")
    assert service.create_annotation_version(data_root)["active_version"] == 1


def test_empty_dataset_requires_annotation_version_before_management_and_prediction(
    tmp_path: Path, monkeypatch
) -> None:
    import webui_service

    project = tmp_path / "project"
    data_root = project / "data"
    data_root.mkdir(parents=True)
    monkeypatch.setattr(webui_service, "ROOT", project)
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    assert service.dataset_version_status(data_root) == {
        "active_version": None, "latest_version": None, "versions": [],
    }
    assert not (data_root / "dataset_versions").exists()

    for operation in (
        lambda: service.import_labeled_dataset(data_root, {}),
        lambda: service.activate_dataset_version(data_root, 1),
        lambda: service.delete_dataset_version(data_root, 1),
        lambda: service.predict([tmp_path / "image.png"], str(tmp_path / "model.pt")),
    ):
        with pytest.raises(ValueError, match="请先准备包含已标注数据的基础版本"):
            operation()
    with pytest.raises(ValueError, match="尚无标注"):
        service.create_annotation_version(data_root)


def test_viewing_annotations_does_not_create_first_version(tmp_path: Path, monkeypatch) -> None:
    import webui_service

    data_root = tmp_path / "data"
    source = data_root / "images_source" / "frame.png"
    _write_image(source)
    save_panel_label(
        data_root, data_root / "annotations.sqlite3", source, "sharp",
        np.full((16, 16, 3), 100, dtype=np.uint8),
    )
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()

    session = service.start_annotation(data_root)

    assert service.annotation_status(session["session_id"])["label"] == "sharp"
    assert service.dataset_version_status(data_root)["versions"] == []
    assert not (data_root / "dataset_versions").exists()
    with pytest.raises(ValueError, match="must be positive"):
        service.start_training({"dataset_root": str(data_root), "epochs": 0})
    assert not (data_root / "dataset_versions").exists()


def test_annotation_version_queues_training_and_unlocks_management(
    tmp_path: Path, monkeypatch
) -> None:
    import webui_service

    project = tmp_path / "project"
    data_root = project / "data"
    data_root.mkdir(parents=True)
    monkeypatch.setattr(webui_service, "ROOT", project)
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    DatasetVersionStore(data_root, data_root).ensure_initialized()
    crop = data_root / "images" / "crop.png"
    _write_image(crop)
    save_image_annotation(
        data_root / "annotations.sqlite3",
        {"image_path": "images/crop.png", "label": "sharp", "source_path": str(crop)},
    )
    queued = []
    monkeypatch.setattr(
        service.jobs, "start",
        lambda options, **kwargs: queued.append((options, kwargs))
        or {"job_id": "test", "status": "queued", "output": options["output"]},
    )

    result = service.create_annotation_version(data_root)
    assert result["active_version"] == 1
    assert result["versions"][1]["sample_count"] == 1
    assert queued[0][1] == {"enqueue": True}
    service.require_dataset_version(data_root, active=True)

    service.activate_dataset_version(data_root, 0)
    with pytest.raises(ValueError, match="请切换到包含标注的版本"):
        service.require_dataset_version(data_root, active=True)
    service.activate_dataset_version(data_root, 1)


def test_training_creates_first_usable_version_with_requested_parameters(
    tmp_path: Path, monkeypatch
) -> None:
    import webui_service

    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    DatasetVersionStore(data_root, data_root).ensure_initialized()
    crop = data_root / "images" / "crop.png"
    _write_image(crop)
    save_image_annotation(
        data_root / "annotations.sqlite3",
        {"image_path": "images/crop.png", "label": "sharp", "source_path": str(crop)},
    )
    queued = []
    monkeypatch.setattr(
        service.jobs, "start",
        lambda options, **kwargs: queued.append((options, kwargs))
        or {"job_id": "test", "status": "queued", "output": options["output"]},
    )

    with pytest.raises(ValueError, match="请先准备包含已标注数据的基础版本"):
        service.import_labeled_dataset(data_root, {})
    with pytest.raises(ValueError, match="must be positive"):
        service.start_training({"dataset_root": str(data_root), "epochs": 0})
    assert service.dataset_version_status(data_root)["latest_version"] == 0

    result = service.start_training({
        "dataset_root": str(data_root), "epochs": 7, "batch_size": 4,
        "learning_rate": 0.0003, "device": "cpu", "pretrained": False,
    })

    status = service.dataset_version_status(data_root)
    assert result["job_id"] == "test"
    assert status["active_version"] == 1
    assert status["versions"][1]["sample_count"] == 1
    options, kwargs = queued[0]
    assert kwargs == {}
    assert Path(options["database"]).parent.name == "v0001"
    assert Path(options["output"]).name == "dataset-v0001"
    assert (options["epochs"], options["batch_size"], options["learning_rate"]) == (7, 4, 0.0003)
    assert options["device"] == "cpu" and options["pretrained"] is False
    service.activate_dataset_version(data_root, 0)
    with pytest.raises(ValueError, match="请切换到包含标注的版本"):
        service.start_training({"dataset_root": str(data_root)})
    assert service.dataset_version_status(data_root)["latest_version"] == 1


def test_first_training_with_no_annotations_or_busy_queue_does_not_create_version(
    tmp_path: Path, monkeypatch
) -> None:
    import webui_service

    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    DatasetVersionStore(data_root, data_root).ensure_initialized()
    with pytest.raises(ValueError, match="尚无标注"):
        service.start_training({"dataset_root": str(data_root)})
    crop = data_root / "images" / "crop.png"
    _write_image(crop)
    save_image_annotation(
        data_root / "annotations.sqlite3",
        {"image_path": "images/crop.png", "label": "sharp", "source_path": str(crop)},
    )
    service.jobs._job = {"job_id": "busy"}
    with pytest.raises(RuntimeError, match="already running"):
        service.start_training({"dataset_root": str(data_root)})
    assert service.dataset_version_status(data_root)["latest_version"] == 0


def test_import_creates_immutable_incrementing_versions_and_rolls_back(tmp_path: Path) -> None:
    store, output = _store(tmp_path)
    original = tmp_path / "sharp.png"
    _write_image(original, 10)

    first = store.import_labeled_images(
        {"sharp": [original]}, config=_config(), max_upload_bytes=1024 * 1024
    )
    assert first["active_version"] == 1
    assert first["latest_version"] == 1
    database_v1 = store._version_dir(store.versions_dir, 0) / "annotations.sqlite3"
    database_v2 = store._version_dir(store.versions_dir, 1) / "annotations.sqlite3"
    assert sqlite3.connect(database_v1).execute(
        "SELECT COUNT(*) FROM image_annotations"
    ).fetchone()[0] == 0
    assert len(load_annotations(database_v2, image_root=store.assets_dir)) == 1

    store.activate(0)
    assert store.active_paths()[2] == 0
    next_image = tmp_path / "borderline.png"
    _write_image(next_image, 20)
    third = store.import_labeled_images(
        {"defocused": [next_image]}, config=_config(), max_upload_bytes=1024 * 1024
    )
    assert third["active_version"] == 2
    assert third["latest_version"] == 2
    assert [record["version"] for record in third["versions"]] == [0, 1, 2]
    assert len(load_annotations(store.active_paths()[0], image_root=store.assets_dir)) == 1
    assert (output / "dataset_versions" / "versions" / "v0001" / "annotations.sqlite3").is_file()


def test_delete_removes_non_active_snapshot_without_reusing_version_numbers(
    tmp_path: Path,
) -> None:
    store, _ = _store(tmp_path)
    first_image = tmp_path / "first.png"
    second_image = tmp_path / "second.png"
    third_image = tmp_path / "third.png"
    for image, value in zip(
        (first_image, second_image, third_image), (10, 20, 30)
    ):
        _write_image(image, value)

    store.import_labeled_images(
        {"sharp": [first_image]}, config=_config(), max_upload_bytes=1024 * 1024
    )
    store.import_labeled_images(
        {"defocused": [second_image]}, config=_config(), max_upload_bytes=1024 * 1024
    )

    result = store.delete(1)

    assert result["active_version"] == 2
    assert result["latest_version"] == 2
    assert [record["version"] for record in result["versions"]] == [0, 2]
    assert not store._version_dir(store.versions_dir, 1).exists()
    assert any((store.assets_dir / "images").iterdir())

    next_status = store.import_labeled_images(
        {"defocused": [third_image]}, config=_config(), max_upload_bytes=1024 * 1024
    )
    assert next_status["active_version"] == 3


def test_delete_active_version_switches_to_latest_usable_version_atomically(
    tmp_path: Path, monkeypatch
) -> None:
    store, _ = _store(tmp_path)
    image = tmp_path / "image.png"
    _write_image(image)
    store.import_labeled_images(
        {"sharp": [image]}, config=_config(), max_upload_bytes=1024 * 1024
    )
    active_dir = store._version_dir(store.versions_dir, 1)

    with monkeypatch.context() as patch:
        def fail_write(_manifest):
            raise OSError("manifest write failed")

        patch.setattr(store, "_write_manifest", fail_write)
        with pytest.raises(OSError, match="manifest write failed"):
            store.delete(1)
    assert store.status()["active_version"] == 1
    assert active_dir.is_dir()

    result = store.delete(1)
    assert result["active_version"] == 0
    assert [record["version"] for record in result["versions"]] == [0]
    assert not active_dir.exists()
    with pytest.raises(ValueError):
        store.delete(0)


def test_delete_active_version_skips_unusable_newer_versions(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    images = [tmp_path / f"image-{index}.png" for index in range(2)]
    for index, image in enumerate(images):
        _write_image(image, 20 + index * 30)
        store.import_labeled_images(
            {"sharp": [image]}, config=_config(), max_upload_bytes=1024 * 1024
        )
    store._version_dir(store.versions_dir, 1).joinpath("annotations.sqlite3").unlink()

    status = store.delete(2)

    assert status["active_version"] == 0
    assert [record["version"] for record in status["versions"]] == [0, 1]


def test_first_import_preserves_existing_labeled_baseline(tmp_path: Path) -> None:
    store, output = _store(tmp_path)
    crop = output / "images" / "existing.png"
    _write_image(crop)
    database = store.source_workspace / "annotations.sqlite3"
    save_image_annotation(
        database,
        {
            "image_path": "images/existing.png",
            "label": "defocused",
            "source_path": str(crop),
        },
    )
    incoming = tmp_path / "incoming.png"
    _write_image(incoming, 200)

    status = store.import_labeled_images(
        {"sharp": [incoming]}, config=_config(), max_upload_bytes=1024 * 1024
    )

    assert status["active_version"] == 1
    database_v1 = store._version_dir(store.versions_dir, 0) / "annotations.sqlite3"
    database_v2 = store._version_dir(store.versions_dir, 1) / "annotations.sqlite3"
    assert len(load_annotations(database_v1, image_root=store.assets_dir)) == 1
    assert len(load_annotations(database_v2, image_root=store.assets_dir)) == 2


def test_import_rejects_duplicate_and_invalid_images_without_new_version(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    image = tmp_path / "image.png"
    _write_image(image)
    store.import_labeled_images(
        {"sharp": [image]}, config=_config(), max_upload_bytes=1024 * 1024
    )
    with pytest.raises(ValueError, match="duplicate image"):
        store.import_labeled_images(
            {"defocused": [image]}, config=_config(), max_upload_bytes=1024 * 1024
        )
    assert store.status()["latest_version"] == 1

    with pytest.raises(ValueError, match="unsupported focus-quality label"):
        store.import_labeled_images(
            {"invalid": [image]}, config=_config(), max_upload_bytes=1024 * 1024
        )
    assert store.status()["latest_version"] == 1


def test_status_initializes_the_data_directory_as_version_zero(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)

    status = store.status()
    assert status["active_version"] == 0
    assert status["latest_version"] == 0
    assert status["versions"][0]["sample_count"] == 0
    assert store.root.exists()


def test_initial_version_preserves_retained_assets_after_reset(tmp_path: Path) -> None:
    store, data_root = _store(tmp_path)
    crop = data_root / "images" / "crop.png"
    _write_image(crop, 100)
    save_image_annotation(
        data_root / "annotations.sqlite3",
        {"image_path": "images/crop.png", "label": "sharp", "source_path": str(crop)},
    )
    old_asset = store.assets_dir / "legacy" / "root" / "images" / "crop.png"
    _write_image(old_asset, 20)
    original_bytes = old_asset.read_bytes()
    store.versions_dir.mkdir(parents=True)

    assert WebUIService().dataset_version_status(data_root)["versions"] == []
    status = store.status()
    database, image_root, version = store.active_paths()
    frame = load_annotations(database, image_root=image_root)

    assert status["active_version"] == version == 0
    assert old_asset.read_bytes() == original_bytes
    assert Path(frame.iloc[0]["image_path"]).read_bytes() == crop.read_bytes()


def test_initial_version_rejects_untracked_version_files(tmp_path: Path) -> None:
    store, data_root = _store(tmp_path)
    leftover = store.versions_dir / "v0004" / "annotations.sqlite3"
    leftover.parent.mkdir(parents=True)
    leftover.write_bytes(b"existing")

    with pytest.raises(ValueError, match="without a manifest"):
        WebUIService().dataset_version_status(data_root)
    with pytest.raises(ValueError, match="without a manifest"):
        store.ensure_initialized()
    assert leftover.read_bytes() == b"existing"


def test_version_zero_collects_existing_data_subfolder_annotations(tmp_path: Path) -> None:
    store, data_root = _store(tmp_path)
    legacy = data_root / "older-dataset"
    crop = legacy / "images" / "known.png"
    _write_image(crop)
    save_image_annotation(
        legacy / "annotations.sqlite3",
        {
            "image_path": "images/known.png",
            "label": "sharp",
            "source_path": str(crop),
        },
    )

    status = store.status()
    database, image_root, version = store.active_paths()

    assert status["active_version"] == 0
    assert status["versions"][0]["sample_count"] == 1
    assert version == 0
    assert len(load_annotations(database, image_root=image_root)) == 1


def test_version_import_publishes_new_annotations_from_data_root(tmp_path: Path) -> None:
    store, data_root = _store(tmp_path)
    store.status()
    crop = data_root / "images" / "annotated.png"
    source = data_root / "images_source" / "annotated.png"
    _write_image(crop, 20)
    _write_image(source, 30)
    save_image_annotation(
        data_root / "annotations.sqlite3",
        {
            "image_path": "images/annotated.png",
            "label": "defocused",
            "source_path": str(source),
        },
    )
    incoming = tmp_path / "new.png"
    _write_image(incoming, 40)

    status = store.import_labeled_images(
        {"sharp": [incoming]}, config=_config(), max_upload_bytes=1024 * 1024
    )

    database, image_root, version = store.active_paths()
    frame = load_annotations(database, image_root=image_root)
    assert version == 1
    assert len(frame) == 2
    assert set(frame["label"]) == {"sharp", "defocused"}
    assert status["versions"][0]["sample_count"] == 0


def test_annotation_loads_data_root_sources_and_skips_generated_folders(
    tmp_path: Path,
) -> None:
    import webui_service

    data_root = tmp_path / "data"
    _write_image(data_root / "Camera" / "images_source" / "source.png")
    _write_image(data_root / "Camera" / "images" / "crop.png")
    _write_image(data_root / "group" / "task" / "direct.png")
    _write_image(data_root / "dataset_versions" / "assets" / "images" / "version.png")

    paths = webui_service._data_source_images(data_root)

    assert {path.name for path in paths} == {"source.png", "direct.png"}


def test_training_uses_the_active_dataset_snapshot(tmp_path: Path, monkeypatch) -> None:
    import webui_service

    project = tmp_path / "project"
    monkeypatch.setattr(webui_service, "ROOT", project)
    data_root = project / "data"
    data_root.mkdir(parents=True)
    _seed_baseline(data_root)
    incoming = tmp_path / "incoming.png"
    _write_image(incoming)
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    monkeypatch.setattr(service.jobs, "start", lambda options, **kwargs: {
        "job_id": "test", "status": "queued", "output": options["output"]
    })
    service.import_labeled_dataset(data_root, {"sharp": [incoming]})

    options = _validate_training_options(
        {
            "dataset_root": str(data_root),
            "epochs": 1,
        }
    )

    assert options["database"] == str(
        project
        / "data"
        / "dataset_versions"
        / "versions"
        / "v0001"
        / "annotations.sqlite3"
    )
    assert options["image_root"] == str(
        project / "data" / "dataset_versions" / "assets"
    )
    assert options["output"] == str(
        (project / "data" / "runs" / "dataset-v0001").resolve()
    )


def test_import_queues_each_created_version_even_after_rollback(tmp_path: Path, monkeypatch) -> None:
    import threading
    import time
    import webui_service

    data_root = tmp_path / "data"
    data_root.mkdir()
    _seed_baseline(data_root)
    incoming = tmp_path / "first.png"
    later = tmp_path / "second.png"
    _write_image(incoming, 40)
    _write_image(later, 80)
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    gate = threading.Event()
    commands = []

    class Process:
        def wait(self):
            gate.wait(timeout=10)
            return 0

    def popen(command, **kwargs):
        commands.append(command)
        return Process()

    monkeypatch.setattr(webui_service.subprocess, "Popen", popen)
    service = WebUIService()
    first = service.import_labeled_dataset(data_root, {"sharp": [incoming]})
    service.activate_dataset_version(data_root, 0)
    second = service.import_labeled_dataset(data_root, {"sharp": [later]})
    assert first["training_job"]["status"] == "running"
    assert second["training_job"]["status"] == "queued"
    assert len(commands) == 1
    versions = service.dataset_version_status(data_root)["versions"]
    assert versions[1]["training"]["status"] == "running"
    assert versions[2]["training"]["status"] == "queued"

    service.activate_dataset_version(data_root, 0)
    gate.set()
    deadline = time.monotonic() + 5
    while len(commands) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(commands) == 2
    database = commands[1][commands[1].index("--database") + 1]
    assert Path(database) == data_root / "dataset_versions" / "versions" / "v0002" / "annotations.sqlite3"
    assert Path(second["training_job"]["output"]) == data_root / "runs" / "dataset-v0002"


def test_import_reports_when_created_version_cannot_be_queued(tmp_path: Path, monkeypatch) -> None:
    import webui_service

    data_root = tmp_path / "data"
    data_root.mkdir()
    _seed_baseline(data_root)
    incoming = tmp_path / "first.png"
    _write_image(incoming)
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())

    def fail(_payload):
        raise ValueError("invalid options")

    monkeypatch.setattr(webui_service, "_validate_training_options", fail)
    service = WebUIService()
    with pytest.raises(RuntimeError, match="v0001 已创建.*invalid options"):
        service.import_labeled_dataset(data_root, {"sharp": [incoming]})
    assert service.dataset_version_status(data_root)["active_version"] == 1


def test_service_deletes_version_and_training_output_but_rejects_busy_version(
    tmp_path: Path, monkeypatch
) -> None:
    import webui_service

    data_root = tmp_path / "data"
    data_root.mkdir()
    _seed_baseline(data_root)
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    _write_image(first, 10)
    _write_image(second, 20)
    monkeypatch.setattr(webui_service, "load_config", lambda _: _config())
    service = WebUIService()
    monkeypatch.setattr(
        service.jobs,
        "start",
        lambda options, **kwargs: {
            "job_id": "test",
            "status": "completed",
            "output": options["output"],
        },
    )
    service.import_labeled_dataset(data_root, {"sharp": [first]})
    service.import_labeled_dataset(data_root, {"defocused": [second]})
    service.activate_dataset_version(data_root, 0)

    monkeypatch.setattr(
        service.jobs,
        "latest_for_output",
        lambda _: {"job_id": "queued", "status": "queued", "return_code": None},
    )
    with pytest.raises(RuntimeError, match="training job is queued"):
        service.delete_dataset_version(data_root, 2)
    assert not (data_root / "runs" / "dataset-v0002").exists()

    output = data_root / "runs" / "dataset-v0001"
    output.mkdir(parents=True)
    (output / "best.pt").write_bytes(b"weights")
    monkeypatch.setattr(
        service.jobs,
        "latest_for_output",
        lambda _: {"job_id": "test", "status": "running", "return_code": None},
    )
    with pytest.raises(RuntimeError, match="training job is running"):
        service.delete_dataset_version(data_root, 1)
    assert output.is_dir()

    monkeypatch.setattr(
        service.jobs,
        "latest_for_output",
        lambda _: {"job_id": "test", "status": "completed", "return_code": 0},
    )
    result = service.delete_dataset_version(data_root, 1)

    assert [record["version"] for record in result["versions"]] == [0, 2]
    assert not (data_root / "dataset_versions" / "versions" / "v0001").exists()
    assert not output.exists()


def test_service_deletes_active_version_only_after_its_training_finishes(
    tmp_path: Path, monkeypatch
) -> None:
    store, data_root = _store(tmp_path)
    image = tmp_path / "image.png"
    _write_image(image)
    store.import_labeled_images(
        {"sharp": [image]}, config=_config(), max_upload_bytes=1024 * 1024
    )
    output = data_root / "runs" / "dataset-v0001"
    output.mkdir(parents=True)
    (output / "best.pt").write_bytes(b"weights")
    service = WebUIService()
    monkeypatch.setattr(
        service.jobs, "latest_for_output",
        lambda _: {"job_id": "test", "status": "running", "return_code": None},
    )
    with pytest.raises(RuntimeError, match="training job is running"):
        service.delete_dataset_version(data_root, 1)
    assert store.status()["active_version"] == 1
    assert output.is_dir()

    monkeypatch.setattr(service.jobs, "latest_for_output", lambda _: None)
    result = service.delete_dataset_version(data_root, 1)
    assert result["active_version"] == 0
    assert not output.exists()
