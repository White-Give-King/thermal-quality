from __future__ import annotations

import gradio as gr
from fastapi.testclient import TestClient
from gradio.routes import App

import app as app_entrypoint
import webui_service
from webui.annotation_tab import _selected_gallery_index
from webui.app import APP_VERSION, create_demo, create_ui

demo = create_demo(enable_annotation=True, enable_training=True)


def test_main_exposes_launched_demo_for_gradio_hot_reload(monkeypatch) -> None:
    class FakeDemo:
        css = "test-css"
        head = "test-head"

        def launch(self, **kwargs) -> None:
            self.launch_kwargs = kwargs

    launched_demo = FakeDemo()
    create_demo_options = {}

    def fake_create_demo(*, enable_training=False, enable_annotation=False):
        create_demo_options["enable_training"] = enable_training
        create_demo_options["enable_annotation"] = enable_annotation
        return launched_demo

    monkeypatch.setattr(
        app_entrypoint,
        "create_demo",
        fake_create_demo,
    )

    app_entrypoint.main([])

    assert app_entrypoint.demo is launched_demo
    assert create_demo_options == {"enable_training": False, "enable_annotation": False}
    assert launched_demo.launch_kwargs == {
        "server_name": "0.0.0.0",
        "server_port": 7860,
        "show_error": True,
        "css": "test-css",
        "head": "test-head",
        "footer_links": ["api"],
    }


def test_main_accepts_custom_port(monkeypatch) -> None:
    class FakeDemo:
        css = "test-css"
        head = "test-head"

        def launch(self, **kwargs) -> None:
            self.launch_kwargs = kwargs

    launched_demo = FakeDemo()
    monkeypatch.setattr(app_entrypoint, "create_demo", lambda **_: launched_demo)

    app_entrypoint.main(["--port", "8080"])

    assert launched_demo.launch_kwargs["server_port"] == 8080


def test_annotation_page_and_apis_require_startup_flag() -> None:
    annotation_apis = {
        "/start_annotation", "/annotation_status", "/navigate_annotation",
        "/claim_next_unlabeled", "/save_annotation",
    }
    for enabled in (False, True):
        ui = create_ui(enable_annotation=enabled)
        tabs = {
            item["props"].get("label")
            for item in ui.config["components"] if item["type"] == "tabitem"
        }
        endpoints = set(ui.get_api_info()["named_endpoints"])
        assert ("图片标注" in tabs) is enabled
        assert (annotation_apis <= endpoints) is enabled
        if not enabled:
            assert not annotation_apis & endpoints
            assert not any(item.fn.__name__ == "begin_annotation" for item in ui.fns.values())
        assert {"/training_status", "/dataset_version_status", "/predict_images"} <= endpoints
        assert "/start_training" not in endpoints


def test_annotation_and_training_startup_options_can_be_combined(monkeypatch) -> None:
    import pytest

    calls = []

    class FakeDemo:
        css = head = ""

        def launch(self, **kwargs):
            pass

    monkeypatch.setattr(app_entrypoint, "create_demo", lambda **kwargs: calls.append(kwargs) or FakeDemo())
    app_entrypoint.main(["--enable-annotation", "--enable-training"])
    assert calls == [{"enable_training": True, "enable_annotation": True}]
    with pytest.raises(SystemExit):
        app_entrypoint.main(["--inference-only"])


def test_training_page_and_manual_api_require_startup_flag() -> None:
    for training in (False, True):
        for annotation in (False, True):
            ui = create_ui(enable_training=training, enable_annotation=annotation)
            tabs = {
                item["props"].get("label")
                for item in ui.config["components"] if item["type"] == "tabitem"
            }
            endpoints = set(ui.get_api_info()["named_endpoints"])
            assert ("模型训练" in tabs) is training
            assert ("/start_training" in endpoints) is training
            assert ("/start_annotation" in endpoints) is annotation
            assert {"数据集版本", "图片推理"} <= tabs
            assert {"/import_labeled_dataset", "/training_status"} <= endpoints


def test_gradio_page_is_served_and_callbacks_are_registered() -> None:
    client = TestClient(App.create_app(demo))

    page = client.get("/")
    assert page.status_code == 200
    assert "红外热图清晰度与对焦质量" in page.text
    assert f"v{APP_VERSION}" in page.text

    component_labels = {
        item["props"].get("label") for item in demo.config["components"]
    }
    assert "工作区子文件夹" not in component_labels
    assert "数据集目录（当前基础数据集）" not in component_labels
    assert {
        "/activate_dataset_version",
        "/annotation_status",
        "/claim_next_unlabeled",
        "/dataset_version_status",
        "/delete_dataset_version",
        "/import_labeled_dataset",
        "/list_models",
        "/navigate_annotation",
        "/predict_images",
        "/save_annotation",
        "/start_annotation",
        "/start_training",
        "/training_status",
        "/upload_images",
    } == set(demo.get_api_info()["named_endpoints"])


def test_inference_automatically_selects_model_and_device() -> None:
    components = {
        item["props"].get("label"): item["props"]
        for item in demo.config["components"]
    }

    assert "选择模型（runs 目录下已训练权重，可输入自定义路径）" not in components
    assert "设备" not in components

    inference_table = next(
        item["props"]
        for item in demo.config["components"]
        if str(item["props"].get("label", "")).startswith("分类结果表（")
    )
    assert inference_table["headers"] == [
        "文件名",
        "Prediction",
        "sharp",
        "defocused",
        "错误",
    ]


def test_model_information_refreshes_on_load_and_inference_tab_selection() -> None:
    for training in (False, True):
        ui = create_ui(enable_training=training)
        callbacks = [
            item for item in ui.fns.values()
            if getattr(item.fn, "__name__", "") == "refresh_model_info"
        ]
        assert {event for item in callbacks for _, event in item.targets} == {"load", "select"}


def test_dataset_versions_refresh_on_load_and_tab_selection() -> None:
    ui = create_ui()
    callbacks = [
        item for item in ui.fns.values()
        if getattr(item.fn, "__name__", "") == "refresh_versions"
    ]

    assert {"load", "select"} <= {
        event for item in callbacks for _, event in item.targets
    }


def test_annotation_page_does_not_create_versions_or_queue_training() -> None:
    ui = create_ui(enable_annotation=True)
    callbacks = {item.fn.__name__: item.fn for item in ui.fns.values()}
    buttons = {
        item["props"].get("value")
        for item in ui.config["components"]
        if item["type"] == "button"
    }

    assert "创建版本并排队训练" not in buttons
    assert "导入并创建新版本" in buttons
    assert "create_version" not in callbacks


def test_annotation_filename_and_progress_share_row_above_controls() -> None:
    components = demo.config["components"]
    label_id = next(
        item["id"] for item in components
        if item["type"] == "button" and item["props"].get("value") == "不清晰"
    )
    counter = next(
        item for item in components
        if item["props"].get("elem_id") == "annotation-counter"
    )
    filename = next(
        item for item in components
        if item["props"].get("elem_id") == "annotation-filename"
    )

    def find_layout(node, component_id):
        if node["id"] == component_id:
            return node
        return next(
            (result for child in node.get("children", [])
             if (result := find_layout(child, component_id)) is not None),
            None,
        )

    nav_row = next(
        item for item in components if "nav-row" in item["props"].get("elem_classes", [])
    )
    nav = find_layout(demo.config["layout"], nav_row["id"])
    status_row = next(
        item for item in components
        if "annotation-status-row" in item["props"].get("elem_classes", [])
    )
    status = find_layout(demo.config["layout"], status_row["id"])
    assert find_layout(status, filename["id"]) is not None
    assert find_layout(status, counter["id"]) is not None
    assert find_layout(nav, label_id) is not None
    assert find_layout(nav, counter["id"]) is None
    assert not any(
        item["type"] == "button"
        and item["props"].get("value") == "创建版本并排队训练"
        for item in components
    )
    assert components.index(filename) + 1 == components.index(counter)
    assert components.index(counter) < components.index(nav_row)


def test_annotation_controls_only_offer_binary_labels() -> None:
    buttons = {
        item["props"].get("value")
        for item in demo.config["components"]
        if item["type"] == "button"
    }
    assert {"清晰", "不清晰"} <= buttons
    assert "临界" not in buttons
    assert "btn-borderline" not in demo.head


def test_annotation_gallery_arrow_keys_do_not_reach_gallery_handler() -> None:
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the browser shortcut script")
    script = """
const vm = require('node:vm');
const head = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const clicks = [];
class Element {
    constructor(tagName, gallery) { this.tagName = tagName; this.gallery = gallery; }
    closest() { return this.gallery ? this : null; }
}
global.Element = Element;
global.window = {addEventListener() {}};
global.document = {
    addEventListener(type, handler, capture) { this.handler = handler; this.capture = capture; },
    getElementById(id) {
        return {hasAttribute: () => false, getAttribute: () => null, click: () => clicks.push(id)};
    },
};
vm.runInThisContext(head.replace('<script>', '').replace('</script>', ''));
function press(key, target) {
    const event = {key, target, prevented: false, stopped: false,
        preventDefault() { this.prevented = true; },
        stopPropagation() { this.stopped = true; }};
    document.handler(event);
    return {prevented: event.prevented, stopped: event.stopped};
}
const gallery = press('ArrowRight', new Element('BUTTON', true));
const outside = press('ArrowLeft', new Element('BUTTON', false));
const input = press('ArrowRight', new Element('INPUT', true));
console.log(JSON.stringify({capture: document.capture, gallery, outside, input, clicks}));
"""
    result = subprocess.run(
        [node, "-e", script],
        input=json.dumps(demo.head),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "capture": True,
        "gallery": {"prevented": True, "stopped": True},
        "outside": {"prevented": True, "stopped": False},
        "input": {"prevented": False, "stopped": False},
        "clicks": ["btn-next", "btn-previous"],
    }


def test_thumbnail_selection_scrolls_once_after_gallery_refresh() -> None:
    import json
    import shutil
    import subprocess

    import pytest

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the browser gallery script")
    script = """
const vm = require('node:vm');
const head = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const handlers = {}, calls = [];
class Element {
    closest() { return this.thumbnail; }
}
global.Element = Element;
global.window = {addEventListener() {}};
global.document = {addEventListener(type, handler) { handlers[type] = handler; }};
global.requestAnimationFrame = callback => callback();
global.setTimeout = () => 1;
global.clearTimeout = () => {};
const strip = {
    isConnected: true, scrollLeft: 100,
    scrollTo(options) { calls.push(options); },
    getBoundingClientRect() { return {left: 0, width: 400}; },
    querySelector() { return {getBoundingClientRect: () => ({left: 300, width: 50})}; },
};
const thumbnail = {parentElement: strip, classList: {contains: () => false}};
const target = new Element();
target.thumbnail = thumbnail;
vm.runInThisContext(head.replace('<script>', '').replace('</script>', ''));
handlers.click({target});
strip.scrollTo({left: 200, behavior: 'smooth'});
strip.scrollTo({left: 300, behavior: 'smooth'});
const before = calls.length;
window.finishAnnotationThumbnailNavigation();
window.finishAnnotationThumbnailNavigation();
strip.scrollTo({left: 50, behavior: 'smooth'});
console.log(JSON.stringify({before, calls}));
"""
    result = subprocess.run(
        [node, "-e", script],
        input=json.dumps(demo.head),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == {
        "before": 0,
        "calls": [
            {"left": 225, "behavior": "smooth"},
            {"left": 50, "behavior": "smooth"},
        ],
    }

    gallery = next(
        item["id"] for item in demo.config["components"]
        if item["props"].get("elem_id") == "annotation-gallery"
    )
    selection = next(
        item for item in demo.config["dependencies"]
        if (gallery, "select") in item["targets"]
    )
    assert any(
        item["trigger_after"] == selection["id"]
        and item.get("js") == "() => window.finishAnnotationThumbnailNavigation()"
        for item in demo.config["dependencies"]
    )


def test_inference_page_and_api_reject_empty_version(tmp_path, monkeypatch) -> None:
    import pytest
    import webui.inference_tab as inference_tab

    data_root = tmp_path / "data"
    data_root.mkdir()
    monkeypatch.setattr(inference_tab, "ROOT", tmp_path)
    ui = create_ui()
    callbacks = {item.fn.__name__: item.fn for item in ui.fns.values()}
    for callback in ("predict_automatically", "predict_api"):
        with pytest.raises(gr.Error, match="请先准备包含已标注数据的基础版本"):
            callbacks[callback](["frame.png"])


def test_dataset_version_buttons_have_compact_and_prominent_sizes() -> None:
    buttons = {
        item["props"].get("value"): item["props"]
        for item in demo.config["components"]
        if item["type"] == "button"
    }

    assert buttons["刷新列表"]["size"] == "md"
    assert buttons["刷新列表"]["min_width"] == 115
    assert buttons["无法删除"]["interactive"] is False
    assert buttons["导入并创建新版本"]["size"] == "md"
    assert buttons["导入并创建新版本"]["min_width"] == 180
    assert buttons["无法删除"]["size"] == "md"
    assert buttons["无法删除"]["min_width"] == 115
    assert "切换版本" not in buttons


def test_empty_version_requires_training_page_to_create_first_version(tmp_path, monkeypatch) -> None:
    from pathlib import Path

    import cv2
    import numpy as np

    from annotation_storage import save_image_annotation

    data_root = tmp_path / "data"
    data_root.mkdir()
    service = webui_service.WebUIService()
    service.dataset_version_status(data_root)
    monkeypatch.setattr("webui.app.WebUIService", lambda: service)
    ui = create_ui(enable_training=True)
    refresh = next(item.fn for item in ui.fns.values() if item.fn.__name__ == "refresh_versions")
    submit = next(item.fn for item in ui.fns.values() if item.fn.__name__ == "import_dataset")
    train = next(item.fn for item in ui.fns.values() if item.fn.__name__ == "train")

    _, _, _, button, sharp, defocused = refresh(str(data_root))
    assert button.interactive is False
    assert sharp["interactive"] is False and defocused["interactive"] is False
    crop = data_root / "images" / "crop.png"
    crop.parent.mkdir()
    assert cv2.imwrite(str(crop), np.zeros((16, 16, 3), dtype=np.uint8))
    save_image_annotation(
        data_root / "annotations.sqlite3",
        {"image_path": "images/crop.png", "label": "sharp", "source_path": str(crop)},
    )

    _, message, _, button, sharp, defocused = refresh(str(data_root))
    assert button.interactive is False
    assert sharp["interactive"] is False and defocused["interactive"] is False
    assert "模型训练" in message
    assert not (data_root / "dataset_versions").exists()
    import pytest
    with pytest.raises(gr.Error, match="请先准备包含已标注数据的基础版本"):
        submit(str(data_root), None, None)
    queued = []
    monkeypatch.setattr(
        service.jobs, "start",
        lambda options, **kwargs: queued.append(options)
        or {"job_id": "test", "status": "queued", "output": options["output"]},
    )
    monkeypatch.setattr(
        service, "training_status",
        lambda job_id: {"status": "running", "return_code": None, "log": ""},
    )
    next(train(str(data_root), 7, "resnet18", 4, 224, 0.0003, 42, "cpu", "", False))
    assert service.dataset_version_status(data_root)["active_version"] == 0
    assert Path(queued[0]["database"]).parent.name == "v0000"
    assert queued[0]["epochs"] == 7 and queued[0]["architecture"] == "resnet18"
    _, _, _, button, sharp, defocused = refresh(str(data_root))
    assert button.interactive is True
    assert sharp["interactive"] is True and defocused["interactive"] is True


def test_dataset_version_training_details_are_at_the_bottom() -> None:
    components = demo.config["components"]

    def component_index(component_type: str, key: str, value: str) -> int:
        return next(
            index
            for index, component in enumerate(components)
            if component["type"] == component_type
            and component["props"].get(key) == value
        )

    training_details = component_index(
        "code", "label", "所选版本训练状态和日志（刷新版本列表更新）"
    )
    assert training_details > component_index("button", "value", "导入并创建新版本")
    assert training_details > component_index("file", "label", "不清晰（defocused）图片")


def test_version_selection_activates_version_and_delete_prompts(tmp_path, monkeypatch) -> None:
    import asyncio

    import cv2
    import numpy as np
    import pytest
    from gradio.state_holder import SessionState

    from dataset_versioning import DatasetVersionStore

    data_root = tmp_path / "data"
    data_root.mkdir()
    image = tmp_path / "image.png"
    assert cv2.imwrite(str(image), np.full((16, 16, 3), 100, dtype=np.uint8))
    store = DatasetVersionStore(data_root, data_root)
    store.import_labeled_images(
        {"sharp": [image]},
        config={},
        max_upload_bytes=1024 * 1024,
    )
    service = webui_service.WebUIService()
    monkeypatch.setattr("webui.app.WebUIService", lambda: service)
    ui = create_ui()
    callbacks = {item.fn.__name__: item.fn for item in ui.fns.values()}
    events = {item.fn.__name__: item for item in ui.fns.values()}

    _, _, delete_button, *_ = callbacks["refresh_versions"](str(data_root))
    assert delete_button.value == "删除所选版本"
    assert delete_button.interactive is True
    activate_event = events["activate_selected_version"]
    assert {event for _, event in activate_event.targets} == {"input"}
    activation_session = SessionState(ui)
    activation_session[activate_event.inputs[0]._id] = str(data_root)
    asyncio.run(
        ui.process_api(
            events["refresh_versions"], [None], state=activation_session
        )
    )
    activated = asyncio.run(
        ui.process_api(activate_event, [None, 0], state=activation_session)
    )
    assert activated["data"][0]["value"] == 0
    assert "已切换版本" in activated["data"][1]
    assert store.status()["active_version"] == 0
    asyncio.run(
        ui.process_api(activate_event, [None, 1], state=activation_session)
    )
    assert store.status()["active_version"] == 1

    delete = callbacks["delete_version"]
    _, cancelled_message, *_ = delete(str(data_root), 1, False)
    assert "已取消删除" in cancelled_message
    assert store.status()["active_version"] == 1

    delete_event = events["delete_version"]
    assert "window.confirm" in delete_event.js
    assert isinstance(delete_event.inputs[2], gr.Checkbox)
    assert delete_event.inputs[2].visible is False

    session = SessionState(ui)
    session[events["refresh_versions"].inputs[0]._id] = str(data_root)
    refreshed = asyncio.run(
        ui.process_api(events["refresh_versions"], [None], state=session)
    )
    assert refreshed["data"][0]["value"] == 1
    result = asyncio.run(
        ui.process_api(events["delete_version"], [None, 1, True], state=session)
    )
    assert result["data"][0]["value"] is None
    assert result["data"][0]["interactive"] is False
    assert result["data"][4]["interactive"] is False
    assert "自动切换到最近可用版本 v0000" in result["data"][1]
    assert store.status()["active_version"] == 0
    assert result["data"][3]["value"] == "无法删除"
    assert result["data"][3]["interactive"] is False


def test_training_completion_refreshes_automatic_model_info(tmp_path, monkeypatch) -> None:
    run = tmp_path / "data" / "runs" / "dataset-v0002"
    run.mkdir(parents=True)
    best = run / "best.pt"
    best.write_bytes(b"weights")
    (run / "last.pt").write_bytes(b"weights")
    monkeypatch.setattr(webui_service, "ROOT", tmp_path)
    monkeypatch.setattr(
        webui_service.WebUIService, "start_training",
        lambda self, payload: {"job_id": "job", "output": str(run), "status": "running"},
    )
    monkeypatch.setattr(
        webui_service.WebUIService, "training_status",
        lambda self, job_id: {"status": "completed", "return_code": 0, "log": ""},
    )
    ui = create_ui(enable_training=True)
    train = next(
        item.fn for item in ui.fns.values()
        if getattr(item.fn, "__name__", "") == "train"
    )
    updates = list(train(str(tmp_path / "data"), 1, "resnet18", 1, 32, 0.001, 42, "cpu", "", False))
    assert str(best) in updates[-1][2]


def test_inference_gallery_explains_result_annotations() -> None:
    gallery = next(
        item["props"]
        for item in demo.config["components"]
        if item["props"].get("elem_id") == "prediction-gallery"
    )

    assert "类别和最高概率" in gallery["label"]
    assert "各类别概率" in gallery["label"]
    assert "推理失败图片不展示" in gallery["label"]


def test_prediction_gallery_hover_frame_covers_full_thumbnail() -> None:
    css = demo.css

    assert "#prediction-gallery .grid-wrap {" in css
    assert "padding-left: 0 !important;" in css
    assert "padding-right: 0 !important;" in css
    assert "#prediction-gallery .thumbnail-lg::after {" in css
    assert "inset: 0;" in css
    assert "pointer-events: none;" in css
    assert "#prediction-gallery .thumbnail-lg:hover::after" in css
    assert "#prediction-gallery .thumbnail-lg.selected::after" in css


def test_upload_previews_images_and_clears_previous_results(tmp_path) -> None:
    button = next(
        item["props"]
        for item in demo.config["components"]
        if item["props"].get("value") == "开始推理"
    )
    callback = next(
        item
        for item in demo.fns.values()
        if item.fn.__name__ == "update_uploaded_images"
    )

    assert button["interactive"] is False
    for files in (None, []):
        button_update, previews, message, rows = callback.fn(files)
        assert button_update["interactive"] is False
        assert (previews, message, rows) == ([], "", [])

    files = [str(tmp_path / "first.png"), str(tmp_path / "second.png")]
    button_update, previews, message, rows = callback.fn(files)
    assert button_update["interactive"] is True
    assert previews == files
    assert (message, rows) == ("", [])
    gallery = next(component for component in callback.outputs if isinstance(component, gr.Gallery))
    processed = gallery.postprocess(previews)
    assert [item.image.path for item in processed.root] == files
    assert all(item.caption is None for item in processed.root)


def test_upload_tiff_is_converted_for_browser_preview(tmp_path) -> None:
    import numpy as np
    from PIL import Image

    path = tmp_path / "frame.tiff"
    Image.new("RGB", (2, 1), (255, 0, 0)).save(path)
    callback = next(
        item.fn for item in demo.fns.values()
        if item.fn.__name__ == "update_uploaded_images"
    )

    _, previews, _, _ = callback([str(path)])

    assert len(previews) == 1
    np.testing.assert_array_equal(previews[0], [[[255, 0, 0], [255, 0, 0]]])


def test_invalid_tiff_warns_without_blocking_inference(tmp_path, monkeypatch) -> None:
    path = tmp_path / "broken.tif"
    path.write_bytes(b"not an image")
    warnings = []
    monkeypatch.setattr(gr, "Warning", warnings.append)
    callback = next(
        item.fn for item in demo.fns.values()
        if item.fn.__name__ == "update_uploaded_images"
    )

    button, previews, message, rows = callback([str(path)])

    assert button["interactive"] is True
    assert previews == [str(path)]
    assert (message, rows) == ("", [])
    assert len(warnings) == 1
    assert "broken.tif 无法预览" in warnings[0]


def test_inference_results_use_english_labels_and_probability_columns(monkeypatch, tmp_path) -> None:
    annotated_image = object()
    monkeypatch.setattr(webui_service, "ROOT", tmp_path)
    monkeypatch.setattr(
        webui_service.WebUIService, "require_dataset_version",
        lambda self, *args, **kwargs: None,
    )
    checkpoint = tmp_path / "data" / "runs" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(
        webui_service.WebUIService,
        "predict",
        lambda self, files, *, model, device: {
            "results": [
                {
                    "filename": "frame.png",
                    "prediction": {
                        "status": "defocused",
                        "label_zh": "不清晰",
                        "probabilities": {
                            "sharp": 0.1,
                            "defocused": 0.9,
                        },
                    },
                    "error": None,
                    "annotated_image": annotated_image,
                }
            ]
        },
    )
    ui = create_ui()
    callback = next(
        item.fn for item in ui.fns.values() if item.fn.__name__ == "predict_api"
    )

    _, previews, rows = callback(["frame.png"])

    assert rows == [
        ["frame.png", "defocused", "10.0%", "90.0%", ""]
    ]
    assert len(previews) == 1
    assert previews[0][0] is annotated_image
    assert previews[0][1] == (
        "frame.png: 不清晰 (defocused) · sharp 10.0% · defocused 90.0%"
    )


def test_page_inference_uses_latest_best_and_auto_device_each_time(tmp_path, monkeypatch) -> None:
    import os
    import pytest

    monkeypatch.setattr(webui_service, "ROOT", tmp_path)
    monkeypatch.setattr(
        webui_service.WebUIService, "require_dataset_version",
        lambda self, *args, **kwargs: None,
    )
    calls = []
    monkeypatch.setattr(
        webui_service.WebUIService, "predict",
        lambda self, files, *, model, device: calls.append((model, device)) or {"results": []},
    )
    ui = create_ui()
    callback = next(item.fn for item in ui.fns.values()
                    if getattr(item.fn, "__name__", "") == "predict_automatically")
    api_callback = next(item.fn for item in ui.fns.values()
                        if getattr(item.fn, "__name__", "") == "predict_api")
    with pytest.raises(Exception, match="未发现"):
        callback(["frame.png"])
    with pytest.raises(Exception, match="未发现"):
        api_callback(["frame.png"])
    older = tmp_path / "data" / "runs" / "dataset-v0001" / "best.pt"
    older.parent.mkdir(parents=True)
    older.write_bytes(b"old")
    os.utime(older, (1000000, 1000000))
    callback(["frame.png"])
    newer = tmp_path / "data" / "runs" / "dataset-v0002" / "best.pt"
    newer.parent.mkdir(parents=True)
    newer.write_bytes(b"new")
    callback(["frame.png"])
    result = api_callback(["frame.png"])
    assert len(result) == 3
    assert calls == [(str(older), "auto"), (str(newer), "auto"), (str(newer), "auto")]


def test_training_controls_use_recommended_defaults() -> None:
    components = {
        item["props"].get("label"): item["props"]
        for item in demo.config["components"]
    }

    assert components["Epoch"]["value"] == 30
    assert components["模型架构"]["value"] == "mobilenet_v3_large"
    assert components["Batch size"]["value"] == 16
    assert components["输入尺寸"]["value"] == 224
    assert components["学习率"]["value"] == 0.0001
    assert components["训练设备"]["value"] == "auto"
    assert components["显式下载 torchvision 预训练权重（需要网络）"]["value"] is True
    assert "不要设为 1.0" in components["学习率"]["info"]


def test_default_ui_excludes_annotation_and_training() -> None:
    inference_demo = create_demo()
    component_labels = {
        item["props"].get("label")
        for item in inference_demo.config["components"]
    }
    component_values = [
        item["props"].get("value")
        for item in inference_demo.config["components"]
    ]
    callback_names = {
        item.get("api_name") for item in inference_demo.config["dependencies"]
    }

    assert "选择图片（可多选）" in component_labels
    assert "开始推理" in component_values
    assert not {"Epoch", "工作区根目录", "图片标注"} & component_labels
    assert "predict_images" in callback_names
    assert not {"train", "scan_workspaces", "begin_annotation"} & callback_names


def test_inference_api_documentation_describes_request_and_response() -> None:
    endpoint = demo.get_api_info()["named_endpoints"]["/predict_images"]
    assert "自动使用最新" in endpoint["description"]

    parameter_descriptions = {
        parameter["parameter_name"]: parameter["python_type"]["description"]
        for parameter in endpoint["parameters"]
    }
    assert "图片文件列表" in parameter_descriptions["files"]
    assert "每张图片最大 40 MiB" in parameter_descriptions["files"]
    assert set(parameter_descriptions) == {"files"}

    return_labels = [item["label"] for item in endpoint["returns"]]
    assert "成功获得推理结果数 / 输入图片总数" in return_labels[0]
    assert "例如：完成：2/3 张图片获得推理结果" in return_labels[0]
    assert "类别和最高概率" in return_labels[1]
    assert "各类别概率" in return_labels[1]
    assert "失败图片不展示" in return_labels[1]
    assert "sharp/defocused/uncertain" in return_labels[2]
    assert "softmax 概率百分比〔未校准〕" in return_labels[2]
    assert "错误列显示原因" in return_labels[2]


def test_business_apis_are_named_and_page_events_are_not_published() -> None:
    named_endpoints = demo.get_api_info()["named_endpoints"]

    assert {
        "/activate_dataset_version",
        "/annotation_status",
        "/claim_next_unlabeled",
        "/dataset_version_status",
        "/delete_dataset_version",
        "/import_labeled_dataset",
        "/list_models",
        "/navigate_annotation",
        "/predict_images",
        "/save_annotation",
        "/start_annotation",
        "/start_training",
        "/training_status",
        "/upload_images",
    } == set(named_endpoints)

    prediction = named_endpoints["/predict_images"]
    assert len(prediction["parameters"]) == 1
    assert len(prediction["returns"]) == 3
    assert all(
        parameter["python_type"]["description"]
        for parameter in prediction["parameters"]
    )
    assert all(result["label"] for result in prediction["returns"])
    assert all(
        result["type"]
        for endpoint in named_endpoints.values()
        for result in endpoint["returns"]
    )
    annotation_response = named_endpoints["/start_annotation"]["returns"][0]["type"]
    assert "session_id" in annotation_response["properties"]
    assert "current" in annotation_response["properties"]
    import_parameters = named_endpoints["/import_labeled_dataset"]["parameters"]
    assert [
        item["parameter_name"] for item in import_parameters
    ] == [
        "dataset_root",
        "sharp_files",
        "defocused_files",
    ]
    delete_parameters = named_endpoints["/delete_dataset_version"]["parameters"]
    assert [item["parameter_name"] for item in delete_parameters] == [
        "dataset_root", "version",
    ]


def test_all_named_apis_document_parameters_and_responses() -> None:
    named_endpoints = create_ui(
        enable_annotation=True, enable_training=True
    ).get_api_info()["named_endpoints"]

    for endpoint in named_endpoints.values():
        assert endpoint["description"].strip()
        assert endpoint["returns"]
        assert all(
            parameter["python_type"]["description"].strip()
            for parameter in endpoint["parameters"]
        )
        assert all(result["label"].strip() and result["type"] for result in endpoint["returns"])

    training_parameters = {
        parameter["parameter_name"]: parameter["python_type"]["description"]
        for parameter in named_endpoints["/start_training"]["parameters"]
    }
    assert "默认 30" in training_parameters["epochs"]
    assert "mobilenet_v3_small" in training_parameters["architecture"]
    assert "auto、cpu、cuda" in training_parameters["device"]

    annotation_response = named_endpoints["/annotation_status"]["returns"][0][
        "python_type"
    ]["description"]
    assert "claimed_by_other" in annotation_response
    assert "image_size" in annotation_response
    field_descriptions = {
        "/list_models": (
            "runs_dir", "models", "path", "dataset", "workspace", "modified",
            "architecture", "input_size", "dataset_version",
        ),
        "/dataset_version_status": (
            "active_version", "latest_version", "versions", "version", "parent",
            "created_at", "sample_count", "source_hashes", "training",
            "job_id", "status", "return_code",
        ),
        "/import_labeled_dataset": (
            "active_version", "latest_version", "versions", "training_job",
            "job_id", "status", "output",
        ),
        "/activate_dataset_version": (
            "active_version", "latest_version", "versions",
        ),
        "/delete_dataset_version": (
            "active_version", "latest_version", "versions",
        ),
        "/training_status": (
            "job_id", "status", "return_code", "output", "log",
        ),
        "/start_annotation": (
            "session_id", "total", "index", "workspace_name", "input_dir",
            "output_dir", "roi_database_path", "current",
        ),
        "/annotation_status": (
            "session_id", "index", "total", "filename", "image_path", "label",
            "claimed_by_other", "labeled_count", "roi", "image_size",
        ),
        "/claim_next_unlabeled": ("claimed", "current"),
        "/save_annotation": ("saved", "skipped", "current"),
    }
    for api_name, field_names in field_descriptions.items():
        description = named_endpoints[api_name]["returns"][0]["python_type"]["description"]
        assert all(field_name in description for field_name in field_names), api_name


def test_import_api_documents_parameters_validation_and_training() -> None:
    endpoint = create_ui().get_api_info()["named_endpoints"]["/import_labeled_dataset"]
    assert "须先有包含标注的有效版本" in endpoint["description"]
    parameters = {
        p["parameter_name"]: p["python_type"]["description"]
        for p in endpoint["parameters"]
    }
    assert "服务端" in parameters["dataset_root"]
    assert "待提交的标注" in parameters["dataset_root"]
    for key, label in (
        ("sharp_files", "清晰"),
        ("defocused_files", "不清晰"),
    ):
        assert label in parameters[key]
        assert "空列表" in parameters[key]
        assert "40 MiB" in parameters[key]
        assert "SHA-256" in parameters[key]
    return_info = endpoint["returns"][0]
    for text in (
        "active_version", "latest_version", "versions", "version", "parent",
        "created_at", "sample_count", "source_hashes", "training_job",
        "job_id", "status", "output", "/training_status",
    ):
        assert text in return_info["python_type"]["description"]
    result_schema = return_info["type"]
    assert "training_job" in result_schema["required"]
    assert {"job_id", "status", "output"} <= set(
        result_schema["properties"]["training_job"]["properties"]
    )


def test_upload_images_api_validates_files_and_exposes_documentation(tmp_path, monkeypatch) -> None:
    import cv2
    import numpy as np
    import pytest

    ui = create_ui()
    endpoint = ui.get_api_info()["named_endpoints"]["/upload_images"]
    assert [param["parameter_name"] for param in endpoint["parameters"]] == ["files"]
    assert endpoint["description"] == "校验上传图片，不会保存到数据集或触发推理、训练。"
    parameter_description = endpoint["parameters"][0]["python_type"]["description"]
    assert all(text in parameter_description for text in
               ("handle_file", "40 MiB", "可解码"))
    output_description = endpoint["returns"][0]["python_type"]["description"]
    assert all(text in output_description for text in
               ("server_path", "filename", "size_bytes", "可能被清理"))
    callback = next(item.fn for item in ui.fns.values()
                    if getattr(item.fn, "__name__", "") == "upload_images")
    image = tmp_path / "frame.png"
    assert cv2.imwrite(str(image), np.zeros((10, 10, 3), dtype=np.uint8))
    result = callback([{"path": str(image)}])
    assert result == [{"server_path": str(image), "filename": "frame.png",
                       "size_bytes": image.stat().st_size}]
    with pytest.raises(ValueError, match="at least one"):
        callback([])
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        callback([{"path": str(bad)}])
    other = tmp_path / "bad.txt"
    other.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="extension"):
        callback([{"path": str(other)}])
    monkeypatch.setattr("webui.public_api.MAX_UPLOAD_BYTES", 1)
    with pytest.raises(ValueError, match="exceeds"):
        callback([{"path": str(image)}])
    monkeypatch.setattr("webui.public_api.MAX_UPLOAD_BYTES", 40 * 1024 * 1024)
    monkeypatch.setattr("webui.public_api.load_config",
                        lambda _path: {"image": {"max_dimension": 5}})
    with pytest.raises(ValueError, match="exceed"):
        callback([{"path": str(image)}])


def test_webui_uses_one_fixed_data_directory_without_workspace_picker() -> None:
    labels = {
        item["props"].get("label")
        for item in demo.config["components"]
    }

    assert "工作区根目录" not in labels
    assert "工作区子文件夹" not in labels
    assert "数据集目录（当前基础数据集）" not in labels
    root = next(
        component for component in demo.blocks.values()
        if isinstance(component, gr.State)
        and component.value == str(webui_service.ROOT / "data")
    )
    for callback in ("begin_annotation", "refresh_versions", "import_dataset", "train"):
        assert any(
            item.fn.__name__ == callback and root in item.inputs
            for item in demo.fns.values()
        )
    assert any(
        item.fn.__name__ == "begin_annotation"
        for item in demo.fns.values()
    )


def test_gallery_selection_maps_visible_thumbnail_to_absolute_image() -> None:
    indices = [3, 4, 5, 6, 7]

    assert _selected_gallery_index(indices, 2) == 5
    assert _selected_gallery_index(indices, (4, 0)) == 7


def test_gallery_selection_rejects_stale_position() -> None:
    import pytest

    with pytest.raises(ValueError, match="缩略图位置已失效"):
        _selected_gallery_index([10, 11], 2)


def test_gallery_selection_refreshes_thumbnails_and_index_mapping(monkeypatch) -> None:
    from types import SimpleNamespace

    gallery_result = {
        "gallery": ["refreshed-thumbnail"],
        "gallery_indices": [4, 5, 6],
        "index": 5,
        "total": 10,
        "labeled_count": 2,
        "label": "sharp",
        "filename": "frame-6.png",
        "preview_errors": [],
        "roi": {"x": 0, "y": 0, "width": 1, "height": 1},
        "image_size": {"width": 1, "height": 1},
    }
    navigated_indices = []
    monkeypatch.setattr(
        webui_service.WebUIService,
        "navigate",
        lambda self, session_id, index, *, current_only=False:
            navigated_indices.append((index, current_only)) or gallery_result,
    )
    monkeypatch.setattr(
        webui_service.WebUIService,
        "get_annotation_session",
        lambda self, session_id: {
            "output_dir": "C:/output",
            "roi_database_path": "C:/output/annotations.sqlite3",
            "index": 5,
        },
    )
    renders = []
    monkeypatch.setattr(
        webui_service.WebUIService,
        "render_annotation",
        lambda self, session, *, original, previous=None, current_only=False:
            renders.append((original, previous, current_only)) or gallery_result,
    )
    callback = next(
        item.fn for item in demo.fns.values() if item.fn.__name__ == "_select_neighbour"
    )

    outputs = callback(
        "session",
        [3, 4, 5],
        False,
        SimpleNamespace(index=2),
    )

    assert navigated_indices == [(5, True)]
    assert renders == [(False, gallery_result, True)]
    assert outputs[0]["value"] == ["refreshed-thumbnail"]
    assert outputs[0]["selected_index"] == 1
    assert outputs[0]["preview"] is True
    assert outputs[1] == "frame-6.png"
    assert "frame-6.png" not in outputs[2]
    assert "**第 6 / 10 张**" in outputs[2]
    assert "已标注 **2 张**" in outputs[2]
    assert "当前标签：**清晰**" in outputs[2]
    assert "输出目录" not in outputs[2]
    assert "标注库" not in outputs[2]
    assert outputs[-1] == [4, 5, 6]


def test_annotation_output_reuse_and_render_fallbacks() -> None:
    import numpy as np
    from webui.annotation_tab import _annotation_outputs

    image = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
    rendered = {
        "gallery": [image],
        "gallery_indices": [0],
        "index": 0,
        "total": 1,
        "labeled_count": 1,
        "label": "sharp",
        "filename": "frame.png",
        "preview_errors": [],
    }

    class Service:
        def __init__(self):
            self.session = {"index": 0, "output_dir": "out", "roi_database_path": "db"}
            self.calls = []

        def get_annotation_session(self, session_id):
            return self.session

        def render_annotation(self, session, *, original, previous=None, current_only=False):
            self.calls.append((original, previous, current_only))
            return {**rendered, "gallery": [image.copy()]}

    service = Service()
    baseline = _annotation_outputs(service, "session")
    assert service.calls == [(False, None, True)]
    service.calls.clear()
    actual = _annotation_outputs(service, "session", rendered=rendered)
    assert service.calls == [(False, rendered, True)]
    assert actual[1:] == baseline[1:]
    assert actual[0].keys() == baseline[0].keys()
    assert actual[0]["selected_index"] == baseline[0]["selected_index"]
    np.testing.assert_array_equal(actual[0]["value"][0], baseline[0]["value"][0])

    service.calls.clear()
    _annotation_outputs(service, "session", original=True, rendered=rendered)
    _annotation_outputs(
        service, "session", rendered={**rendered, "preview_errors": ["failed.png"]}
    )
    service.session["index"] = 1
    _annotation_outputs(service, "session", rendered=rendered)
    assert service.calls == [
        (True, None, True), (False, None, True), (False, rendered, True)
    ]


def test_begin_annotation_shows_status_without_paths_or_loaded_count_message(monkeypatch) -> None:
    monkeypatch.setattr(
        webui_service.WebUIService,
        "start_annotation",
        lambda self, root: {"session_id": "session", "total": 800},
    )
    monkeypatch.setattr(
        webui_service.WebUIService,
        "get_annotation_session",
        lambda self, session_id: {
            "output_dir": "C:/output",
            "roi_database_path": "C:/output/annotations.sqlite3",
        },
    )
    monkeypatch.setattr(
        webui_service.WebUIService,
        "render_annotation",
        lambda self, session, *, original, current_only=False: {
            "gallery": [],
            "gallery_indices": [],
            "index": 0,
            "total": 800,
            "labeled_count": 0,
            "label": None,
            "filename": "frame-1.png",
            "preview_errors": [],
        },
    )
    callback = next(
        item.fn for item in demo.fns.values() if item.fn.__name__ == "begin_annotation"
    )

    outputs = callback("data", False)

    assert outputs[1] == ""
    assert "已载入 800 张" not in outputs[4]
    assert "**第 1 / 800 张**" in outputs[4]
    assert "输出目录" not in outputs[4]
    assert "标注库" not in outputs[4]


def test_annotation_page_has_no_manual_roi_controls() -> None:
    labels = {
        item["props"].get("label") for item in demo.config["components"]
    }
    assert not {"x", "y", "width", "height"} & labels
    assert not any(
        item.fn.__name__ in {"update_roi", "constrain_roi_inputs"}
        for item in demo.fns.values()
    )
    assert "/update_annotation_roi" not in demo.get_api_info()["named_endpoints"]


def test_annotation_gallery_provides_preview_without_separate_image_view() -> None:
    components = demo.config["components"]
    gal_images = [
        item for item in components
        if item["type"] == "gallery"
        and item["props"].get("columns") == 2
        and item["props"].get("show_label") is False
    ]
    assert len(gal_images) == 1, f"expected 1 neighbour gallery, got {len(gal_images)}"
    gallery = gal_images[0]["props"]
    assert gallery.get("elem_id") == "annotation-gallery"
    assert gallery.get("allow_preview") is True
    assert gallery.get("object_fit") == "contain"
    assert gallery.get("height") == "75vh"
    assert gallery.get("columns") == 2
    filename = next(
        item
        for item in components
        if item["type"] == "markdown"
        and item["props"].get("elem_id") == "annotation-filename"
    )
    assert filename["props"]["elem_classes"] == ["status-text"]
    counter = next(
        item
        for item in components
        if item["type"] == "markdown"
        and item["props"].get("elem_id") == "annotation-counter"
    )
    assert components.index(filename) < components.index(counter)
    assert not [
        item
        for item in components
        if item["type"] == "image" and item["props"].get("label") == "当前图片"
    ]
    assert ".preview img {" in demo.css
    assert "margin: auto !important;" in demo.css
    assert "max-height: min(75vh, 900px) !important;" in demo.css
    assert "#annotation-gallery .thumbnail-small {" in demo.css
    assert "width: clamp(36px, calc((100vw - 32px) / 16), 84px) !important;" in demo.css
    assert "#annotation-gallery .preview .media-button {" in demo.css
    assert "height: calc(100% - 104px) !important;" in demo.css
    buttons = {
        item["props"]["value"]: item["props"]
        for item in components
        if item["type"] == "button"
        and item.get("props", {}).get("value")
        in ("← 上一张", "下一张 →", "下一张未标注 →")
    }
    assert buttons["← 上一张"]["size"] == "lg"
    assert buttons["下一张 →"]["size"] == "lg"
    assert buttons["下一张未标注 →"]["size"] == "lg"
    index = next(
        item
        for item in components
        if item["type"] == "number"
        and item.get("props", {}).get("placeholder") == "图片序号"
    )
    assert index["props"]["show_label"] is False
    assert '#annotation-index input[type="number"]' in demo.css
    assert "::-webkit-inner-spin-button" in demo.css
    assert "::-webkit-outer-spin-button" in demo.css


def test_annotation_image_actions_keep_original_view_toggle_state() -> None:
    components = {item["id"]: item for item in demo.config["components"]}
    assert not [
        item
        for item in components.values()
        if item["type"] == "textbox"
        and "标注者" in item.get("props", {}).get("label", "")
    ]
    toggle_button = next(
        item["id"]
        for item in components.values()
        if item["type"] == "button"
        and item.get("props", {}).get("value") == "原图：关"
    )
    toggle_event = next(
        dep for dep in demo.config["dependencies"]
        if (toggle_button, "click") in dep["targets"]
    )
    original_view = toggle_event["outputs"][0]
    assert components[original_view]["type"] == "state"
    assert demo.blocks[original_view].value is False
    gallery = next(
        item["id"]
        for item in components.values()
        if item["type"] == "gallery"
        and item.get("props", {}).get("elem_id") == "annotation-gallery"
    )
    annotation_actions = [
        dependency
        for dependency in demo.config["dependencies"]
        if gallery in dependency["outputs"]
    ]
    assert annotation_actions
    assert all(original_view in dep["inputs"] for dep in annotation_actions)


def test_original_view_toggle_updates_display_and_state(monkeypatch) -> None:
    import webui.annotation_tab as annotation_tab

    renders = []

    def render_outputs(service, session, *, original):
        renders.append((session, original))
        return "gallery", "file", "status", 1, []

    monkeypatch.setattr(
        annotation_tab,
        "_annotation_outputs",
        render_outputs,
    )
    callback = next(
        item.fn for item in demo.fns.values() if item.fn.__name__ == "toggle_original_view"
    )

    enabled = callback("session", False)
    disabled = callback("session", enabled[0])

    assert renders == [
        ("session", True),
        ("session", False),
    ]
    assert enabled[:2] == (
        True, gr.update(value="原图：开", variant="primary")
    )
    assert disabled[:2] == (
        False, gr.update(value="原图：关", variant="secondary")
    )
    assert enabled[2:] == disabled[2:] == ("gallery", "file", "status", 1, [])
    assert callback("", False)[2:] == annotation_tab._no_session_annotation


def test_annotation_image_switching_hides_loading_animation() -> None:
    components = {item["id"]: item for item in demo.config["components"]}
    gallery_id = next(
        component_id
        for component_id, item in components.items()
        if item["type"] == "gallery"
        and item["props"].get("elem_id") == "annotation-gallery"
    )
    switch_events = [
        dependency
        for dependency in demo.config["dependencies"]
        if gallery_id in dependency["outputs"]
        and any(event != "load" for _, event in dependency["targets"])
    ]

    assert switch_events
    assert all(event["show_progress"] == "hidden" for event in switch_events)


def test_next_annotation_navigates_to_the_immediately_following_image(monkeypatch) -> None:
    gallery_result = {
        "gallery": [],
        "gallery_indices": [],
        "index": 8,
        "total": 10,
        "labeled_count": 0,
        "label": None,
        "filename": "frame-9.png",
        "preview_errors": [],
        "roi": {"x": 0, "y": 0, "width": 1, "height": 1},
        "image_size": {"width": 1, "height": 1},
    }
    navigated_indices = []
    monkeypatch.setattr(
        webui_service.WebUIService,
        "navigate",
        lambda self, session_id, index, *, current_only=False:
            navigated_indices.append((index, current_only)),
    )
    monkeypatch.setattr(
        webui_service.WebUIService,
        "get_annotation_session",
        lambda self, session_id: {
            "output_dir": "C:/output",
            "roi_database_path": "C:/output/annotations.sqlite3",
        },
    )
    monkeypatch.setattr(
        webui_service.WebUIService,
        "render_annotation",
        lambda self, session, *, original, current_only=False: gallery_result,
    )
    callback = next(
        item.fn for item in demo.fns.values() if item.fn.__name__ == "next_annotation"
    )

    callback("session", 8, False)

    assert navigated_indices == [(8, True)]


def test_annotation_label_button_allows_relabeling(monkeypatch) -> None:
    import webui.annotation_tab as annotation_tab

    calls = []
    monkeypatch.setattr(
        webui_service.WebUIService,
        "save_label",
        lambda self, session, label, **kwargs: (
            calls.append((session, label, kwargs)) or {"skipped": None}
        ),
    )
    monkeypatch.setattr(
        annotation_tab, "_annotation_outputs",
        lambda *args, **kwargs: ([], "", "", 1, []),
    )
    button_id = next(
        item["id"] for item in demo.config["components"]
        if item["props"].get("elem_id") == "btn-defocused"
    )
    dependency = next(
        item for item in demo.config["dependencies"]
        if (button_id, "click") in item["targets"]
    )

    demo.fns[dependency["id"]].fn("session", False)

    assert calls == [
        ("session", "defocused", {"advance": True, "overwrite": True})
    ]


def test_annotation_counter_has_room_for_status_text() -> None:
    counter = next(
        item
        for item in demo.config["components"]
        if item["type"] == "markdown"
        and item["props"].get("elem_id") == "annotation-counter"
    )

    assert counter["props"]["elem_classes"] == ["status-text"]
    assert "#annotation-counter p {" in demo.css
    assert "overflow-wrap: anywhere;" in demo.css
