"""「图片标注」标签页：缩略图导航与快捷标注。"""

from __future__ import annotations

from typing import Any

import gradio as gr

from webui.data_root import DataRootPanel
from webui_service import WebUIService

_no_session_annotation = ([], "点击“载入 data 图片”开始标注。", 1, [])


def _selected_gallery_index(
    indices: list[int], selected_position: int | tuple[int, ...] | list[int]
) -> int:
    """Map a visible gallery position to the absolute source-image index."""
    position = (
        selected_position[0]
        if isinstance(selected_position, (tuple, list))
        else selected_position
    )
    if not 0 <= position < len(indices):
        raise ValueError("thumbnail position is out of range; refresh the gallery")
    return indices[position]


def _annotation_outputs(
    service: WebUIService, session_id: str, *, original: bool = False
) -> tuple[Any, ...]:
    session = service.get_annotation_session(session_id)
    result = service.render_annotation(session, original=original)
    preview_errors = result.get("preview_errors", [])
    preview_warning = (
        f' | 无法预览：{", ".join(preview_errors)}' if preview_errors else ""
    )
    gallery_indices = result["gallery_indices"]
    label_message = " | 已标注" if result["label"] else ""
    return (
        gr.update(
            value=result["gallery"],
            selected_index=(
                gallery_indices.index(result["index"])
                if result["index"] in gallery_indices
                else None
            ),
            preview=True,
        ),
        (
            f'{result["index"] + 1} / {result["total"]} | 已标注 {result["labeled_count"]} 张'
            f' | 当前：{result["label"] or "未标注"} | {result["filename"]}'
            f'{label_message}'
            f'{preview_warning}'
        ),
        result["index"] + 1,
        gallery_indices,
    )


def build_annotation_tab(
    service: WebUIService, data_root: DataRootPanel, blocks: gr.Blocks
) -> None:
    gr.Markdown(
        "打开页面后会自动载入 `data/` 中的原始图片。"
        "点击下方缩略图可放大预览，"
        "点击「清晰 / 不清晰」保存标注并切换到下一张，"
        "标注后可创建数据集版本并自动排队训练；"
        "也可按 ← 清晰、→ 不清晰快速标注；"
        "每张图片由程序自动识别黑边或温度色标；未识别时保留整图，"
        "标签与热区裁剪图写入 `data/images/`。",
        elem_classes=["tab-hint"],
    )
    annotation_session = gr.State("")
    gallery_indices_state = gr.State([])
    annotation_gallery = gr.Gallery(
        label="图片预览",
        show_label=False,
        elem_id="annotation-gallery",
        columns=2,
        rows=None,
        type="numpy",
        height="75vh",
        object_fit="contain",
        allow_preview=True,
    )
    annotation_message = gr.Markdown(elem_classes=["status-text"])
    with gr.Row(equal_height=True, elem_classes=["nav-row"]):
        previous_button = gr.Button(
            "← 上一张",
            size="lg",
            scale=0,
            min_width=110,
            interactive=False,
            elem_id="btn-previous",
        )
        annotation_index = gr.Number(
            label="跳转到图片序号",
            value=1,
            precision=0,
            show_label=False,
            placeholder="序号",
            container=False,
            scale=0,
            min_width=100,
        )
        next_button = gr.Button(
            "下一张 →",
            size="lg",
            scale=0,
            min_width=110,
            interactive=False,
        )
        next_unlabeled_button = gr.Button(
            "下一张未标注 →",
            size="lg",
            scale=0,
            min_width=160,
            interactive=False,
        )
        quick_sharp = gr.Button(
            "清晰",
            variant="primary",
            size="lg",
            scale=0,
            min_width=110,
            interactive=False,
            elem_id="btn-sharp",
        )
        quick_defocused = gr.Button(
            "不清晰",
            variant="stop",
            size="lg",
            scale=0,
            min_width=110,
            interactive=False,
            elem_id="btn-defocused",
        )
        create_version_button = gr.Button(
            "创建数据集版本并训练",
            variant="primary",
            size="lg",
            scale=0,
            min_width=260,
        )
        original_view = gr.Checkbox(
            label="显示原图与热区框",
            value=False,
            scale=0,
            min_width=170,
            elem_classes=["plain-checkbox"],
        )
    with gr.Row():
        annotation_counter = gr.Markdown(
            "打开页面后自动载入。",
            elem_id="annotation-counter",
            elem_classes=["status-text"],
        )
        create_version_message = gr.Markdown()

    def create_version(root: str) -> str:
        try:
            status = service.create_annotation_version(root)
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(f"创建数据集版本失败：{exc}") from exc
        job = status["training_job"]
        return (
            f'已创建 v{status["active_version"]:04d}，训练任务状态：'
            f'{job["status"]}，任务 ID：`{job["job_id"]}`。'
            "请到数据集版本页面查看训练结果。"
        )

    create_version_button.click(
        create_version,
        inputs=data_root.root,
        outputs=create_version_message,
        api_name=False,
    )
    annotation_view_outputs = [
        annotation_gallery,
        annotation_counter,
        annotation_index,
        gallery_indices_state,
    ]

    annotation_buttons = [
        previous_button,
        next_button,
        next_unlabeled_button,
        quick_sharp,
        quick_defocused,
    ]

    def _annotation_buttons_update(enabled: bool) -> tuple[Any, ...]:
        return tuple(gr.update(interactive=enabled) for _ in annotation_buttons)

    def begin_annotation(root: str, original: bool) -> tuple[Any, ...]:
        try:
            result = service.start_annotation(root)
            return (
                result["session_id"],
                (
                    f'已载入 {result["total"]} 张图片（按需读取），输出目录：{result["output_dir"]}'
                    f'；标注数据库：{result["roi_database_path"]}'
                ),
                *_annotation_outputs(service, result["session_id"], original=original),
                *_annotation_buttons_update(True),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            return (
                "",
                f"启动失败：{exc}",
                *_no_session_annotation,
                *_annotation_buttons_update(False),
            )

    blocks.load(
        begin_annotation,
        inputs=[data_root.root, original_view],
        outputs=[
            annotation_session,
            annotation_message,
            *annotation_view_outputs,
            *annotation_buttons,
        ],
        api_name=False,
    )

    def navigate_annotation(
        session_id: str, index: float, original: bool = False
    ) -> tuple[Any, ...]:
        if not session_id:
            return _no_session_annotation
        try:
            service.navigate(session_id, int(index) - 1)
            return _annotation_outputs(service, session_id, original=original)
        except (OSError, ValueError, RuntimeError) as exc:
            return ([], f"跳转失败：{exc}", index, [])

    previous_button.click(
        lambda session, index, original: navigate_annotation(
            session, max(1, index - 1), original
        ),
        inputs=[annotation_session, annotation_index, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )

    def next_annotation(
        session_id: str, index: float, original: bool
    ) -> tuple[Any, ...]:
        if not session_id:
            return _no_session_annotation
        return navigate_annotation(session_id, index + 1, original)

    next_button.click(
        next_annotation,
        inputs=[annotation_session, annotation_index, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )

    def next_unlabeled_annotation(
        session_id: str, original: bool
    ) -> tuple[Any, ...]:
        if not session_id:
            raise gr.Error("请先载入 data 图片。")
        try:
            result = service.claim_next_annotation(session_id)
            outputs = list(_annotation_outputs(service, session_id, original=original))
            if not result["claimed"]:
                outputs[1] = f"没有可领取的未标注图片。{outputs[1]}"
            return tuple(outputs)
        except (OSError, ValueError, RuntimeError) as exc:
            return ([], f"切换未标注图片失败：{exc}", 1, [])

    next_unlabeled_button.click(
        next_unlabeled_annotation,
        inputs=[annotation_session, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )

    def _select_neighbour(
        session_id: str,
        indices: list[int],
        original: bool,
        event: gr.SelectData,
    ) -> tuple[Any, ...]:
        if not session_id:
            raise gr.Error("请先载入 data 图片。")
        try:
            absolute_index = _selected_gallery_index(indices, event.index)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return navigate_annotation(session_id, absolute_index + 1, original)

    annotation_gallery.select(
        _select_neighbour,
        inputs=[annotation_session, gallery_indices_state, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )
    annotation_index.submit(
        navigate_annotation,
        inputs=[annotation_session, annotation_index, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )
    original_view.change(
        lambda session, original: _annotation_outputs(service, session, original=original)
        if session
        else _no_session_annotation,
        inputs=[annotation_session, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )

    def label_image(
        session_id: str, label: str, original: bool = False
    ) -> tuple[Any, ...]:
        if not session_id:
            raise gr.Error("请先载入 data 图片。")
        result = service.save_label(session_id, label, advance=True)
        outputs = list(_annotation_outputs(service, session_id, original=original))
        if result["skipped"]:
            outputs[1] = f"该图片已标注，已跳过。{outputs[1]}"
        return tuple(outputs)

    quick_sharp.click(
        lambda session, original: label_image(session, "sharp", original),
        inputs=[annotation_session, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )
    quick_defocused.click(
        lambda session, original: label_image(
            session, "defocused", original
        ),
        inputs=[annotation_session, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
    )
