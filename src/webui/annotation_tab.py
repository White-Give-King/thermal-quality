"""「图片标注」标签页：缩略图导航与快捷标注。"""

from __future__ import annotations

from typing import Any

import gradio as gr

from webui.data_root import DataRootPanel
from webui_service import WebUIService

_no_session_annotation = ([], "", "请先载入图片。", 1, [])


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
        raise ValueError("缩略图位置已失效，请刷新后重试。")
    return indices[position]


def _annotation_outputs(
    service: WebUIService, session_id: str, *, original: bool = False,
    rendered: dict[str, Any] | None = None,
) -> tuple[Any, ...]:
    session = service.get_annotation_session(session_id)
    if rendered is not None and not original and not rendered.get("preview_errors"):
        result = service.render_annotation(
            session, original=False, previous=rendered, current_only=True
        )
    else:
        result = service.render_annotation(session, original=original, current_only=True)
    preview_errors = result.get("preview_errors", [])
    preview_warning = (
        f' | 缩略图预览失败：{", ".join(preview_errors)}'
        if preview_errors
        else ""
    )
    gallery_indices = result["gallery_indices"]
    current_label = {
        "sharp": "清晰",
        "defocused": "不清晰",
    }.get(result["label"], result["label"] or "未标注")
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
        result["filename"],
        (
            f'**第 {result["index"] + 1} / {result["total"]} 张**'
            f' · 已标注 **{result["labeled_count"]} 张**'
            f' · 当前标签：**{current_label}**'
            f'{preview_warning}'
        ),
        result["index"] + 1,
        gallery_indices,
    )


def build_annotation_tab(
    service: WebUIService, data_root: DataRootPanel, blocks: gr.Blocks
) -> None:
    gr.Markdown(
        "图片会自动载入。点击缩略图查看大图，选择“清晰”或“不清晰”即可保存（可修改已有标签）并切换下一张；"
        "也可按 ← / → 切换上一张或下一张，按 ↑ 标注清晰，按 ↓ 标注不清晰。"
        "系统会尝试识别黑边和温度色标，未识别时按整图标注。"
        "开启原图可查看原图及热区框。"
        "标注结果和热区裁剪图保存在 `data/images/`。",
        elem_classes=["tab-hint"],
    )
    annotation_session = gr.State("")
    gallery_indices_state = gr.State([])
    original_view = gr.State(False)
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
    with gr.Row(elem_classes=["annotation-status-row"]):
        annotation_filename = gr.Markdown(
            elem_id="annotation-filename",
            elem_classes=["status-text"],
            min_width=0,
        )
        annotation_counter = gr.Markdown(
            "正在载入图片…",
            elem_id="annotation-counter",
            elem_classes=["status-text"],
            min_width=0,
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
            label="图片序号",
            value=1,
            precision=0,
            show_label=False,
            placeholder="图片序号",
            container=False,
            scale=0,
            min_width=80,
            elem_id="annotation-index",
        )
        next_button = gr.Button(
            "下一张 →",
            size="lg",
            scale=0,
            min_width=110,
            interactive=False,
            elem_id="btn-next",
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
        original_view_button = gr.Button(
            "原图：关",
            size="lg",
            scale=0,
            min_width=110,
        )
    annotation_view_outputs = [
        annotation_gallery,
        annotation_filename,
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
                "",
                *_annotation_outputs(service, result["session_id"], original=original),
                *_annotation_buttons_update(True),
            )
        except (OSError, ValueError, RuntimeError) as exc:
            return (
                "",
                f"载入失败：{exc}",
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
        session_id: str, index: float, original: bool = False,
    ) -> tuple[Any, ...]:
        if not session_id:
            return _no_session_annotation
        try:
            result = service.navigate(session_id, int(index) - 1, current_only=True)
            return _annotation_outputs(
                service,
                session_id,
                original=original,
                rendered=result,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            return ([], "", f"跳转失败：{exc}", index, [])

    previous_button.click(
        lambda session, index, original: navigate_annotation(
            session, max(1, index - 1), original
        ),
        inputs=[
            annotation_session,
            annotation_index,
            original_view,
        ],
        outputs=annotation_view_outputs,
        api_name=False,
        show_progress="hidden",
    )

    def next_annotation(session_id: str, index: float, original: bool) -> tuple[Any, ...]:
        if not session_id:
            return _no_session_annotation
        return navigate_annotation(session_id, index + 1, original)

    next_button.click(
        next_annotation,
        inputs=[
            annotation_session,
            annotation_index,
            original_view,
        ],
        outputs=annotation_view_outputs,
        api_name=False,
        show_progress="hidden",
    )

    def next_unlabeled_annotation(session_id: str, original: bool) -> tuple[Any, ...]:
        if not session_id:
            raise gr.Error("请先载入图片。")
        try:
            result = service.claim_next_annotation(session_id)
            outputs = list(
                _annotation_outputs(
                    service,
                    session_id,
                    original=original,
                    rendered=result,
                )
            )
            if not result["claimed"]:
                outputs[2] = f"当前没有可领取的未标注图片。{outputs[2]}"
            return tuple(outputs)
        except (OSError, ValueError, RuntimeError) as exc:
            return ([], "", f"切换失败：{exc}", 1, [])

    next_unlabeled_button.click(
        next_unlabeled_annotation,
        inputs=[annotation_session, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
        show_progress="hidden",
    )

    def _select_neighbour(
        session_id: str,
        indices: list[int],
        original: bool,
        event: gr.SelectData,
    ) -> tuple[Any, ...]:
        if not session_id:
            raise gr.Error("请先载入图片。")
        try:
            absolute_index = _selected_gallery_index(indices, event.index)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return navigate_annotation(session_id, absolute_index + 1, original)

    annotation_gallery.select(
        _select_neighbour,
        inputs=[
            annotation_session,
            gallery_indices_state,
            original_view,
        ],
        outputs=annotation_view_outputs,
        api_name=False,
        show_progress="hidden",
    ).then(
        lambda: None,
        inputs=None,
        outputs=None,
        js="() => window.finishAnnotationThumbnailNavigation()",
        api_name=False,
        queue=False,
        show_progress="hidden",
    )
    annotation_index.submit(
        navigate_annotation,
        inputs=[
            annotation_session,
            annotation_index,
            original_view,
        ],
        outputs=annotation_view_outputs,
        api_name=False,
        show_progress="hidden",
    )
    def toggle_original_view(session_id: str, original: bool) -> tuple[Any, ...]:
        original = not original
        view = (
            _annotation_outputs(
                service,
                session_id,
                original=original,
            )
            if session_id
            else _no_session_annotation
        )
        return (
            original,
            gr.update(
                value="原图：开" if original else "原图：关",
                variant="primary" if original else "secondary",
            ),
            *view,
        )

    original_view_button.click(
        toggle_original_view,
        inputs=[annotation_session, original_view],
        outputs=[original_view, original_view_button, *annotation_view_outputs],
        api_name=False,
        show_progress="hidden",
    )

    def label_image(
        session_id: str, label: str, original: bool = False
    ) -> tuple[Any, ...]:
        if not session_id:
            raise gr.Error("请先载入图片。")
        try:
            result = service.save_label(
                session_id,
                label,
                advance=True,
                overwrite=True,
            )
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        outputs = list(
            _annotation_outputs(
                service,
                session_id,
                original=original,
                rendered=result,
            )
        )
        if result["skipped"]:
            outputs[2] = f"该图片已标注，已跳过。{outputs[2]}"
        return tuple(outputs)

    quick_sharp.click(
        lambda session, original: label_image(
            session, "sharp", original
        ),
        inputs=[annotation_session, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
        show_progress="hidden",
    )
    quick_defocused.click(
        lambda session, original: label_image(
            session, "defocused", original
        ),
        inputs=[annotation_session, original_view],
        outputs=annotation_view_outputs,
        api_name=False,
        show_progress="hidden",
    )
