"""「数据集版本」标签页：导入已标注图片并管理数据集快照。"""

from __future__ import annotations

from typing import Any

import gradio as gr

from webui.data_root import DataRootPanel
from webui_service import WebUIService


def _file_paths(files: Any) -> list[str]:
    if files is None:
        return []
    values = files if isinstance(files, (list, tuple)) else [files]
    return [str(getattr(item, "name", item)) for item in values]


def _version_display(status: dict[str, Any]) -> tuple[list[tuple[str, int]], str]:
    versions = status["versions"]
    assert isinstance(versions, list)
    if not versions or not any(record["sample_count"] > 0 for record in versions):
        return [], "尚无有效版本，请先在“模型训练”页开始训练以创建基础版本。"
    active_version = int(status["active_version"])
    choices: list[tuple[str, int]] = []
    active_count = 0
    for record in versions:
        if not isinstance(record, dict):
            continue
        version = int(record["version"])
        count = int(record["sample_count"])
        label = f'v{version:04d} · {count} 张'
        training = record.get("training")
        if training:
            states = {"queued": "排队中", "running": "训练中", "completed": "训练完成", "failed": "训练失败"}
            label += f' · {states.get(training["status"], training["status"])}'
        if version == active_version:
            label += "（当前生效）"
            active_count = count
        choices.append((label, version))
    return (
        choices,
        f"当前生效版本：**v{active_version:04d}**，"
        f"共 **{active_count}** 张已标注图片。",
    )


def _delete_button_update(status: dict[str, Any]) -> gr.Button:
    can_delete = (
        len(status["versions"]) > 1
        and any(record["sample_count"] > 0 for record in status["versions"])
    )
    return gr.Button(
        value="删除所选版本" if can_delete else "无法删除",
        interactive=can_delete,
    )


def build_dataset_version_tab(
    service: WebUIService,
    data_root: DataRootPanel,
    blocks: gr.Blocks,
    tab: gr.Tab | None = None,
) -> None:
    gr.Markdown(
        "没有有效版本时，请先在“模型训练”页开始训练以创建 V0 基础版本。"
        "导入图片后会创建并训练新版本。"
        "选择版本即可切换生效版本，删除版本会移除对应快照和训练产物，共享图片保留。",
        elem_classes=["tab-hint"],
    )
    with gr.Row():
        version_select = gr.Dropdown(
            label="数据集版本",
            choices=[],
            value=None,
            interactive=False,
            scale=1,
        )
        with gr.Column(scale=0, min_width=120):
            with gr.Row():
                refresh_button = gr.Button(
                    "刷新列表",
                    variant="secondary",
                    size="md",
                    scale=1,
                    min_width=115,
                )
            with gr.Row():
                delete_button = gr.Button(
                    "无法删除",
                    variant="stop",
                    size="md",
                    scale=1,
                    min_width=115,
                    interactive=False,
                )
    version_status = gr.Markdown("打开此标签页时会自动加载数据集版本。")
    with gr.Row():
        sharp_files = gr.File(
            label="清晰（sharp）图片",
            file_count="multiple",
            file_types=["image"],
            type="filepath",
            interactive=False,
        )
        defocused_files = gr.File(
            label="不清晰（defocused）图片",
            file_count="multiple",
            file_types=["image"],
            type="filepath",
            interactive=False,
        )
    with gr.Row(equal_height=True):
        import_button = gr.Button(
            "导入并创建新版本",
            variant="primary",
            size="md",
            scale=0,
            min_width=180,
            interactive=False,
        )
    delete_confirmed = gr.Checkbox(value=False, visible=False)
    training_detail = gr.Code(
        label="所选版本训练状态和日志（刷新版本列表更新）",
        language="shell",
        lines=8,
    )

    def refresh_versions(root: str):
        try:
            status = service.dataset_version_status(root)
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(f"读取数据集版本失败：{exc}") from exc
        choices, message = _version_display(status)
        return (
            gr.Dropdown(
                choices=choices,
                value=status["active_version"] if choices else None,
                interactive=bool(choices),
            ),
            message,
            _delete_button_update(status),
            gr.Button(interactive=bool(choices)),
            gr.update(interactive=bool(choices)),
            gr.update(interactive=bool(choices)),
        )

    def import_dataset(root: str, sharp: Any, defocused: Any):
        files_by_label = {
            "sharp": _file_paths(sharp),
            "defocused": _file_paths(defocused),
        }
        try:
            status = service.import_labeled_dataset(root, files_by_label)
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(f"导入数据集失败：{exc}") from exc
        choices, message = _version_display(status)
        job = status["training_job"]
        if job["status"] == "failed":
            training_message = f'训练启动失败：{service.training_status(job["job_id"])["log"]}'
        else:
            training_message = {"queued": "训练已排队。", "running": "训练已启动。"}[
                job["status"]
            ]
        return (
            gr.Dropdown(choices=choices, value=status["active_version"]),
            f"导入成功。{training_message} 任务 ID：`{job['job_id']}`。{message}",
            None,
            None,
            _delete_button_update(status),
        )

    def activate_selected_version(
        root: str,
        version: int | float | None,
    ) -> tuple[Any, str, Any, str]:
        if version is None or isinstance(version, bool) or int(version) != version:
            raise gr.Error("请选择数据集版本。")
        try:
            status = service.activate_dataset_version(root, int(version))
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(f"切换数据集版本失败：{exc}") from exc
        choices, message = _version_display(status)
        return (
            gr.Dropdown(choices=choices, value=status["active_version"]),
            f"已切换版本。{message}",
            _delete_button_update(status),
            show_training(root, int(version)),
        )

    def delete_version(
        root: str,
        version: int | float | None,
        confirmed: bool,
    ) -> tuple[Any, str, str, Any, Any, Any, Any]:
        if version is None or isinstance(version, bool) or int(version) != version:
            raise gr.Error("请选择要删除的数据集版本。")
        try:
            current = service.dataset_version_status(root)
            if not confirmed:
                choices, message = _version_display(current)
                return (
                    gr.Dropdown(choices=choices, value=int(version)),
                    f"已取消删除。{message}",
                    "删除已取消。",
                    _delete_button_update(current),
                    gr.Button(interactive=bool(choices)),
                    gr.update(interactive=bool(choices)),
                    gr.update(interactive=bool(choices)),
                )
            if version == current["active_version"]:
                deleting_active = True
            else:
                deleting_active = False
            status = service.delete_dataset_version(root, int(version))
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(f"删除数据集版本失败：{exc}") from exc
        choices, message = _version_display(status)
        switched = (
            f"，并自动切换到最近可用版本 v{status['active_version']:04d}"
            if deleting_active
            else ""
        )
        return (
            gr.Dropdown(
                choices=choices,
                value=status["active_version"] if choices else None,
                interactive=bool(choices),
            ),
            f"已删除 v{int(version):04d} 及其训练产物{switched}。{message}",
            "请选择数据集版本。",
            _delete_button_update(status),
            gr.Button(interactive=bool(choices)),
            gr.update(interactive=bool(choices)),
            gr.update(interactive=bool(choices)),
        )

    def show_training(root: str, version: int | float | None) -> str:
        if version is None:
            return "请选择数据集版本。"
        try:
            status = service.dataset_version_status(root)
            record = next((item for item in status["versions"] if item["version"] == version), None)
            if record is None:
                return "数据集版本不存在。"
            job = record.get("training")
            if not job:
                return "该版本在当前服务进程中没有训练任务。"
            details = service.training_status(job["job_id"])
            return (
                f'任务 {job["job_id"]}：{details["status"]}，'
                f'返回码：{details["return_code"]}\n{details["log"]}'
            )
        except (OSError, ValueError, RuntimeError) as exc:
            raise gr.Error(f"读取训练状态失败：{exc}") from exc

    refresh_button.click(
        refresh_versions,
        inputs=data_root.root,
        outputs=[version_select, version_status, delete_button, import_button, sharp_files, defocused_files],
        api_name=False,
    )
    import_button.click(
        import_dataset,
        inputs=[
            data_root.root,
            sharp_files,
            defocused_files,
        ],
        api_name=False,
        outputs=[
            version_select,
            version_status,
            sharp_files,
            defocused_files,
            delete_button,
        ],
    )
    version_select.input(
        activate_selected_version,
        inputs=[data_root.root, version_select],
        outputs=[version_select, version_status, delete_button, training_detail],
        api_name=False,
    )
    delete_button.click(
        delete_version,
        inputs=[data_root.root, version_select, delete_confirmed],
        outputs=[version_select, version_status, training_detail, delete_button, import_button, sharp_files, defocused_files],
        api_name=False,
        js=(
            "(root, version, _confirmed) => { "
            "if (version === null || version === undefined) "
            "return [root, version, false]; "
            "const confirmed = window.confirm("
            "`确定永久删除数据集版本 v${String(version).padStart(4, '0')} "
            "及其训练产物吗？如果它是当前版本，将自动切换到最近可用版本。"
            "共享图片不会删除。此操作不可撤销。`); "
            "return [root, version, confirmed]; }"
        ),
    )
    refresh_button.click(
        show_training, inputs=[data_root.root, version_select], outputs=training_detail,
        api_name=False,
    )
    blocks.load(
        refresh_versions,
        inputs=data_root.root,
        outputs=[version_select, version_status, delete_button, import_button, sharp_files, defocused_files],
        api_name=False,
    )
    if tab is not None:
        tab.select(
            refresh_versions,
            inputs=data_root.root,
            outputs=[version_select, version_status, delete_button, import_button, sharp_files, defocused_files],
            api_name=False,
        )
