---
title: 红外热图清晰度与对焦质量
sdk: gradio
app_file: app.py
---
# 红外热图清晰度与对焦质量识别

本项目判断伪彩色热图整体是否清晰、相机对焦是否正常。**有效热目标的轮廓只是人工观察清晰度时的参考，不是模型分类目标**；软件不标注目标有无，不使用 YOLO 或目标框。

模型输入为配置指定的整块热成像区域，模型输出两类：

| 标签 | 含义 |
| --- | --- |
| `sharp` | 画面细节和可见轮廓清晰，对焦正常 |
| `defocused` | 画面不清晰、模糊或失焦 |
| `uncertain` | 模型判定置信度不足、模型不可用或输出异常；不用于训练 |

不能仅凭伪彩色颜色或温度值判断清晰度。若有效目标不明显，应结合图中其他可见边缘和细节判断；无法判断时暂不标注，不要因为“没有目标”就标成不清晰。

## 快速导航

- [环境与安装](#环境)
- [项目目录](#项目目录)
- [有效热区](#有效热区)
- [标注与数据集版本](#a7-标注)
- [训练](#训练)
- [推理](#推理)
- [评估](#评估)
- [测试](#测试)

## 环境

项目 Conda 环境使用 Python 3.14：

```powershell
conda env create -f environment.yml
conda activate thermal-quality
python -m pip install -e .
```

`environment.yml` 使用 PyTorch CUDA 13.4（`cu134`）版本。NVIDIA 驱动需兼容该版本；PyTorch 无需单独安装 CUDA Toolkit。

检查 CUDA：

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

训练脚本和 WebUI 默认启用预训练 MobileNetV3 权重，首次训练会尝试从网络下载；离线训练请使用 `--no-pretrained` 或取消 WebUI 中的预训练选项。

## 项目目录

```text
红外识别/
├── configs/       # 图像与热区配置
├── data/          # 唯一数据集目录（v1 基础数据、标注、版本快照和模型输出）
├── runs/          # 旧版模型输出目录，仍会被模型列表扫描
├── scripts/       # 推理、训练、评估和阈值校准
├── src/           # Python 源码模块直接位于此处，WebUI 界面代码在 webui/ 子目录
├── tests/         # 自动化测试
├── 数据集/        # 原始图片与设备元数据
└── archive/       # 已封存的旧标注和历史训练产物
```

需要重新标注时，先停止程序和训练任务，将整个 `data/` 备份到 `archive/` 下的独立文件夹，再新建 `data/` 并复制原图。`archive/` 不纳入 Git，也不会被用作当前数据集。

## 有效热区

有效热区完全由程序计算，不再提供固定坐标、居中固定尺寸或手动裁剪参数。每张图片会先检测黑边框中的有效热区；未找到时再识别竖向温度色标，并以主热区与色标之间的中线裁剪。两种自动检测都不适用时保留整图，保证任意尺寸输入都能处理。命令行推理、WebUI 推理、图片标注和数据集导入使用相同算法；`data/annotations.sqlite3` 只保存标注记录，`data/images/` 保存自动裁剪结果。

## A7 标注

A7 本地图片位于 `数据集/A7-10-19/`。运行 `gradio app.py -- --enable-annotation` 后，可在本机打开 `http://127.0.0.1:7860` 使用图片标注；默认启动不启用标注。WebUI 始终使用项目的 `data/` 作为唯一数据集目录；首次训练时将已有标注保存为基础数据集版本，之后通过“数据集版本”页导入的图片生成后续版本。标注页载入 `data/` 下识别到的原始图片目录。

```text
数据集/
├── A7-10-19/
│   ├── frame001.png
│   └── ...
└── CameraB/
    ├── frame001.png
    └── ...
```

打开图片标注页时会自动载入 `data/` 中的原始图。多个浏览器连接同一个服务时共享未标注队列，同一张图不会同时分配给多个页面；领取任务闲置 30 分钟后会自动释放。标注标签和裁剪图先保存在 `data/`。数据集版本页导入新图片时会将新增标注并入新版本；版本快照和图片资产位于 `data/dataset_versions/`。

提交新版本后会使用训练默认参数自动训练，模型分别保存在 `data/runs/dataset-vNNNN/`，模型列表显示对应的数据集版本。训练任务在当前 WebUI 服务内串行执行：已有任务时新版本按提交顺序排队，手动训练在队列非空时不能启动。版本页刷新可查看任务状态，导入结果包含任务 ID，可通过 `training_status` API 查询日志；训练失败不会阻止后续任务。队列和任务状态保存在服务进程内，重启服务会丢失待执行任务；已创建的数据集版本仍可在回档后手动训练。请勿同时启动多个 WebUI 服务或外部训练脚本，否则它们不受此队列约束。

局域网访问目前不带登录认证，请仅在可信网络中开放，并确保主机防火墙只允许可信设备访问 WebUI 端口。

点击两个类别按钮（清晰 / 不清晰）会保存当前图并切换到相邻下一张，已标注图片也可以重新修改；“下一张未标注”可领取其他网页尚未分配的待标注图片。左右方向键切换相邻图片，上下方向键分别标注清晰和不清晰。多个页面修改已标注图片时，后保存的标签会覆盖先前结果，切图时会读取当前图片的最新标签。已标注总数在本页标注时更新，重新载入页面可同步其他页面的变动；外部修改原图路径或符号链接后也需重新载入页面。缩略图栏显示当前图及邻近最多 16 张，当前图居中，缩略图会随页面宽度缩放，点击可直接查看；序号框输入后回车也可跳转。标注时以有效目标的边缘是否清楚作为参考，不要判断“有没有目标”。JSON 里的设备 `mark` 字段不是清晰度真值，不会自动导入。

图片标注页仅保存和修改标注，不会创建数据集版本或自动排队训练。没有包含标注的版本时，请先在“模型训练”页设置参数并开始训练，将已有标注创建为 V0 基础版本。此之前“数据集版本”页不能导入、切换或删除版本，当前生效版本为空时也不能推理。已有有效版本后，可在“数据集版本”页导入图片并合并新增标注，依次创建 V1、V2 等版本；该操作会使用默认参数自动排队训练。

旧 `borderline` 标注不会自动转换：保留备份，先在标注页逐张重新标为清晰或不清晰，再通过“数据集版本”页导入图片创建新版本。旧三分类模型不能用于二分类，须重新训练；旧版本快照和备份不会自动修改。

此前 106 条 A7 “有/无有效目标”标注与当前任务不同，已移入 `archive/A7-target-presence-20261026/` 封存；原始 A7 图片没有改动。之前的训练结果亦不作为清晰度模型使用。请重新标注清晰度，不要把旧二分类标签转换或混入新训练集。

标注数据库中的 `image_annotations` 表包含裁剪图相对路径、类别标签、原图路径和标注时间。查看类别分布：

```powershell
python -c "from dataset import load_annotations; f=load_annotations(r'.\数据集\A7-10-19\annotations.sqlite3', image_root=r'.\data\A7-10-19'); print('samples=',len(f),'classes=',f.label.value_counts().to_dict())"
```

标注建议：覆盖不同设备、背景、距离、角度、目标大小和色标设置，收集两类代表性样本。用相机的对焦成功标志作参考记录即可，不能直接代替图像清晰度标签。没有代表性类别样本时不要训练或声称性能可靠。

## 训练

可选模型架构：`mobilenet_v3_small`、`mobilenet_v3_large`、`efficientnet_b0`、`resnet18`。训练脚本和 WebUI 默认采用预训练 `mobilenet_v3_large`、30 轮、batch 16、输入 224、学习率 `0.0001`；这是小数据集的推荐起点，不代表已通过超参数搜索验证为最优。预训练权重默认开启，首次训练需要网络；离线时可使用 `--no-pretrained`。权重会保存架构标识，推理和评估根据 checkpoint 自动加载对应网络。建议先用同一训练/验证划分比较，再以独立数据评估，不应仅凭模型名称推断准确率。

训练/验证/测试按类别对图片分层拆分（默认约 60%/20%/20%）。相互关联的图片可能被分到不同子集，因此评估结果可能受到数据泄漏影响；正式性能评估仍应使用独立设备或采集时段。

```powershell
python scripts/train_classifier.py `
  --database .\数据集\A7-10-19\annotations.sqlite3 `
  --image-root .\data\A7-10-19 `
  --output .\runs\A7-10-19 `
  --architecture mobilenet_v3_large `
  --device cuda `
  --epochs 30 `
  --batch-size 16 `
  --input-size 224 `
  --seed 42
```

以上参数与推荐默认值一致；如需离线训练，可添加 `--no-pretrained`。

训练输出 `best.pt`、`last.pt`、训练/验证/测试拆分数据库与训练配置。若类别不足或拆分无法分层，脚本会报错。正式性能评估应使用与训练样本独立的设备或采集时段，不能用测试集调阈值。

## 推理

### Gradio 网页界面（推理、标注、数据集版本与训练）

安装网页依赖后启动本地 Gradio 页面：

```powershell
python -m pip install -e ".[ui]"
gradio app.py
```

默认启动数据集版本和图片推理界面；图片标注和模型训练页面默认关闭。需要时使用 `gradio app.py -- --enable-annotation` 启用标注，或 `gradio app.py -- --enable-training` 启用手动模型训练；两个参数可同时使用。也可运行 `python app.py --enable-annotation --enable-training`。自定义端口时加上 `--port 8080`；使用 `gradio app.py` 时，`--` 后的参数会传给应用脚本。旧的 `--inference-only` 参数已移除。

页面版本号读取已安装的项目元数据。修改项目版本后，需重新运行 `python -m pip install -e . --no-deps`，再重启 WebUI。

服务默认监听所有网络接口（`0.0.0.0`），本机可通过 `http://127.0.0.1:7860` 访问；同一网络中的其他设备也可能在防火墙允许时访问。服务没有登录认证，且界面/API 可启动训练进程并读取用户指定路径的文件。请限制防火墙访问，仅在可信网络中使用，不要直接暴露到公网。

打开 `http://127.0.0.1:7860`：

- **图片推理**：选择一张或多张图片后，图库先显示原图，不显示推理详情；推理完成后显示标注和分类结果。重新选择图片会清除上一次的结果。页面每次推理都会扫描 `data/` 和旧版 `runs/`，自动使用修改时间最新的 `best.pt` 权重；没有 `best.pt` 时提示先训练。设备自动选择：CUDA 可用时使用 CUDA，否则使用 CPU。页面显示所用模型、分类状态、各类别概率和原图热区预览。程序会自动检测黑边或竖向温度色标；均未识别时保留整图。多张图片会并发准备热区，并按最多 16 张一批运行模型推理。低于配置的置信度阈值时显示“无法确定”。坏图会单独显示错误，不会被当作模型结果。
- **图片标注**（需要 `--enable-annotation`）：载入固定的 `data/` 数据集目录，浏览原始图片并标注两类。标注结果写入 `data/annotations.sqlite3`。图片按需读取，多个页面共享未标注队列。
- **数据集版本**：首次训练创建基础版本后，可分别上传清晰、不清晰类别图片。每次提交按自动 ROI 算法裁剪图片、合并新增标注并创建新版本。版本快照和共享图片保存在 `data/dataset_versions/`。回档仅切换当前生效版本；删除版本时会弹出确认提示，删除当前生效版本时自动切换到其余版本中版本号最近且文件可用的版本。删除同时清除对应的 `data/runs/dataset-vNNNN/` 训练产物；训练中、排队中或仅剩的可用版本不可删除。删除版本不会清除共享图片资产，版本号也不会复用。
- **模型训练**（需要 `--enable-training`）：首次训练将已有标注创建为基础版本并使用页面设置的参数；之后读取 `data/` 当前生效版本，模型输出到 `data/runs/dataset-vNNNN/`。可选择模型架构（MobileNetV3-Small/Large、EfficientNet-B0、ResNet18）、epoch、batch size、输入尺寸、学习率和设备。训练以本机后台任务运行，可查看状态和日志；回档数据集不会自动切换推理模型。已有有效版本时，即使未启用此页面，提交新数据集版本仍会自动排队训练。
- WebUI 标注数据库和模型均保存在 `data/` 下；训练数据来自当前生效的数据集版本。数据库必须包含两类足够样本；否则训练脚本会给出失败日志。
- “下载预训练权重”默认开启，首次下载需要网络；取消勾选则从随机初始化开始。Gradio 界面单次只运行一个训练任务。

除页面内部同步事件外，Gradio API 文档还提供具名业务接口：`/upload_images`、`/predict_images`、`/list_models`；数据集版本的 `/dataset_version_status`、`/import_labeled_dataset`、`/activate_dataset_version`、`/delete_dataset_version`；以及查询自动训练任务的 `/training_status`。使用 `--enable-training` 时另外提供手动训练接口 `/start_training`。使用 `--enable-annotation` 时另外提供标注接口 `/start_annotation`、`/annotation_status`、`/navigate_annotation`、`/claim_next_unlabeled`、`/save_annotation`，标注接口通过会话 ID 关联操作，图片序号从 1 开始；导入接口按类别分别接收图片文件；训练启动接口返回任务 ID，再用状态接口轮询进度。`/delete_dataset_version` 删除当前生效版本时自动切换到最近可用版本；不允许删除仍在训练、排队的版本，并会同时删除对应训练产物。`/predict_images` 只接收图片列表，和页面一样自动选用修改时间最新的 `best.pt` 及可用设备。**接口变更**：此前传入 `model` 和 `device` 的调用方需要移除这两个参数；推理结果表和类别概率不再包含 `borderline`。

通过 `gradio_client` 从本机调用时，使用 `Client("http://127.0.0.1:7860")`，并按 API 文档中的示例传递参数和 `api_name`。命令行 `scripts/predict.py` 与训练脚本仍可独立使用。

`/upload_images` 接收非空图片文件列表并校验图片，返回服务端临时路径、文件名和大小；文件只保存在 Gradio 临时缓存，可能被清理，不会自动加入数据集或触发训练。示例：

```python
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860")
uploaded = client.predict(
    files=[handle_file(r"C:\path\to\image.jpg")],
    api_name="/upload_images",
)
print(uploaded)
```

进行推理或创建数据集版本时，可直接向对应接口上传原始图片，无需先调用 `/upload_images`。

`/import_labeled_dataset` 的 `dataset_root` 是服务端已存在的数据集目录绝对路径；两个文件列表依次对应清晰、不清晰，没有图片的类别传 `[]`。接口调用方须移除旧的 `borderline_files` 参数。例如：

```python
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860")
result = client.predict(
    dataset_root=r"C:\path\to\thermal-quality\data",
    sharp_files=[handle_file(r"C:\path\to\sharp.jpg")],
    defocused_files=[],
    api_name="/import_labeled_dataset",
)
print(result["active_version"], result["training_job"])
print(client.predict(job_id=result["training_job"]["job_id"], api_name="/training_status"))
```

接口按当前生效版本创建并启用新版本，合并已有标注并以默认参数自动排队训练。图片格式、大小限制、去重规则、返回字段和失败处理详见 API 页面；版本创建成功不代表训练成功，须通过 `/training_status` 检查。

### 命令行推理

```powershell
python scripts\predict.py `
  --input ".\数据集\A7-10-19" `
  --output ".\outputs\A7-10-19" `
  --model ".\runs\A7-10-19\best.pt" `
  --device cuda
```

每张图生成原图热区预览 `.annotated.jpg`、实际热区 `.thermal.png` 和结果 `.json`。JSON 的 `status` 为 `sharp`、`defocused` 或 `uncertain`，`probabilities` 保存两个类别各自的模型概率；结果不返回汇总分数。

目录推理会以最多 16 张图片为一批进行模型前向计算，并并发准备每张图的热区；批次大小有上限以控制内存和显存占用。

## 评估

准备好独立测试集数据库后运行：

```powershell
python scripts/evaluate.py `
  --database .\data\independent-test\annotations.sqlite3 `
  --image-root .\data\independent-test `
  --model .\runs\A7-10-19\best.pt `
  --device cuda `
  --output .\runs\A7-10-19\test-report.json
```

评估包含二分类混淆矩阵、各类 Precision/Recall/F1、Macro-F1、失焦漏检率、清晰图误拒率、复核比例和推理延迟。小样本和训练集指标不能证明现场可靠性。

只用训练数据中的验证集校准置信度阈值，不要用测试集调整阈值：

```powershell
python scripts/calibrate_thresholds.py `
  --database .\runs\A7-10-19\validation_split.sqlite3 `
  --model .\runs\A7-10-19\best.pt `
  --device cuda `
  --output .\runs\A7-10-19\threshold-calibration.json
```

脚本从验证集的 Macro-F1 选择推荐阈值，并报告各候选阈值的失焦漏检率、清晰图误拒率和复核比例。将该阈值写入配置前，应结合现场风险人工复核；校准结果不代表独立测试性能。

## 测试

```powershell
python -m pytest
```
