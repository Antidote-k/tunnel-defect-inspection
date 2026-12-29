# 地铁隧道病害智能巡检系统（完整工程与实验训练版）

[![License: AGPL-3.0](https://img.shields.io/badge/License-AGPL%203.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%7E3.13-blue)](https://www.python.org/)

面向地铁隧道表观病害的 Flask Web 巡检系统。本仓库是项目的**完整工程版**，保留图像/视频/摄像头推理、数据集检查、Web 权重安装、Docker/Codespaces 配置以及 TDDNet/TLCNet 训练实验代码。

如需给非技术用户直接部署演示，请使用配套仓库 **[tunnel-defect-inference（轻量推理与演示版）](https://github.com/Antidote-k/tunnel-defect-inference)**：不带训练界面，Release 提供包含权重的一键解压便携包。

> 背景：中铁十一局“挑战杯·揭榜挂帅”赛题 CS-202613 相关研发项目。本仓库公开源码与轻量 CV 推理权重；**训练数据集、竞赛《项目书》、软著申报材料与原始 TDDNet/TLCNet 权重不公开**。

## 1. 推理后端与目录结构

系统按可用权重自动选择后端：

1. **CV 推理后端（默认优先）**：ResNet18 二分类门判断整图病害概率，YOLOv8n 提供 8 类细分与定位框；分类门概率达到阈值、或 YOLO 最高框置信度 ≥ 0.50 时触发告警。若只有分类器触发而 YOLO 无高置信框，界面明确显示“整图告警提示”，不伪装成精确定位。
2. **OOD 画质闸门**：送入分类器前拦截过暗、过曝、无纹理均匀画面、随机噪点状输入。被拦截的帧返回 `invalid_frame=true`，前端显示“无效输入”，不混同于“正常无病害”。
3. **TDDNet / TLCNet 重建实验管线（回退）**：原始训练代码已缺失，仓库中的网络定义是依据 checkpoint `state_dict` 键与形状重建的近似实现。模型状态与实测局限见第 5 节。

8 个细分病害类别及顺序已与 `yolov8n_defect.pt` 内嵌的 `model.names` 核对一致：

`0 扣件松动歪斜`、`1 扣件断裂`、`2 扣件缺失`、`3 异物入侵`、`4 管线支架松脱`、`5 管片破损掉块`、`6 裂缝`、`7 渗漏水`。

```text
.
├── cv_detector/                 # CV 推理后端（代码与阈值配置；权重由 Release 提供）
│   ├── detector.py
│   ├── classifier_config.json
│   └── weights/                 # gitignore；由下载脚本或 Release 便携包提供
├── models/                      # TDDNet / TLCNet 重建网络定义
├── webapp/                      # Flask 后端、前端模板与静态资源
├── scripts/
│   └── download_cv_weights.py   # 从 Release 安全下载并安装 CV 权重
├── tests/test_repo.py           # 画质闸门、ZIP/SSRF 防护与接口单元测试
├── train.py / detect.py         # TDDNet 命令行微调与检测实验脚本
├── pipeline.py / dataset.py     # 数据加载与实验管线
├── docs/                        # 模型核查、评估口径与安全说明
├── Dockerfile / Procfile        # 容器与 PaaS 部署
└── .devcontainer/               # Codespaces 配置（默认私有端口，自动安装 CV 权重）
```

## 2. 快速运行

### 方式 A：Windows 一键脚本

安装 Python 3.10~3.13（64 位），安装时勾选 **Add python.exe to PATH**。在项目根目录依次双击或在终端运行：

```bat
setup_env.bat
run_webapp.bat
```

`setup_env.bat` 会创建 `venv`、安装 CPU 版 PyTorch 与依赖，并自动下载约 48 MB 的 CV 权重。启动后浏览器访问 `http://127.0.0.1:8080`。

默认只监听本机回环地址 `127.0.0.1`。如需可信局域网访问，先执行 `set HOST=0.0.0.0` 再启动。

### 方式 B：命令行 / Linux

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

# CPU 机器建议先装 CPU 轮子，避免拉取大型 CUDA 依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 从本仓库 Release v1.1.0 下载 cv-weights.zip 并解压到正确位置
python scripts/download_cv_weights.py

python webapp/app.py --host 127.0.0.1 --port 8080
```

脚本内 `DEFAULT_URL` 指向本仓库 Release 的权重 ZIP，也可以用 `--url` 临时覆盖。

### 方式 C：Web 界面上传或从 URL 下载权重

右上角 **上传权重** / **从链接下载** 支持两类 ZIP：

- **CV 权重包**（约 48 MB）：包含 `cv_detector/weights/classifier_best.pt` 与 `cv_detector/classifier_config.json`（可附 `yolov8n_defect.pt`）。可直接使用 Release 中的 `cv-weights.zip`。
- **TDDNet/TLCNet 权重包**：同时包含 `weights-TDDNet/best_epoch_weights.pth` 与 `weights-TLCNet/TLCNet_onefold_final.pt`。本仓库不公开分发该权重包。

安装接口只复制白名单内的权重和配置文件，不解压覆盖任何 `.py` 代码，完成后服务自动重启加载。

### 方式 D：Codespaces / Docker

- **Codespaces**：`Code → Create codespace on master`。构建脚本会安装依赖并自动拉取 CV 权重，随后启动 8080 端口。端口默认设为 **private**，由本人 GitHub 账号经 Codespaces 端口转发访问。云端容器没有你的本地摄像头，请使用图片/视频上传。
- **Docker**：

  ```bash
  docker build -t tunnel-defect-inspection .
  docker run --rm -p 8080:8080 tunnel-defect-inspection
  ```

  Dockerfile 构建阶段默认从 Release 下载 CV 权重；离线或内网构建可传入 `--build-arg CV_WEIGHTS_URL=` 跳过下载，再在运行时挂载 `cv_detector/weights/`。

## 3. 界面预览

首页状态栏区分 CV 后端与可选的旧模型权重状态：

![系统首页与模型状态](docs/images/ui-overview.png)

无效帧被画质闸门拦截后的界面反馈（测试输入为纯黑合成图，不是数据集样本）：

![无效帧拦截界面](docs/images/ui-ood-guard.png)

## 4. 测试与接口摘要

运行单元测试（使用临时模拟权重文件，不要求已下载真实权重）：

```bash
python -m unittest discover -s tests -v
```

常用接口：

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/api/stats` | 返回 `cv_detector_loaded`、`tddnet_loaded`、`tlcnet_loaded` 等状态 |
| `POST` | `/api/detect/image` | 表单字段 `file`；返回标注图 base64、检测框、CV 概率、`invalid_frame` 字段 |
| `POST` | `/api/detect/video` | 上传视频并返回标注视频地址 |
| `POST` | `/api/camera/start` / `/api/camera/stop` | 启停摄像头流（本地摄像头或 OpenMV 流地址） |
| `POST` | `/api/upload_weights` | 上传权重 ZIP（无需公网下载） |
| `POST` | `/api/download_weights` | JSON `{"url": "..."}`，服务器拉取公网权重 ZIP |

## 5. 模型现状、核查指标与边界

**内部数据核查结果（2026-08-17 留存记录）**如下。数据集来自单一来源，共 134 张（74 张病害、60 张正常；内部 8:2 划分为训练 108 / 验证 26）：

| 指标 | 结果 | 口径说明 |
|---|---:|---|
| 病害检出率（召回） | 74 / 74（100%） | 8 类各自最小病害概率 0.353~0.750，均高于阈值 0.3118 |
| 正常图误报率 | 3 / 60（5.0%） | 3 张误报全部来自“设备”子目录；设备类正常子域误报率约 30% |
| 整体样本准确率 | 131 / 134（97.76%） | 同源 134 图全量逐张核查，不等于独立外部测试集准确率 |
| YOLOv8n 内部 mAP50 | 0.541（v1 为 0.449） | 120 epoch 训练版本，同一小样本数据集内部评估 |
| OOD 画质闸门（本次复测） | 4 / 4 合成异常输入拦截 | 纯黑、纯白、128 灰、随机噪点均 `invalid_frame=true`（2026-12-29） |

必须了解的限制：

- **不是外部泛化结论**：项目没有独立来源的外部测试集。阈值校准和内部核查来自同一批小样本数据，不能据此声称“零漏检、零误报”或跨隧道通用。融合策略是“宁可保守告警、优先少漏检”，这会把正常设备图片的误报保留下来。
- **画质闸门不是通用域外识别器**：它只检查亮度、标准差和降采样统计特征。本次冒烟测试中，一张有规则线条的**非隧道合成纹理图**通过了闸门，并得到 0.7505 的分类概率与整图告警。因此不能把“未标 invalid_frame”理解为“画面一定是隧道病害”。
- **TDDNet/TLCNet 是近似重建而非原模型源码**：2026-07-28 诊断中，重建 TDDNet 对输入尺度敏感、类别响应不稳定，74 张病害图与真值框平均 IoU≈0，病害/正常最大 objectness 分布重叠（中位数约 0.77 / 0.62）；`models/tlcnet.py` 的 forward 也绕过了原窗口注意力结构。因此本系统默认走 CV 推理后端。
- **训练脚本定位**：`train.py` 是 TDDNet 微调实验脚本，当前按训练损失保存 best checkpoint，`val_loss` 仍为占位、未实现 mAP 计算。旧管线真正可用的工程化训练需要原始网络定义与更大规模标注数据。

详细核查记录与可复现口径见 [`docs/模型与评估说明.md`](docs/模型与评估说明.md)。

## 6. 安全与开源边界

权重上传与 URL 下载接口没有登录鉴权，且会重启服务进程。请勿将本服务直接暴露到公网：

- 默认监听 `127.0.0.1`；Codespaces 端口默认 `private`。
- URL 下载仅接受解析到公网 IP 的 HTTP/HTTPS 地址，并逐跳检查重定向、拦截内网/本机/云元数据地址（SSRF 防护）。
- ZIP 解压检查路径穿越、符号链接和解压总量上限；只复制白名单权重/配置文件。

更多说明见 [`docs/安全与部署说明.md`](docs/安全与部署说明.md)。

## 7. 许可证与第三方说明

本项目源码以 [GNU Affero General Public License v3.0](./LICENSE)（AGPL-3.0）发布，原因包括 `cv_detector` 直接集成 Ultralytics YOLO（AGPL-3.0；商用闭源部署需向 Ultralytics 取得商业许可）。详情见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

- 源码按 AGPL-3.0 提供；若代码中包含第三方既有模块或衍生代码，其原权利人的许可优先适用。
- Release 中的 `classifier_best.pt` 与 `yolov8n_defect.pt` 供学习、研究和竞赛演示使用；用于商业项目或对外收费托管服务前，请自行确认训练数据与团队成果授权范围。
- 竞赛申报材料、学校/团队内部文档、原始数据集和未公开原始权重不在本仓库授权开源范围内。
