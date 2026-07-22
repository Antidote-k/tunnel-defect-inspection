# 隧道内环境监测系统 · Tunnel Defect Inspection

> 中国铁建十一局「挑战杯·揭榜挂帅」赛道（CS-202613）参赛作品
> 地铁隧道病害智能巡检系统 · TDDNet + TLCNet Web

本仓库包含一套面向地铁隧道表观病害（裂缝、剥落、渗水等）智能巡检的 Web 应用，
后端基于自研 **TDDNet**（两阶段缺陷检测）与 **TLCNet**（隧道环境分类/定位）模型，
前端提供实时摄像头视频流、检测结果叠绘与异常告警。

---

## ✨ 功能特性

- **实时视频流**：Flask + OpenCV MJPEG 推流，捕获与检测分离的双线程架构。
- **黑屏/异常帧防护**（关键修复）：对均匀黑屏、纯噪声、极端像素帧做画质校验，
  异常帧直接拒绝送入检测器并叠加红色告警，从根本上杜绝「全黑画面却检出 328 处病害」式的幻觉。
- **检测鲁棒性**：anchor-free 解码 + stride 修正、贪心 NMS、动态置信度阈值、
  最大检测数上限（300）、最小框尺寸过滤，抑制误检与离群框。
- **可配置端口**：优先读取 `--port` 参数，其次环境变量 `PORT`，默认 `5000`（部署默认 `8080`）。
- **训练后端**：内置 `train.py` / `pipeline.py` / `dataset.py`，支持本地训练与权重持久化。

## 📁 项目结构

```
.
├── webapp/                 # Flask Web 应用
│   ├── app.py              # 主服务（摄像头流 + 检测 + 画质校验）
│   ├── static/             # 前端 CSS/JS
│   ├── templates/          # 页面模板
│   └── uploads/            # 用户临时上传（已 gitignore）
├── models/                 # TDDNet / TLCNet 网络定义
├── detect.py / pipeline.py / dataset.py / train.py
├── Dockerfile / Procfile   # 容器与 PaaS 部署
├── .devcontainer/          # GitHub Codespaces 配置
└── requirements.txt
```

> ⚠️ **模型权重与数据集不在仓库内**（体积大，已 gitignore）：
> `weights-TDDNet/`、`weights-TLCNet/`、`outputs/`、数据集 `病害训练集+正常状态/`。
> 本地运行请保留你已有的权重目录；Codespaces 部署可通过 `WEIGHTS_URL` 环境变量自动拉取权重包。

> 🔒 **`项目书.docx`（竞赛申报书）未纳入本公开仓库**，仅保留在本地工作区，以防泄露团队/学校信息。

## 🚀 本地运行

```bash
# 1. 创建隔离环境
python -m venv .venv
.venv\Scripts\activate        # Windows
#   source .venv/bin/activate # Linux/macOS

# 2. 安装依赖（torch 使用 CPU 版以减小体积）
pip install -r requirements.txt
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2,<2.6"

# 3. 启动（默认端口 5000；可用 PORT 或 --port 覆盖）
set PORT=8080                 # Windows
python webapp/app.py --port 8080
# 浏览器打开 http://localhost:8080
```

摄像头异常时，页面会显示「摄像头画面异常：<原因> / 已暂停检测，请检查摄像头或更换视频源」。

## ☁️ 部署

### GitHub Codespaces（GitHub 原生，推荐）
仓库已包含 `.devcontainer/`。`Code → Create codespace on master` 即可获得可运行环境，
端口 8080 已设为公开（Public）。可选：在 Codespace 设置中配置 `WEIGHTS_URL` 以自动下载权重。

### 容器 / PaaS（Render · Railway · Fly.io）
使用根目录 `Dockerfile` 与 `Procfile`，监听 `PORT`（默认 8080）：

```bash
docker build -t tunnel-defect-inspection .
docker run -e PORT=8080 -p 8080:8080 tunnel-defect-inspection
```

> 注意：GitHub Pages **不能**运行 Flask 这类长驻进程服务；请使用 Codespaces 或上述容器平台。

## 🧪 画质校验说明

`app.py` 中的 `_is_valid_frame()` 在送入检测器前做三道关卡：

| 检查 | 阈值 | 说明 |
|------|------|------|
| 最小尺寸 | `min_size=100` | 帧过小直接丢弃 |
| 像素标准差 | `min_std=3.0` | 均匀黑屏/纯色帧（std 趋近 0）被拒 |
| 极端像素占比 | `max_extreme_ratio=0.95` | 损坏/过曝帧（>95% 像素为 0 或 255）被拒 |

未通过校验的帧会叠加告警叠层并清空检测结果，确保「无画面不谎报」。

## 📄 许可证

本项目用于「挑战杯·揭榜挂帅」竞赛提交与演示，权重与训练数据归参赛团队所有。
