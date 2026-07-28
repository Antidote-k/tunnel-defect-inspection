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

### 一键安装权重（Web UI）

部署后无需 SSH，直接在浏览器把权重喂给模型即可生效。两种方式：

#### 方式 A：直接上传（适合小包 / 本地直连）

1. 点击右上角 **📦 上传权重** 按钮。
2. 选择一个 ZIP，其顶层（或任意子目录）需包含：
   ```
   weights-TDDNet/best_epoch_weights.pth
   weights-TLCNet/TLCNet_onefold_final.pt
   ```
3. 后端会自动校验结构、解压到正确位置，并**重启服务**以加载模型（约 2 秒）。
4. 重启后侧边栏的 `TDDNet 检测` / `TLCNet 分类` 状态点会变绿（就绪）。

#### 方式 B：从链接下载（适合 Codespaces / 跨网）

> Codespaces 端口转发的反向代理对浏览器大文件上传（>100MB）有隐式限制，会把 293MB 的 zip 拒掉。
> 这种情况下，把 zip 放到任何直链可访问的位置（**GitHub Release** 最方便，2GB/文件 免费），
> 让**服务器**自己拉，能彻底绕开代理层。

1. 打开仓库的 `Releases → Draft a new release` 页。
2. 上传标签（如 `v1.0-weights`），把 `weights-bundle.zip` 拖到 Attach binaries 区，点 **Publish release**。
3. 在发布页面右键 **Assets** 下的 `weights-bundle.zip` → 复制链接，形如：
   ```
   https://github.com/Antidote-k/tunnel-defect-inspection/releases/download/v1.0-weights/weights-bundle.zip
   ```
4. 回到 Web UI，点右上角 **🌐 从链接下载**，粘贴 URL → **下载并安装**。
5. 服务器会用 `urllib` 流式下载（避免 OOM），1–3 分钟后自动解压并重启加载模型。

对应接口：
- `POST /api/upload_weights`  字段名 `file`，multipart/form-data，仅 ZIP，2 GB
- `POST /api/download_weights`  JSON body `{ "url": "..." }`，流式下载，2 GB / 10 min 上限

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

### GitHub Codespaces（GitHub 原生，一键部署 ✅）

仓库已包含完整 `.devcontainer/` 配置，**真正的一键部署**：

1. 仓库页面点 `Code → Create codespace on master`。
2. 等待构建（自动安装依赖 + PyTorch CPU 版，约 1–2 分钟）。
3. 构建完成后 **服务自动启动**（`postStartCommand` 已拉起 Web 服务，监听 8080），
   端口 8080 已设为 **公开（Public）**，点端口面板的 "Open in browser" 即可访问。

> 权重不在仓库内（`weights-TDDNet/`、`weights-TLCNet/` 已 gitignore）。因此**全新 Codespace
> 默认只启动服务与 UI，检测接口会返回「权重未加载」提示，服务不会崩溃**。
> 要让检测真正可用，二选一：
> - **（推荐）设置 Codespace 密钥 `WEIGHTS_URL`**：值为一个 zip 包直链，包内根目录含
>   `weights-TDDNet/best_epoch_weights.pth` 与 `weights-TLCNet/TLCNet_onefold_final.pt`。
>   重建 Codespace 时 `post-create.sh` 会自动下载并解压，检测开箱即用。
> - 或把权重目录手动上传/拷贝进 Codespace 的 `weights-TDDNet/`、`weights-TLCNet/`，重启服务。
>
> 注意：云端 Codespace **没有摄像头**，实时摄像头流无法使用；但「上传图片/视频检测」在
> 权重就位后可正常工作。本地运行时摄像头功能正常。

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
