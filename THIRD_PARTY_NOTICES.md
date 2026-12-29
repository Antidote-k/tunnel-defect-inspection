# Third-Party Notices

本仓库包含或调用以下第三方开源组件。具体许可文本与权利声明以各项目官方发布为准。

| 组件 | 用途 | 许可证 / 说明 |
|---|---|---|
| Ultralytics YOLO (`ultralytics`, YOLOv8n 模型定义与推理代码) | 8 类病害定位 | AGPL-3.0（官方另提供商业许可；闭源或商业网络服务使用需遵循其许可条款） |
| PyTorch (`torch`, `torchvision`) | 张量计算、ResNet18 结构 | BSD-3-Clause（PyTorch 组件含各自第三方声明） |
| Flask / Werkzeug | Web 后端与 HTTP 服务 | BSD-3-Clause |
| NumPy / Pillow / PyYAML / TQDM / Requests | 数组、图像、配置与下载 | 各自开源许可证（BSD / MIT / Apache-2.0 等） |
| OpenCV (`cv2`) | 图像解码、叠绘、视频与摄像头流 | Apache-2.0（新版） |

## 模型架构与权重来源说明

- `cv_detector/detector.py` 中的 `ResNet18` 由 `torchvision.models.resnet18` 构建，最后分类头改为 `Dropout + Linear(512, 1)`。`classifier_best.pt` 与 `yolov8n_defect.pt` 为项目内部训练产物，训练数据未在本仓库公开。
- `models/tddnet.py`、`models/common.py`、`models/tlcnet.py` 是项目早期在原始训练代码缺失的情况下，根据所持有 checkpoint 的键名与张量形状重建的网络定义，属于近似 forward，并不等价于原始作者发布的模型源码。
- 本仓库代码按 AGPL-3.0 发布；其中若包含源自第三方项目的既有实现片段，仍受相应原许可证约束。
