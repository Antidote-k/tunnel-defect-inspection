/**
 * 地铁病害智能巡检系统 — Frontend Application
 *
 * Tabs: Image Detection | Camera | Video | Training
 */

// Authoritative 8-class order verified against yolov8n_defect.pt model.names.
const CLASS_NAMES = ['扣件松动歪斜', '扣件断裂', '扣件缺失', '异物入侵', '管线支架松脱', '管片破损掉块', '裂缝', '渗漏水'];
const DOMAIN_NAMES = ['土建', '设备', '轨道'];
const DOMAIN_COLORS = ['tag-tujian', 'tag-shebei', 'tag-guidao'];

// =============================================================
//  Tab Switching
// =============================================================

function switchTab(name) {
    document.querySelectorAll('.nav-item').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
    const navEl = document.querySelector(`.nav-item[data-tab="${name}"]`);
    if (navEl) navEl.classList.add('active');
    const panel = document.getElementById(`panel-${name}`);
    if (panel) panel.classList.add('active');

    const titles = {detect:'图片检测', camera:'实时摄像头', video:'视频分析', train:'模型训练'};
    document.getElementById('pageTitle').textContent = titles[name] || name;

    if (name === 'camera') stopCamera();
    if (name === 'train') { loadModelsList(); loadDatasets(); loadTrainRuns(); resizeLossCanvas(); }
}

// =============================================================
//  System Status
// =============================================================

async function refreshStatus() {
    try {
        const r = await fetch('/api/stats');
        const s = await r.json();
        const cvOk = !!s.cv_detector_loaded;
        const tddOk = !!s.tddnet_loaded;
        const tlcOk = !!s.tlcnet_loaded;
        const setDot = (dotId, textId, ok) => {
            const dot = document.getElementById(dotId);
            const txt = document.getElementById(textId);
            if (dot) dot.className = 'dot ' + (ok ? 'on' : 'off');
            if (txt) txt.textContent = ok ? '就绪' : '未加载';
        };
        setDot('dotCv', 'cvStatusText', cvOk);
        setDot('dotTddnet', 'tddStatusText', tddOk);
        setDot('dotTlcnet', 'tlcStatusText', tlcOk);
        const mainCard = document.getElementById('modelCardMain');
        const subCard = document.getElementById('modelCardSub');
        if (mainCard) mainCard.textContent = cvOk ? 'CV 双模型' : (tddOk ? 'TDDNet' : '未就绪');
        if (subCard) subCard.textContent = cvOk ? 'CV 优先' : (tddOk ? '回退管线' : '缺权重');
        const trainStatus = document.getElementById('trainStatus');
        if (trainStatus) {
            trainStatus.innerHTML = s.training_running ? '<span class="dot on"></span> 训练中' : '';
        }
    } catch(e) {}
}
refreshStatus();
setInterval(refreshStatus, 10000);

// =============================================================
//  Image Detection
// =============================================================

let pendingImageFile = null;

function uploadImage() {
    const input = document.getElementById('imageInput').files.length
        ? document.getElementById('imageInput')
        : document.getElementById('imageInput2');
    if (!input.files.length) return;
    pendingImageFile = input.files[0];

    const reader = new FileReader();
    reader.onload = function(e) {
        document.getElementById('imageUpload').innerHTML =
            `<img src="${e.target.result}" style="max-height:220px;border-radius:8px;box-shadow:var(--shadow-sm)">`;
        document.getElementById('imageUpload').classList.add('preview');
        document.getElementById('btnDetectImg').style.display = 'inline-flex';
    };
    reader.readAsDataURL(pendingImageFile);
}

// Also listen on the second input
document.getElementById('imageInput2').addEventListener('change', function() {
    if (!this.files.length) return;
    pendingImageFile = this.files[0];
    const reader = new FileReader();
    reader.onload = function(e) {
        document.getElementById('imageUpload').innerHTML =
            `<img src="${e.target.result}" style="max-height:220px;border-radius:8px;box-shadow:var(--shadow-sm)">`;
        document.getElementById('imageUpload').classList.add('preview');
        document.getElementById('btnDetectImg').style.display = 'inline-flex';
    };
    reader.readAsDataURL(pendingImageFile);
});

// Drag & drop for image zone
const imgZone = document.getElementById('imageUpload');
imgZone.addEventListener('dragover', e => {
    e.preventDefault();
    imgZone.style.borderColor = 'var(--accent)';
});
imgZone.addEventListener('dragleave', () => imgZone.style.borderColor = '');
imgZone.addEventListener('drop', function(e) {
    e.preventDefault();
    imgZone.style.borderColor = '';
    pendingImageFile = e.dataTransfer.files[0];
    if (!pendingImageFile || !pendingImageFile.type.startsWith('image/')) return;
    const reader = new FileReader();
    reader.onload = function(ev) {
        imgZone.innerHTML = `<img src="${ev.target.result}" style="max-height:220px;border-radius:8px;box-shadow:var(--shadow-sm)">`;
        imgZone.classList.add('preview');
        document.getElementById('btnDetectImg').style.display = 'inline-flex';
    };
    reader.readAsDataURL(pendingImageFile);
});

async function detectImage() {
    if (!pendingImageFile) return;

    const formData = new FormData();
    formData.append('file', pendingImageFile);

    document.getElementById('imageResult').style.display = 'none';
    document.getElementById('imageUpload').innerHTML =
        `<div class="loading"><div class="spinner"></div><p>检测中，请稍候...</p></div>`;
    document.getElementById('btnDetectImg').style.display = 'none';

    try {
        const r = await fetch('/api/detect/image', { method: 'POST', body: formData });
        const data = await r.json();
        if (data.error) { alert(data.error); resetImageUpload(); return; }

        const countEl = document.getElementById('detectStatCount');
        const previewEl = document.getElementById('imagePreview');
        const infoEl = document.getElementById('imageInfo');
        previewEl.innerHTML = `<img src="${data.image}" alt="检测结果">`;

        if (data.invalid_frame) {
            if (countEl) countEl.textContent = '无效帧';
            const reasonMap = {
                too_dark: '画面过暗', too_bright: '画面过曝或过亮',
                too_uniform: '画面均匀、缺乏有效纹理', noise_like: '画面呈随机噪点特征',
            };
            const reasonText = reasonMap[data.invalid_reason] || data.invalid_reason || '未通过画质检查';
            infoEl.innerHTML = `
                <h4 style="color:#dc2626">已拦截无效输入</h4>
                <div class="result-summary">
                    <div class="summary-box"><div class="num">无效帧</div><div class="label">${reasonText}</div></div>
                    <div class="summary-box"><div class="num">${data.size[0]}×${data.size[1]}</div><div class="label">图片尺寸</div></div>
                </div>
                <p style="font-size:13px;color:var(--text2);line-height:1.6;margin-top:12px">
                    该图像未通过 OOD 画质闸门，未送入分类器。此结果表示「无法对画面做有效判断」，不等同于「正常无病害」。
                </p>`;
        } else {
            const isCv = data.backend === 'cv_detector';
            if (countEl) countEl.textContent = data.has_disease === false ? '未见病害告警' : `${data.count} 项`;
            const secondBox = isCv
                ? `<div class="num">${((data.disease_prob || 0) * 100).toFixed(1)}%</div><div class="label">分类器病害概率</div>`
                : `<div class="num">${data.size[0]}×${data.size[1]}</div><div class="label">图片尺寸</div>`;
            infoEl.innerHTML = `
                <h4>检测结果概览</h4>
                <div class="result-summary">
                    <div class="summary-box"><div class="num">${data.count}</div><div class="label">告警/标注项</div></div>
                    <div class="summary-box">${secondBox}</div>
                </div>
                ${isCv && data.has_disease === false ? '<p style="font-size:13px;color:var(--text2);margin-top:12px">分类门与 YOLO 均未触发告警；无告警不等于排除所有病害。</p>' : ''}
                <h4 style="margin-top:16px">结果明细</h4>
                ${data.detections.length === 0 ? '<p style="font-size:13px;color:var(--text3)">无检测框输出</p>' : data.detections.map((d, i) => {
                    if (isCv) {
                        const label = d.label || CLASS_NAMES[d.class_id % 8] || '病害';
                        const unlocated = label.includes('未定位');
                        return `
                        <div class="detection-item">
                            <div class="label"><span>#${i+1} ${escapeHtml(label)}</span><span class="badge">${(d.confidence*100).toFixed(1)}%</span></div>
                            <div class="meta">
                                ${unlocated ? '整图告警提示（YOLO 未给出高置信定位框）' : `位置: [${d.x1.toFixed(0)}, ${d.y1.toFixed(0)}, ${d.x2.toFixed(0)}, ${d.y2.toFixed(0)}]`}
                            </div>
                        </div>`;
                    }
                    const domainIdx = d.class_id % 3;
                    return `
                    <div class="detection-item">
                        <div class="label"><span>#${i+1} TDDNet 候选区域</span><span class="badge">${(d.confidence*100).toFixed(1)}%</span></div>
                        <div class="meta">
                            <span class="domain-tag ${DOMAIN_COLORS[domainIdx]}">${DOMAIN_NAMES[domainIdx]}</span>
                            位置: [${d.x1.toFixed(0)}, ${d.y1.toFixed(0)}, ${d.x2.toFixed(0)}, ${d.y2.toFixed(0)}]
                            ${d.cls_pred !== undefined && d.cls_pred >= 0 ? `<br>TLCNet 实验输出类别索引: ${d.cls_pred} (${(d.cls_conf*100).toFixed(1)}%)` : ''}
                        </div>
                    </div>`;
                }).join('')}
            `;
        }
        document.getElementById('imageResult').style.display = 'grid';
    } catch(e) {
        alert('检测失败: ' + e.message);
    }
    resetImageUpload();
}

function resetImageUpload() {
    pendingImageFile = null;
    document.getElementById('imageUpload').innerHTML = `
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12"/>
        </svg>
        <p>点击上传图片，或拖拽文件到此处</p>
        <div class="hint">支持的格式：JPG · PNG · BMP</div>`;
    document.getElementById('imageUpload').classList.remove('preview');
    document.getElementById('btnDetectImg').style.display = 'none';
    document.getElementById('imageInput').value = '';
    document.getElementById('imageInput2').value = '';
}

// =============================================================
//  Camera Stream
// =============================================================

let cameraRunning = false;
let cameraInterval = null;

function onCameraSourceChange() {
    const sel = document.getElementById('cameraSource');
    document.getElementById('openmvUrlGroup').style.display = sel.value === 'openmv' ? 'flex' : 'none';
}

function setCameraError(msg) {
    const ph = document.getElementById('cameraPlaceholder');
    document.getElementById('cameraPlaceholderText').textContent = msg;
    ph.style.display = 'flex';
    ph.classList.add('error');
}

function clearCameraError() {
    const ph = document.getElementById('cameraPlaceholder');
    document.getElementById('cameraPlaceholderText').textContent = '摄像头未启动';
    ph.classList.remove('error');
}

async function startCamera() {
    clearCameraError();
    const sel = document.getElementById('cameraSource');
    let source = sel.value;
    if (source === 'openmv') {
        source = document.getElementById('openmvUrl').value.trim() || 'http://192.168.4.1:8080/?action=stream';
    }
    const detectInterval = parseInt(document.getElementById('cameraInterval').value) || 5;

    let data;
    try {
        const r = await fetch('/api/camera/start', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({source, detect_interval: detectInterval})
        });
        data = await r.json();
        if (!r.ok || data.error) {
            throw new Error(data.error || '启动失败');
        }
    } catch(e) {
        setCameraError('启动失败: ' + e.message);
        alert('无法启动摄像头: ' + e.message);
        return;
    }

    cameraRunning = true;
    document.getElementById('cameraPlaceholder').style.display = 'none';
    document.getElementById('cameraFeed').style.display = 'block';
    // Cache-bust the stream URL so the browser opens a fresh connection.
    document.getElementById('cameraFeed').src = '/api/camera/stream?_=' + Date.now();
    document.getElementById('cameraOverlay').style.display = 'flex';
    document.getElementById('btnCameraStart').style.display = 'none';
    document.getElementById('btnCameraStop').style.display = 'inline-flex';
    document.getElementById('cameraDets').style.display = 'block';

    cameraInterval = setInterval(updateCameraDets, 500);
}

async function stopCamera() {
    cameraRunning = false;
    if (cameraInterval) { clearInterval(cameraInterval); cameraInterval = null; }
    try { await fetch('/api/camera/stop', { method: 'POST' }); } catch(e) {}
    clearCameraError();
    document.getElementById('cameraPlaceholder').style.display = 'flex';
    document.getElementById('cameraFeed').style.display = 'none';
    document.getElementById('cameraFeed').src = '';
    document.getElementById('cameraOverlay').style.display = 'none';
    document.getElementById('btnCameraStart').style.display = 'inline-flex';
    document.getElementById('btnCameraStop').style.display = 'none';
    document.getElementById('cameraDets').style.display = 'none';
    document.getElementById('cameraFPS').textContent = 'FPS: --';
    document.getElementById('cameraStatCount').textContent = '未启动';
    document.getElementById('cameraStatFps').textContent = '--';
}

async function updateCameraDets() {
    if (!cameraRunning) return;
    try {
        const r = await fetch('/api/camera/detections');
        const data = await r.json();
        const dets = data.detections || [];
        const frameOk = data.frame_ok !== false;
        const badReason = data.bad_reason || '';

        document.getElementById('cameraDetCount').textContent = frameOk
            ? dets.length + ' 处病害'
            : '信号异常';
        document.getElementById('cameraStatCount').textContent = frameOk
            ? dets.length + ' 处'
            : '信号异常';

        if (!frameOk) {
            document.getElementById('cameraDetList').innerHTML =
                `<div class="empty-state" style="padding:20px">` +
                `<p style="color:#dc2626;font-size:13px">摄像头画面异常：${escapeHtml(badReason)}</p>` +
                `<p style="color:var(--text3);font-size:12px;margin-top:6px">已暂停检测，请检查摄像头或更换视频源</p>` +
                `</div>`;
        } else if (dets.length === 0) {
            document.getElementById('cameraDetList').innerHTML =
                '<div class="empty-state" style="padding:20px"><p style="color:var(--text3);font-size:13px">未检测到病害</p></div>';
        } else {
            document.getElementById('cameraDetList').innerHTML = dets.map((d,i) => {
                const label = d.label || DOMAIN_NAMES[d.class_id % 3] || '病害';
                return `
                <div class="detection-item">
                    <div class="label">#${i+1} ${escapeHtml(label)}</div>
                    <div class="meta">置信度: ${(d.confidence*100).toFixed(1)}%</div>
                </div>`;
            }).join('');
        }

        const fps = data.fps || 0;
        document.getElementById('cameraFPS').textContent = `FPS: ${fps.toFixed(1)}`;
        document.getElementById('cameraStatFps').textContent = fps.toFixed(1);
    } catch(e) {}
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// =============================================================
//  Video Analysis
// =============================================================

async function uploadVideo() {
    const file = document.getElementById('videoInput').files[0];
    if (!file) return;

    document.getElementById('videoProgress').style.display = 'block';
    document.getElementById('videoResult').style.display = 'none';
    document.getElementById('videoStatus').textContent = '上传中...';
    document.getElementById('videoBar').style.width = '10%';

    const formData = new FormData();
    formData.append('file', file);

    try {
        document.getElementById('videoStatus').textContent = '分析中（可能需要几分钟）...';
        document.getElementById('videoBar').style.width = '40%';
        const r = await fetch('/api/detect/video', { method: 'POST', body: formData });
        const data = await r.json();
        document.getElementById('videoBar').style.width = '100%';

        if (data.error) { alert(data.error); return; }

        document.getElementById('videoPlayer').src = data.video_url;
        document.getElementById('videoFrames').textContent = data.total_frames;
        document.getElementById('videoDets').textContent = data.total_detections;
        document.getElementById('videoSummary').textContent =
            `共处理 ${data.processed} 帧，检出 ${data.total_detections} 处病害，已生成带标注视频。`;
        document.getElementById('videoResult').style.display = 'block';
    } catch(e) {
        alert('视频分析失败: ' + e.message);
    } finally {
        setTimeout(() => { document.getElementById('videoProgress').style.display = 'none'; }, 800);
    }
}

// =============================================================
//  Training
// =============================================================

let trainInterval = null;
const lossCanvas = document.getElementById('lossCanvas');
const lossCtx = lossCanvas ? lossCanvas.getContext('2d') : null;

function resizeLossCanvas() {
    if (!lossCanvas) return;
    const rect = lossCanvas.parentElement.getBoundingClientRect();
    lossCanvas.width = rect.width - 32;
    lossCanvas.height = rect.height - 32;
}
window.addEventListener('resize', resizeLossCanvas);
resizeLossCanvas();

function drawLossChart(history) {
    if (!lossCtx || !history.length) return;
    const w = lossCanvas.width, h = lossCanvas.height;
    lossCtx.clearRect(0, 0, w, h);

    // Grid
    lossCtx.strokeStyle = 'rgba(100,110,140,0.15)';
    lossCtx.lineWidth = 1;
    for (let i = 1; i < 5; i++) {
        const y = h - (h / 5) * i;
        lossCtx.beginPath(); lossCtx.moveTo(0, y); lossCtx.lineTo(w, y); lossCtx.stroke();
    }

    if (history.length < 2) {
        lossCtx.fillStyle = 'var(--text3)';
        lossCtx.font = '13px sans-serif';
        lossCtx.textAlign = 'center';
        lossCtx.fillText('数据点不足，继续训练以查看曲线', w/2, h/2);
        return;
    }

    const losses = history.map(p => p.loss);
    const maxLoss = Math.max(...losses, 0.001);
    const minLoss = Math.min(...losses);
    const range = maxLoss - minLoss || 1;
    const pad = 20;
    const xStep = (w - pad*2) / Math.max(history.length - 1, 1);

    // Line
    lossCtx.strokeStyle = '#60a5fa';
    lossCtx.lineWidth = 2.5;
    lossCtx.beginPath();
    history.forEach((p, i) => {
        const x = pad + i * xStep;
        const y = h - pad - ((p.loss - minLoss) / range) * (h - pad*2);
        if (i === 0) lossCtx.moveTo(x, y); else lossCtx.lineTo(x, y);
    });
    lossCtx.stroke();

    // Gradient fill
    lossCtx.lineTo(pad + (history.length-1)*xStep, h);
    lossCtx.lineTo(pad, h);
    lossCtx.closePath();
    const grad = lossCtx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, 'rgba(96,165,250,0.25)');
    grad.addColorStop(1, 'rgba(96,165,250,0)');
    lossCtx.fillStyle = grad;
    lossCtx.fill();

    // Points
    lossCtx.fillStyle = '#93c5fd';
    history.forEach((p, i) => {
        const x = pad + i * xStep;
        const y = h - pad - ((p.loss - minLoss) / range) * (h - pad*2);
        lossCtx.beginPath();
        lossCtx.arc(x, y, 3, 0, Math.PI*2);
        lossCtx.fill();
    });
}

// --------------------------------------------------------------
// Dataset handling
// --------------------------------------------------------------

let availableDatasets = [];

async function loadDatasets() {
    try {
        const r = await fetch('/api/datasets');
        const data = await r.json();
        availableDatasets = data.datasets || [];
        const sel = document.getElementById('trainDataset');
        sel.innerHTML = '';
        if (availableDatasets.length === 0) {
            sel.innerHTML = '<option value="">无可用数据集</option>';
            return;
        }
        availableDatasets.forEach(d => {
            const opt = document.createElement('option');
            opt.value = d.path;
            opt.textContent = d.name + (d.is_default ? '（默认）' : '');
            if (d.is_default) opt.selected = true;
            sel.appendChild(opt);
        });
        inspectDataset();
    } catch(e) {
        document.getElementById('trainDataset').innerHTML = '<option value="">加载失败</option>';
    }
}

function onDatasetChange() {
    inspectDataset();
}

async function inspectDataset() {
    const path = document.getElementById('trainDataset').value;
    if (!path) return;
    const summaryDiv = document.getElementById('datasetSummary');
    summaryDiv.style.display = 'none';
    try {
        const r = await fetch('/api/dataset/inspect', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify({path})
        });
        const s = await r.json();
        if (s.error) {
            alert('数据集解析失败: ' + s.error);
            return;
        }
        document.getElementById('dsTotal').textContent = s.total_images;
        document.getElementById('dsTrain').textContent = s.train_count;
        document.getElementById('dsVal').textContent = s.val_count;
        document.getElementById('dsObjects').textContent = s.total_objects;
        document.getElementById('dsDisease').textContent = s.disease_images;
        document.getElementById('dsNormal').textContent = s.normal_images;
        document.getElementById('dsTrainPct').textContent = Math.round((1 - s.val_split) * 100) + '%';
        document.getElementById('dsValPct').textContent = Math.round(s.val_split * 100) + '%';

        // Class distribution
        const classContainer = document.getElementById('dsClassDist');
        const names = s.class_names || {};
        const entries = Object.entries(s.class_distribution).sort((a,b) => parseInt(a[0]) - parseInt(b[0]));
        if (entries.length === 0) {
            classContainer.innerHTML = '<p class="help-text">该数据集没有标注目标（可能全是正常图或标签缺失）。</p>';
        } else {
            classContainer.innerHTML = entries.map(([cls, count]) => {
                const nm = names[cls] || (names[parseInt(cls)]);
                return `<div class="class-dist-row"><span>类别 ${cls}${nm ? ' · ' + nm : ''}</span><strong>${count}</strong></div>`;
            }).join('');
        }

        // File table
        const tbody = document.querySelector('#dsFileTable tbody');
        tbody.innerHTML = s.preview.map(p => `
            <tr>
                <td title="${p.img_path}">${p.img_path}</td>
                <td>${p.label_path || '<span style="color:var(--text3)">无标签</span>'}</td>
                <td>${p.is_normal ? '<span class="badge-normal">正常</span>' : '<span class="badge-disease">病害</span>'}</td>
                <td>${p.object_count}</td>
                <td>${p.classes.length ? p.classes.join(', ') : '-'}</td>
            </tr>
        `).join('');

        summaryDiv.style.display = 'block';
    } catch(e) {
        alert('获取数据集信息失败: ' + e.message);
    }
}

async function uploadDataset() {
    const input = document.getElementById('datasetUploadInput');
    const file = input.files[0];
    if (!file) return;
    const name = document.getElementById('datasetUploadName').value.trim() || file.name.replace(/\.zip$/i, '');

    document.getElementById('datasetUploadProgress').style.display = 'block';
    document.getElementById('datasetUploadBar').style.width = '30%';
    document.getElementById('datasetUploadText').textContent = '上传并解压中...';

    const formData = new FormData();
    formData.append('file', file);
    formData.append('name', name);

    try {
        const r = await fetch('/api/dataset/upload', {method: 'POST', body: formData});
        const data = await r.json();
        document.getElementById('datasetUploadBar').style.width = '100%';
        if (data.error) {
            document.getElementById('datasetUploadText').textContent = '上传失败: ' + data.error;
            alert(data.error);
            return;
        }
        document.getElementById('datasetUploadText').textContent = '上传成功: ' + data.total_images + ' 张图片';
        await loadDatasets();
        // Select the newly uploaded dataset
        const sel = document.getElementById('trainDataset');
        for (let i = 0; i < sel.options.length; i++) {
            if (sel.options[i].value === data.path) {
                sel.selectedIndex = i;
                break;
            }
        }
        inspectDataset();
    } catch(e) {
        document.getElementById('datasetUploadText').textContent = '上传失败: ' + e.message;
        alert('上传失败: ' + e.message);
    } finally {
        input.value = '';
        setTimeout(() => { document.getElementById('datasetUploadProgress').style.display = 'none'; }, 1500);
    }
}

// --------------------------------------------------------------
// Training control
// --------------------------------------------------------------

async function startTraining() {
    const params = {
        dataset_path: document.getElementById('trainDataset').value,
        epochs: parseInt(document.getElementById('trainEpochs').value),
        batch_size: parseInt(document.getElementById('trainBatch').value),
        lr: parseFloat(document.getElementById('trainLR').value),
        img_size: parseInt(document.getElementById('trainSize').value),
        num_classes: parseInt(document.getElementById('trainClasses').value),
        freeze_backbone: document.getElementById('trainFreeze').checked,
        val_split: parseFloat(document.getElementById('trainValSplit').value),
        checkpoint_interval: parseInt(document.getElementById('trainCkptInterval').value),
    };

    if (!params.dataset_path) {
        alert('请先选择数据集');
        return;
    }

    try {
        const r = await fetch('/api/train/start', {
            method: 'POST',
            headers: {'Content-Type':'application/json'},
            body: JSON.stringify(params)
        });
        const data = await r.json();
        if (data.error) { alert(data.error); return; }

        document.getElementById('btnTrainStart').style.display = 'none';
        document.getElementById('btnTrainStop').style.display = 'inline-flex';
        startPollingTraining();
    } catch(e) {
        alert('启动训练失败: ' + e.message);
    }
}

async function stopTraining() {
    try {
        await fetch('/api/train/stop', { method: 'POST' });
    } catch(e) {}
    document.getElementById('btnTrainStart').style.display = 'inline-flex';
    document.getElementById('btnTrainStop').style.display = 'none';
}

function startPollingTraining() {
    if (trainInterval) clearInterval(trainInterval);
    trainInterval = setInterval(async () => {
        try {
            const r = await fetch('/api/train/status');
            const s = await r.json();
            updateTrainingUI(s);
            if (!s.running) {
                clearInterval(trainInterval);
                trainInterval = null;
                document.getElementById('btnTrainStart').style.display = 'inline-flex';
                document.getElementById('btnTrainStop').style.display = 'none';
                loadModelsList();
                loadTrainRuns();
            }
        } catch(e) {}
    }, 1000);
}

function updateTrainingUI(s) {
    const stateText = document.getElementById('trainStateText');
    const epochText = document.getElementById('trainEpochText');
    const lossText = document.getElementById('trainLossText');
    const bar = document.getElementById('trainBar');
    const runDirRow = document.getElementById('trainRunDirRow');
    const runDir = document.getElementById('trainRunDir');

    stateText.textContent = s.message;
    stateText.className = 'status-value' +
        (s.message.startsWith('Error') ? ' error' :
         s.running ? ' running' :
         s.epoch >= s.total_epochs && s.total_epochs > 0 ? ' success' : '');

    epochText.textContent = `${s.epoch} / ${s.total_epochs} 轮`;
    lossText.textContent = s.loss ? s.loss.toFixed(4) : '--';
    bar.style.width = s.progress + '%';

    if (s.run_dir) {
        runDirRow.style.display = 'flex';
        runDir.textContent = s.run_dir;
    }

    drawLossChart(s.history || []);
}

async function loadTrainRuns() {
    try {
        const r = await fetch('/api/train/runs');
        const data = await r.json();
        const container = document.getElementById('trainRunsList');
        if (!data.runs || data.runs.length === 0) {
            container.innerHTML = '<p style="color:var(--text3)">暂无训练记录</p>';
            return;
        }
        container.innerHTML = `
            <div class="run-list">
                ${data.runs.map(run => `
                    <div class="run-item">
                        <div>
                            <div class="name">${run.name}</div>
                            <div class="meta">${run.started_at || '时间未知'} · ${run.epochs || '?'} epochs · 状态: ${run.status}</div>
                            <div class="meta">数据集: ${run.dataset_path || '未知'}</div>
                            ${run.final_loss != null && run.final_loss.toFixed ? `<div class="meta">最终损失: ${run.final_loss.toFixed(4)}</div>` : ''}
                            ${run.weights.length ? `<div class="weights">权重: ${run.weights.map(w => `<span class="weight-tag" title="${w.path}">${w.name} (${w.size_mb}MB)</span>`).join('')}</div>` : ''}
                        </div>
                    </div>
                `).join('')}
            </div>
        `;
    } catch(e) {
        document.getElementById('trainRunsList').innerHTML = '<p style="color:var(--text3)">加载失败</p>';
    }
}

// =============================================================
//  Model List
// =============================================================

async function loadModelsList() {
    try {
        const r = await fetch('/api/models');
        const data = await r.json();
        const container = document.getElementById('modelList');
        if (!data.models || data.models.length === 0) {
            container.innerHTML = '<p style="color:var(--text3)">暂无模型文件</p>';
            return;
        }
        container.innerHTML = `
            <div class="model-list">
                ${data.models.map(m => `
                    <div class="model-item">
                        <div>
                            <div class="name">${m.name}</div>
                            <div class="meta">${m.path} · ${new Date(m.modified).toLocaleString()}</div>
                        </div>
                        <div class="size">${m.size_mb} MB</div>
                    </div>
                `).join('')}
            </div>
        `;
    } catch(e) {
        document.getElementById('modelList').innerHTML = '<p style="color:var(--text3)">加载失败</p>';
    }
}

// =============================================================
//  Weights Upload (path A) + URL Download (path B)
// =============================================================

function openDownloadDialog() {
    const dlg = document.getElementById('urlDownloadDialog');
    if (!dlg) return;
    dlg.style.display = 'flex';
    const input = document.getElementById('urlInput');
    if (input) { input.value = ''; input.focus(); }
    const st = document.getElementById('urlStatus');
    if (st) st.textContent = '';
}

function closeDownloadDialog() {
    const dlg = document.getElementById('urlDownloadDialog');
    if (dlg) dlg.style.display = 'none';
}

async function downloadWeightsFromUrl() {
    const input = document.getElementById('urlInput');
    const status = document.getElementById('urlStatus');
    const btn = document.getElementById('btnUrlDownloadGo');
    const url = (input?.value || '').trim();
    if (!url) {
        status.textContent = '⚠️ 请先粘贴 URL';
        status.style.color = 'var(--warning)';
        return;
    }
    if (!/^https?:\/\//i.test(url)) {
        status.textContent = '⚠️ URL 必须以 http:// 或 https:// 开头';
        status.style.color = 'var(--warning)';
        return;
    }

    btn.disabled = true;
    btn.textContent = '下载中…';
    status.style.color = 'var(--accent)';
    status.textContent = '服务器正在拉取 zip（293MB 约需 1–3 分钟）…';

    try {
        const r = await fetch('/api/download_weights', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ url }),
        });
        const data = await r.json().catch(() => ({}));
        if (!r.ok || data.error) {
            status.style.color = 'var(--danger)';
            status.textContent = '❌ ' + (data.error || `HTTP ${r.status}`);
            if (data.hint) status.textContent += '\n💡 ' + data.hint;
            btn.disabled = false;
            btn.textContent = '下载并安装';
            return;
        }
        status.style.color = 'var(--success)';
        status.textContent = '✅ 已安装，服务重启中…';
        closeDownloadDialog();
        const ws = document.getElementById('weightsUploadStatus');
        if (ws) ws.textContent = '已安装，服务重启中…';
        // Poll for model-loaded state.
        let tries = 0;
        const poll = setInterval(async () => {
            tries++;
            try {
                const s = await (await fetch('/api/stats')).json();
                if (s.tddnet_loaded || s.cv_detector_loaded || tries > 20) {
                    clearInterval(poll);
                    if (ws) {
                        ws.textContent = (s.tddnet_loaded || s.cv_detector_loaded) ? '✅ 模型权重已加载' : '⚠️ 重启后仍未检测到可用权重';
                        setTimeout(() => { ws.textContent = ''; }, 5000);
                    }
                }
            } catch (e) { /* server restarting */ }
        }, 1500);
    } catch (e) {
        status.style.color = 'var(--danger)';
        status.textContent = '❌ ' + e.message;
        btn.disabled = false;
        btn.textContent = '下载并安装';
    }
}

async function uploadWeights() {
    const input = document.getElementById('weightsInput');
    const file = input.files[0];
    if (!file) return;
    const status = document.getElementById('weightsUploadStatus');
    status.textContent = '上传中...';

    const formData = new FormData();
    formData.append('file', file);

    try {
        const r = await fetch('/api/upload_weights', { method: 'POST', body: formData });
        // Server may return a proxy HTML error page (413/504) instead of JSON
        // when the file is too large for the Codespaces port-forward. Handle
        // both cases so the user sees a clear hint rather than a parse error.
        const ct = r.headers.get('Content-Type') || '';
        let data;
        if (ct.includes('application/json')) {
            data = await r.json();
        } else {
            const text = await r.text();
            status.textContent = '';
            alert(
                '权重上传失败：服务器返回了非 JSON 响应（HTTP ' + r.status + '）。\n\n' +
                '这通常意味着文件超过了 Codespaces 端口转发的代理层大小限制。\n' +
                '请改用界面右上角「🌐 从链接下载」按钮，把 weights-bundle.zip 发到 GitHub Release 后让服务器自己拉。\n\n' +
                '响应前 200 字符：\n' + text.slice(0, 200)
            );
            return;
        }
        if (data.error) {
            status.textContent = '';
            alert('权重上传失败: ' + data.error + (data.hint ? '\n\n' + data.hint : ''));
            return;
        }
        status.textContent = '已安装，服务重启中…';
        // Poll /api/stats until models come up (or give up after ~30s).
        let tries = 0;
        const poll = setInterval(async () => {
            tries++;
            try {
                const s = await (await fetch('/api/stats')).json();
                if (s.tddnet_loaded || s.cv_detector_loaded || tries > 20) {
                    clearInterval(poll);
                    status.textContent = (s.tddnet_loaded || s.cv_detector_loaded) ? '✅ 模型权重已加载' : '⚠️ 重启后仍未检测到可用权重';
                    setTimeout(() => { status.textContent = ''; }, 4000);
                }
            } catch (e) {
                // server is restarting; keep waiting
            }
        }, 1500);
    } catch (e) {
        status.textContent = '';
        alert('权重上传失败: ' + e.message);
    } finally {
        input.value = '';
    }
}

// Lite mode hides training-only UI.
if (document.body.dataset.appMode === 'lite') {
    document.querySelectorAll('[data-tab="train"]').forEach(el => { el.style.display = 'none'; });
    const trainPanel = document.getElementById('panel-train');
    if (trainPanel) trainPanel.remove();
    const subtitle = document.querySelector('.subtitle');
    if (subtitle) subtitle.textContent = '轻量推理与演示版 · CV 双模型后端';
}

// Initial load
loadModelsList();

// Upload zone hover effect
['imageUpload', 'videoUpload'].forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener('mousemove', e => {
        const rect = el.getBoundingClientRect();
        el.style.setProperty('--x', ((e.clientX - rect.left) / rect.width * 100) + '%');
        el.style.setProperty('--y', ((e.clientY - rect.top) / rect.height * 100) + '%');
    });
});
