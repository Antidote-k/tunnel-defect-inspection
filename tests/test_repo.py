import io
import json
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'webapp'))

from cv_detector.detector import CVDiseaseDetector
import app as server


class FrameGateTests(unittest.TestCase):
    def setUp(self):
        det = CVDiseaseDetector.__new__(CVDiseaseDetector)
        det.classifier = types.SimpleNamespace(
            cfg={'frame_validity': {'enabled': True, 'min_mean': 12, 'max_mean': 248, 'min_std': 8, 'max_blur_ratio': 1.8}},
            threshold=0.3118,
            predict=lambda _: (_ for _ in ()).throw(AssertionError('classifier must not run on OOD frames')),
        )
        det.yolo = None
        det.yolo_thr = 0.2
        det.yolo_trust = 0.5
        self.det = det

    def test_ood_frames_blocked_before_classifier(self):
        cases = {
            'too_dark': np.zeros((240, 320, 3), dtype=np.uint8),
            'too_bright': np.full((240, 320, 3), 255, dtype=np.uint8),
            'too_uniform': np.full((240, 320, 3), 128, dtype=np.uint8),
            'noise_like': np.random.default_rng(42).integers(0, 256, (240, 320, 3), dtype=np.uint8),
        }
        for expected_reason, img in cases.items():
            with self.subTest(reason=expected_reason):
                r = self.det.detect(img)
                self.assertTrue(r['invalid_frame'])
                self.assertEqual(r['invalid_reason'], expected_reason)
                self.assertFalse(r['has_disease'])
                self.assertEqual(r['detections'], [])

    def test_structured_frame_passes_gate(self):
        x = np.linspace(40, 210, 320, dtype=np.float32)[None, :]
        img = np.repeat(x, 240, axis=0).astype(np.uint8)
        img = np.stack([img, np.roll(img, 3, axis=1), np.roll(img, 6, axis=1)], axis=-1)
        self.det.classifier.predict = lambda _: 0.05
        r = self.det.detect(img)
        self.assertFalse(r.get('invalid_frame', False))
        self.assertFalse(r['has_disease'])


class ArchiveAndUrlSecurityTests(unittest.TestCase):
    def test_zip_slip_and_symlink_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            z1 = td / 'slip.zip'
            with zipfile.ZipFile(z1, 'w') as zf:
                zf.writestr('../escape.txt', 'bad')
            with self.assertRaises(ValueError):
                server._safe_extract_zip(z1, td / 'out1')
            self.assertFalse((td / 'escape.txt').exists())

            z2 = td / 'abs.zip'
            with zipfile.ZipFile(z2, 'w') as zf:
                zf.writestr('/absolute.txt', 'bad')
            with self.assertRaises(ValueError):
                server._safe_extract_zip(z2, td / 'out2')

    def test_ssrf_targets_blocked(self):
        for url in [
            'http://127.0.0.1:8080/x.zip',
            'http://localhost/x.zip',
            'http://169.254.169.254/latest/meta-data',
            'http://10.0.0.5/a.zip',
            'file:///etc/passwd',
            'ftp://example.com/x.zip',
        ]:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    server._validate_download_url(url)
        with mock.patch.object(server.socket, 'getaddrinfo', return_value=[(2, 1, 6, '', ('93.184.216.34', 443))]):
            self.assertEqual(server._validate_download_url('https://example.com/a.zip'), 'https://example.com/a.zip')


class WeightInstallerTests(unittest.TestCase):
    def test_cv_bundle_installs_only_allowed_files(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td) / 'root'
            up = Path(td) / 'up'
            up.mkdir()
            (base / 'cv_detector').mkdir(parents=True)
            (base / 'cv_detector' / 'detector.py').write_text('ORIGINAL_CODE', encoding='utf-8')
            zp = up / 'cv.zip'
            with zipfile.ZipFile(zp, 'w') as zf:
                zf.writestr('cv_detector/weights/classifier_best.pt', b'weights')
                zf.writestr('cv_detector/weights/yolov8n_defect.pt', b'yolo')
                zf.writestr('cv_detector/classifier_config.json', '{"threshold": 0.3}')
                zf.writestr('cv_detector/detector.py', 'MALICIOUS_CODE')

            with mock.patch.object(server, 'BASE_DIR', base), \
                 mock.patch.object(server, 'UPLOAD_DIR', up), \
                 mock.patch.object(server, '_restart_server', lambda delay=2.0: None):
                status, code, payload = server._install_zip(zp, source='test')

            self.assertEqual(code, 200, payload)
            self.assertEqual(status, 'ok')
            self.assertEqual((base / 'cv_detector' / 'weights' / 'classifier_best.pt').read_bytes(), b'weights')
            self.assertEqual((base / 'cv_detector' / 'detector.py').read_text(encoding='utf-8'), 'ORIGINAL_CODE')


class FlaskSmokeTests(unittest.TestCase):
    def test_basic_routes_and_lite_train_guard(self):
        with server.app.test_client() as c:
            self.assertEqual(c.get('/api/stats').status_code, 200)
            self.assertIn(b'data-app-mode=', c.get('/').data)
            old_mode = server.APP_MODE
            try:
                server.APP_MODE = 'lite'
                r = c.post('/api/train/start', json={})
                self.assertEqual(r.status_code, 403)
            finally:
                server.APP_MODE = old_mode
            r = c.post('/api/download_weights', json={'url': 'http://127.0.0.1/a.zip'})
            self.assertEqual(r.status_code, 400)


if __name__ == '__main__':
    unittest.main(verbosity=2)
