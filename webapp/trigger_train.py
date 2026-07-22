"""Trigger a training run via the API and poll until completion; report the
persisted run-dir contents."""
import requests
import time
import os
import glob
import sys

BASE = 'http://localhost:5000'

r = requests.post(BASE + '/api/train/start', json={
    'epochs': 1, 'batch_size': 4, 'lr': 1e-4, 'freeze_backbone': True
}, timeout=30)
print('start status', r.status_code)
data = r.json()
run_dir = data.get('run_dir')
print('run_dir:', run_dir)

done = False
for i in range(200):
    s = requests.get(BASE + '/api/train/status', timeout=10).json()
    if not s['running'] and (s['history'] or s['message'].startswith('Error')):
        print('DONE. epoch', s['epoch'], 'loss', round(s['loss'], 4), 'msg', s['message'])
        done = True
        break
    if i % 8 == 0:
        print(f'  poll {i}: running={s["running"]} epoch={s["epoch"]} '
              f'loss={round(s.get("loss", 0), 4)} msg={s["message"]}')
    time.sleep(3)

if not done:
    print('TIMEOUT waiting for training (still running or stalled).')

print('--- run dir contents ---')
if run_dir and os.path.isdir(run_dir):
    for f in sorted(glob.glob(run_dir + '/**/*', recursive=True)):
        if os.path.isfile(f):
            print(' ', f, round(os.path.getsize(f) / 1024, 1), 'KB')
else:
    print('  (run dir not found)')
