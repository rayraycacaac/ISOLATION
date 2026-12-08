# -*- coding: utf-8 -*-
"""多线程分块下载（利用 HTTP Range），用于 SNAP 这类限速的单连接大文件。

用法：
  python tools/fetch_networks.py --url <URL> --out <path> [--workers 8]
"""
import argparse
import os
import threading
import time
import urllib.request

UA = {'User-Agent': 'Mozilla/5.0'}


def head_size(url):
    req = urllib.request.Request(url, method='HEAD', headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get('Content-Length', 0)), r.headers.get('Accept-Ranges', '')


def supports_range(url):
    req = urllib.request.Request(url, headers=dict(UA, Range='bytes=0-1023'))
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status == 206
    except Exception:
        return False


def fetch_chunk(url, start, end, path, idx, errors):
    req = urllib.request.Request(url, headers=dict(UA, Range='bytes=%d-%d' % (start, end)))
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(path, 'r+b') as f:
                f.seek(start)
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
            return
        except Exception as e:
            if attempt == 2:
                errors[idx] = str(e)[:120]


def download(url, out_path, workers=8):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    size, accept = head_size(url)
    if size <= 0 or not supports_range(url):
        print('  Range 不支持，单线程下载')
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=600) as r, open(out_path, 'wb') as f:
            while True:
                c = r.read(1 << 20)
                if not c:
                    break
                f.write(c)
        print('done %.2f MB' % (os.path.getsize(out_path) / 2 ** 20))
        return

    print('  size=%.2f MB, Range OK, workers=%d' % (size / 2 ** 20, workers))
    with open(out_path, 'wb') as f:
        f.truncate(size)
    step = size // workers + 1
    spans = [(i * step, min(size - 1, (i + 1) * step - 1)) for i in range(workers)]
    errors = {}
    t0 = time.time()
    threads = []
    for i, (s, e) in enumerate(spans):
        t = threading.Thread(target=fetch_chunk, args=(url, s, e, out_path, i, errors))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    dt = time.time() - t0
    got = os.path.getsize(out_path)
    if errors:
        print('  部分分块失败: %s' % errors)
    print('done %.2f/%.2f MB in %.0fs (%.0f KB/s)' % (got / 2 ** 20, size / 2 ** 20, dt, got / 1024 / max(dt, 1)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    download(a.url, a.out, a.workers)
