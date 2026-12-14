"""Download original Chinese LogiQA 2.0 splits at a pinned revision.
Source https://github.com/csitfun/LogiQA2.0_Chinese, CC BY-NC-SA 4.0.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib, json, urllib.request, time

REV = '6b85c9fc3e9de92c6f158e41b292337ef8a70ad9'
BASE = f'https://raw.githubusercontent.com/csitfun/LogiQA2.0_Chinese/{REV}'
DATA = Path(__file__).resolve().parent / 'data'


def fetch(split):
    filename = split + '_zh.txt'
    path = DATA / filename
    if not path.exists():
        for attempt in range(3):
            try:
                raw = urllib.request.urlopen(BASE + '/' + filename, timeout=45).read()
                rows = [json.loads(line) for line in raw.decode('utf-8-sig').splitlines() if line.strip()]
                assert len(rows) > 100
                path.write_bytes(raw)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1)
    raw = path.read_bytes()
    report = {'file': filename, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
    print(report, flush=True)
    return report


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(fetch, ['train', 'dev', 'test']))
    (DATA / 'source.json').write_text(json.dumps(dict(source=BASE, files=records), indent=2))
