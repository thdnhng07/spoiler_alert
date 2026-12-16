import os
from pathlib import Path

import requests
from tqdm.auto import tqdm

OUT_DIR = Path(__file__).resolve().parent / 'datasets'
BASE_URL = 'https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/'
FILES = [
    'goodreads_reviews_dedup.json.gz',
    'goodreads_reviews_spoiler.json.gz',
    'goodreads_reviews_spoiler_raw.json.gz',
]


def download(fname, local_path):
    part = f'{local_path}.part'  # only renamed to the real name once complete
    with requests.get(BASE_URL + fname, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get('content-length', 0)) or None
        with open(part, 'wb') as f, tqdm(total=total, desc=fname, unit='B', unit_scale=True, unit_divisor=1024) as pbar:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                f.write(chunk)
                pbar.update(len(chunk))
    os.replace(part, local_path)


OUT_DIR.mkdir(exist_ok=True)

for fname in FILES:
    output_path = OUT_DIR / fname
    print(fname)
    if output_path.exists():
        print(f'{fname} already exists, skipping')
        continue
    download(fname, output_path)
    print(f'{fname} complete')
