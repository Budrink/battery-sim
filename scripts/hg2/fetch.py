"""Fetch only compact KIT HG2 v2 results, never the 878 GB raw log collection.

Usage: python3 -m scripts.hg2.fetch [--root data/experiments/hg2-kit-v2]
Public source: Luh & Blank, doi:10.35097/1969, CC BY 4.0.
Existing originals are verified, not silently overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.parse
import urllib.request
import urllib.error
import time
import tarfile
import shutil

CATALOG = 'https://radar.kit.edu/radar/ajax/getFolderContent'
DATASET = 'CoNQplSNoVeXExyV'
FILES = {'cell_eocv2.zip', 'cell_plsv2.zip', 'cfg.zip', 'Readme v2.pdf',
         'Data Structure v05.3.xlsx',
         'Cycling Experiment Cell Overview (2024-09-26 15-31).xlsx',
         'Battery Aging Data Plausibility Check v05.3 (colored).xlsx'}

def open_url(url):
    for attempt in range(5):
        try:
            return urllib.request.urlopen(url, timeout=90)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 502, 503, 504) or attempt == 4:
                raise
            delay = max(10 * (attempt + 1), int(error.headers.get('Retry-After', '0')))
            print(f'Publisher HTTP {error.code}; retry in {delay}s', flush=True)
            time.sleep(delay)

def get_json(url):
    with open_url(url) as r:
        return json.load(r)

def digest(path, algorithm='sha256'):
    h = hashlib.new(algorithm)
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def fetch(root, bundle=None):
    raw = root / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    params = {'folderId': DATASET, 'start': 0, 'length': 100, 'draw': 1,
              'order[0][column]': 0, 'order[0][dir]': 'asc',
              'search[value]': '', 'search[regex]': 'false'}
    catalog_url = CATALOG + '?' + urllib.parse.urlencode(params)
    catalog = get_json(catalog_url)
    records = {r['fileName']: r for r in catalog['data'][0]['children']}
    manifest = {'source_doi': '10.35097/1969', 'version': 2, 'license': 'CC-BY-4.0',
                'authors': ['Matthias Luh', 'Thomas Blank'], 'catalog_url': catalog_url,
                'cell_model': 'LG INR18650HG2', 'files': []}
    for name in sorted(FILES):
        record = records[name]
        url = ('https://radar.kit.edu/radar-backend/archives/' + DATASET + '/retrieveFile/' + record['id'])
        path = raw / name
        if not path.exists():
            temporary = path.with_suffix(path.suffix + '.partial')
            if bundle:
                with tarfile.open(bundle) as archive:
                    member = next(m for m in archive.getmembers() if m.isfile() and Path(m.name).name == name)
                    with archive.extractfile(member) as source, temporary.open('wb') as output:
                        shutil.copyfileobj(source, output)
            else:
                with open_url(url) as response, temporary.open('wb') as output:
                    for block in iter(lambda: response.read(1024 * 1024), b''):
                        output.write(block)
            if temporary.stat().st_size != record['binary']['size'] or digest(temporary, 'md5') != record['binary']['checksum']:
                raise ValueError(f'Corrupt download kept for inspection: {temporary}')
            temporary.rename(path)
        if path.stat().st_size != record['binary']['size'] or digest(path, 'md5') != record['binary']['checksum']:
            raise ValueError(f'Existing source differs from publisher metadata: {path}')
        manifest['files'].append({'path': str(path.relative_to(root)), 'url': url,
                                  'bytes': path.stat().st_size, 'sha256': digest(path),
                                  'publisher_md5': record['binary']['checksum']})
        print(f'Verified {name}: {path.stat().st_size} bytes', flush=True)
    (root / 'source-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/experiments/hg2-kit-v2'))
    parser.add_argument('--bundle', type=Path, help='Official KIT datasetBinaryTreeStream TAR, if individual downloads are rate-limited')
    args = parser.parse_args()
    fetch(args.root, args.bundle)
