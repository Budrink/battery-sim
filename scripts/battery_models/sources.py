"""Public-source acquisition with immutable raw files and bounded disk usage.

Mendeley metadata and publisher SHA256 are retained beside each dataset.
Downloads are sequential, streamed and resumable at the file level. No raw
experiment is deleted to make space. The manifest is separate from fitted laws.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.parse
import urllib.request


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={
        'User-Agent': 'Mozilla/5.0', 'Accept': 'application/vnd.mendeley-public-dataset.1+json'}), timeout=60)


def fetch_json(url):
    with request(url) as stream:
        return json.load(stream)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    pending.replace(path)


def download(url, path, size, expected_sha=None, reserve_gib=20):
    if path.exists():
        if path.stat().st_size != size or (expected_sha and digest(path) != expected_sha):
            raise ValueError('Existing source differs: ' + str(path))
        return digest(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free - size < reserve_gib * 2**30:
        raise OSError('Disk reserve reached; raw data will not be deleted')
    partial = path.with_suffix(path.suffix + '.partial')
    h = hashlib.sha256()
    with request(url) as source, partial.open('wb') as target:
        for block in iter(lambda: source.read(1 << 20), b''):
            h.update(block)
            target.write(block)
    actual = h.hexdigest()
    if partial.stat().st_size != size or (expected_sha and actual != expected_sha):
        raise ValueError('Download checksum/size mismatch: ' + str(path))
    partial.replace(path)
    return actual


def mendeley(dataset, version, output, metadata_only=False):
    base = 'https://data.mendeley.com/public-api/datasets/' + dataset
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'source-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['dataset'] != dataset or manifest['version'] != version:
            raise ValueError('Source/version changed; use a separate directory')
    else:
        folders = fetch_json(base + '/folders/' + str(version))
        by_id = {f['id']: f for f in folders}
        def folder_path(ident):
            if ident == 'root':
                return Path()
            row = by_id[ident]
            return folder_path(row.get('parent_id', 'root')) / row['name']
        files = []
        for folder in ['root'] + list(by_id):
            start = 0
            while True:
                query = urllib.parse.urlencode(dict(folder_id=folder, version=version,
                                                    **{'$start': start, '$limit': 1000}))
                batch = fetch_json(base + '/files?' + query)
                for row in batch:
                    path = folder_path(folder) / row['filename']
                    if path.is_absolute() or '..' in path.parts:
                        raise ValueError('Unsafe publisher filename')
                    files.append(dict(metadata=row, path=str(Path('raw') / path), status='listed'))
                if len(batch) < 1000:
                    break
                start += len(batch)
        manifest = dict(dataset=dataset, version=version,
                        landing_page=f'https://data.mendeley.com/datasets/{dataset}/{version}',
                        folders=folders, files=files, status='listed')
        save(manifest_path, manifest)
    print(json.dumps(dict(dataset=dataset, files=len(manifest['files']),
                          bytes=sum(f['metadata']['content_details']['size'] for f in manifest['files']))), flush=True)
    if metadata_only:
        return
    # Readme and small metadata first, then physical test files in source order.
    ordered = sorted(manifest['files'], key=lambda f: (f['metadata']['content_details']['size'] > 2_000_000, f['path']))
    for row in ordered:
        content = row['metadata']['content_details']
        path = output / row['path']
        for attempt in range(3):
            try:
                row['sha256'] = download(content['download_url'], path, content['size'], content['sha256_hash'])
                break
            except (ValueError, OSError) as error:
                row.setdefault('acquisition_errors',[]).append(str(error))
                partial=path.with_suffix(path.suffix+'.partial')
                if partial.exists():
                    failed=partial.with_name(partial.name+'.failed-'+digest(partial)[:16])
                    partial.replace(failed)
                save(manifest_path,manifest)
                if attempt==2:
                    raise
                time.sleep(1+attempt)
        row['status'] = 'verified'
        save(manifest_path, manifest)
        print('verified', row['path'], flush=True)
    manifest['status'] = 'all files verified'
    save(manifest_path, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('version', type=int)
    parser.add_argument('output', type=Path)
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    mendeley(args.dataset, args.version, args.output, args.metadata_only)
