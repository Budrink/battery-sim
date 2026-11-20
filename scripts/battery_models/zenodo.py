"""Acquire selected original Zenodo files with publisher checksums and disk reserve."""
import argparse
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import time
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from .sources import save


def download_ranges(url, partial, expected_bytes, *, chunk_bytes=8*1024**2, reserve_bytes=20*1024**3):
    """Resume only into a partial file; the caller must verify the whole checksum.

    A response must describe exactly the requested immutable byte range. Never
    append a full HTTP200 response to a prefix or trust an unverified final file.
    """
    if chunk_bytes <= 0 or expected_bytes <= 0 or reserve_bytes<1024**3:
        raise ValueError('Positive source and chunk sizes required')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > expected_bytes:
        raise ValueError('Partial file exceeds publisher size')
    failures = 0
    while offset < expected_bytes:
        if shutil.disk_usage(partial.parent).free-(expected_bytes-offset) < reserve_bytes:
            raise OSError('Preserve configured free-disk reserve')
        end = min(expected_bytes, offset+chunk_bytes)-1
        request = urllib.request.Request(url, headers={'Range':f'bytes={offset}-{end}',
                                                       'Accept-Encoding':'identity'})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                wanted = f'bytes {offset}-{end}/{expected_bytes}'
                if response.status != 206 or response.headers.get('Content-Range') != wanted:
                    raise ValueError('Server did not honor exact source byte range')
                # Keep a complete bounded chunk in memory. A failed chunk cannot
                # leave an ambiguous prefix on disk; the verified prefix remains.
                block = response.read(end-offset+2)
                if len(block) != end-offset+1:
                    raise urllib.error.URLError('Incomplete source range')
            with partial.open('ab') as stream:
                stream.write(block)
            offset += len(block)
            failures = 0
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.IncompleteRead):
            failures += 1
            if failures >= 3:
                raise
            time.sleep(failures)


def fetch(source, names, *, chunk_bytes=8*1024**2, workers=1, reserve_bytes=20*1024**3):
    if workers not in (1,2,3,4) or chunk_bytes<=0 or reserve_bytes<1024**3:
        raise ValueError('Use one to four bounded download workers and positive chunks')
    manifest_path = source/'source-manifest.json'
    manifest = json.loads(manifest_path.read_text())
    entries = {Path(f['path']).name:f for f in manifest['files']}
    names=list(dict.fromkeys(names))
    for name in names:
        if name not in entries or Path(name).name != name:
            raise ValueError('Unknown original file')
    remaining=0
    for name in names:
        row=entries[name];path=source/row['path']
        partial=path.with_suffix(path.suffix+'.partial')
        if not path.exists():remaining+=max(0,row['bytes']-(partial.stat().st_size if partial.exists() else 0))
    if shutil.disk_usage(source).free-remaining<reserve_bytes:
        raise OSError('Preserve configured reserve for the entire concurrent acquisition')

    def acquire(name):
        row = entries[name]
        path = source/row['path']
        if path.exists():
            candidate = path
        else:
            partial = path.with_suffix(path.suffix+'.partial')
            download_ranges(row['url'],partial,row['bytes'],chunk_bytes=chunk_bytes,reserve_bytes=reserve_bytes)
            candidate = partial
        md5, sha = hashlib.md5(), hashlib.sha256()
        with candidate.open('rb') as stream:
            while block := stream.read(1024**2):
                md5.update(block);sha.update(block)
        if candidate.stat().st_size != row['bytes'] or 'md5:'+md5.hexdigest() != row['checksum']:
            if candidate != path:
                preserved = candidate.with_name(candidate.name+f'.failed-{time.time_ns()}')
                candidate.rename(preserved)
                candidate = preserved
            raise ValueError('Source checksum mismatch; bytes preserved: '+str(candidate))
        if candidate != path:
            candidate.rename(path)
        return name,sha.hexdigest()

    # Workers never write the shared manifest. Only this collector publishes
    # verified files, so completion order cannot drop another file's checksum.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(acquire,name) for name in names]
        for future in as_completed(futures):
            name,sha=future.result()
            entries[name].update(status='verified',sha256=sha)
            save(manifest_path,manifest)
            print(name,entries[name]['bytes'],'verified',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path);parser.add_argument('files',nargs='+')
    parser.add_argument('--chunk-mib',type=int,default=8)
    parser.add_argument('--workers',type=int,default=1,choices=(1,2,3,4))
    parser.add_argument('--reserve-gib',type=int,default=20)
    args=parser.parse_args();fetch(args.source,args.files,chunk_bytes=args.chunk_mib*1024**2,workers=args.workers,reserve_bytes=args.reserve_gib*1024**3)
