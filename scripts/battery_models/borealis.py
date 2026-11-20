"""Acquire version-pinned Borealis files, checking publisher MD5 and local SHA256."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import urllib.request
from .sources import digest,save
from .zenodo import download_ranges


def fetch_selected(root, file_ids):
    """Resume explicitly selected originals without resetting other manifest rows."""
    manifest_path=root/'source-manifest.json'
    manifest=json.loads(manifest_path.read_text())
    if digest(root/'publisher-metadata.json')!=manifest['metadata_sha256']:
        raise ValueError('Pinned publisher metadata changed')
    rows={r['id']:r for r in manifest['files']}
    if any(ident not in rows or rows[ident]['restricted'] for ident in file_ids):
        raise ValueError('Unknown or restricted source file')
    for ident in file_ids:
        row=rows[ident];relative=Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe source path')
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True)
        target=path if path.exists() else path.with_suffix(path.suffix+'.partial')
        if target!=path:
            url=f'https://borealisdata.ca/api/access/datafile/{ident}'
            if row['representation']=='original':url+='?format=original'
            download_ranges(url,target,row['bytes'])
        checksum=row['publisher_checksum'];algorithm=checksum['type'].lower().replace('-','')
        if algorithm not in ('md5','sha1','sha256','sha512'):raise ValueError('Unsupported publisher checksum')
        h=hashlib.new(algorithm);sha=hashlib.sha256()
        with target.open('rb') as stream:
            for block in iter(lambda:stream.read(1<<20),b''):h.update(block);sha.update(block)
        if target.stat().st_size!=row['bytes'] or h.hexdigest()!=checksum['value']:
            if target!=path:
                preserved=target.with_name(target.name+f'.failed-{time.time_ns()}')
                target.rename(preserved);target=preserved
            raise ValueError('Publisher size/checksum mismatch; source preserved: '+str(target))
        if target!=path:target.rename(path)
        row.update(status='verified',sha256=sha.hexdigest())
        manifest['status']='all files verified' if all(r['status']=='verified' for r in rows.values()) else 'selected files verified; archives remain listed'
        save(manifest_path,manifest)
        print(root.name,path.name,row['bytes'],'verified',flush=True)


def acquire(root,max_bytes):
    metadata_path=root/'publisher-metadata.json'
    metadata=json.loads(metadata_path.read_text())
    version=metadata['data']['latestVersion']
    rows=[]
    for item in version['files']:
        f=item['dataFile']
        original=bool(f.get('originalFileName'))
        name=Path(f['originalFileName'] if original else f['filename'])
        if name.is_absolute() or '..' in name.parts:raise ValueError('Unsafe publisher path')
        rows.append(dict(id=f['id'],path=str(Path('raw')/name),
                         bytes=f['originalFileSize'] if original else f['filesize'],
                         representation='original' if original else 'stored',publisher_checksum=f['checksum'],
                         restricted=bool(item.get('restricted',False)),status='listed'))
    manifest_path=root/'source-manifest.json'
    manifest=dict(dataset=metadata['data'].get('persistentUrl'),version=version['versionNumber'],
        license=version.get('license'),metadata_sha256=digest(metadata_path),files=rows,status='acquiring')
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old['metadata_sha256']!=manifest['metadata_sha256']:raise ValueError('Pinned metadata changed')
    for row in rows:
        if row['restricted'] or row['bytes']>max_bytes:
            row['status']='not acquired';continue
        path=root/row['path'];path.parent.mkdir(parents=True,exist_ok=True)
        checksum=row['publisher_checksum']
        algorithm=checksum['type'].lower().replace('-','')
        if algorithm not in ('md5','sha1','sha256','sha512'):raise ValueError('Unsupported publisher checksum')
        if path.exists():
            target=path
        else:
            if shutil.disk_usage(root).free-row['bytes']<20*2**30:raise OSError('20 GiB disk reserve reached')
            target=path.with_suffix(path.suffix+'.partial')
            if target.exists():
                target.rename(target.with_name(target.name+'.failed-'+digest(target)[:16]))
            url=f"https://borealisdata.ca/api/access/datafile/{row['id']}"
            if row['representation']=='original':url+='?format=original'
            request=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0'})
            with urllib.request.urlopen(request,timeout=90) as source,target.open('xb') as output:
                for block in iter(lambda:source.read(1<<20),b''):output.write(block)
        h=hashlib.new(algorithm)
        with target.open('rb') as stream:
            for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
        if target.stat().st_size!=row['bytes'] or h.hexdigest()!=checksum['value']:
            raise ValueError('Publisher size/checksum mismatch: '+str(target))
        if target!=path:target.replace(path)
        row.update(status='verified',sha256=digest(path));save(manifest_path,manifest)
        print(root.name,path.name,row['bytes'],'verified',flush=True)
    manifest['status']='all files verified' if all(r['status']=='verified' for r in rows) else 'selected files verified; archives remain listed'
    save(manifest_path,manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--max-file-bytes',type=int,default=1_000_000)
    p.add_argument('--file-ids',type=int,nargs='+',help='Acquire only these pinned originals with bounded range-resume')
    a=p.parse_args()
    if a.file_ids:fetch_selected(a.root,a.file_ids)
    else:acquire(a.root,a.max_file_bytes)
