import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.battery_models.zenodo import download_ranges, fetch


class Response(io.BytesIO):
    def __init__(self, data, status, byte_range):
        super().__init__(data)
        self.status=status
        self.headers={'Content-Range':byte_range}


class RangeDownload(unittest.TestCase):
    def setUp(self):
        patcher=patch('scripts.battery_models.zenodo.shutil.disk_usage')
        self.space=patcher.start();self.space.return_value.free=100*1024**3
        self.addCleanup(patcher.stop)

    def test_reserve_rejects_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.space.return_value.free=12*1024**3
            with patch('urllib.request.urlopen') as network:
                with self.assertRaises(OSError):
                    download_ranges('https://example.org/data',Path(tmp)/'partial',1,reserve_bytes=12*1024**3)
                network.assert_not_called()

    def test_parallel_files_publish_all_verified_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'raw').mkdir()
            files=[]
            for name,data in [('a',b'first'),('b',b'second')]:
                (root/'raw'/name).write_bytes(data)
                files.append(dict(path='raw/'+name,bytes=len(data),checksum='md5:'+hashlib.md5(data).hexdigest(),status='not acquired'))
            (root/'source-manifest.json').write_text(json.dumps(dict(files=files)))
            fetch(root,['a','b','a'],workers=2)
            saved=json.loads((root/'source-manifest.json').read_text())['files']
            self.assertTrue(all(r['status']=='verified' for r in saved))
            for r in saved:self.assertEqual(r['sha256'],hashlib.sha256((root/r['path']).read_bytes()).hexdigest())

    def test_resume_appends_only_requested_bytes(self):
        original=b'0123456789abcdef'
        requested=[]
        def open_request(request,timeout):
            start,end=map(int,request.get_header('Range')[6:].split('-'))
            requested.append((start,end))
            return Response(original[start:end+1],206,f'bytes {start}-{end}/{len(original)}')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'partial';p.write_bytes(original[:5])
            with patch('urllib.request.urlopen',side_effect=open_request):
                download_ranges('https://example.org/data',p,len(original),chunk_bytes=4)
            self.assertEqual(p.read_bytes(),original)
            self.assertEqual(requested,[(5,8),(9,12),(13,15)])

    def test_server_ignoring_range_cannot_corrupt_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'partial';p.write_bytes(b'0123')
            with patch('urllib.request.urlopen',return_value=Response(b'01234567',200,None)):
                with self.assertRaisesRegex(ValueError,'honor exact'):
                    download_ranges('https://example.org/data',p,8)
            self.assertEqual(p.read_bytes(),b'0123')

    def test_incomplete_chunk_preserves_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'partial';p.write_bytes(b'0123')
            with patch('urllib.request.urlopen',side_effect=lambda *a,**k:Response(b'45',206,'bytes 4-7/8')),patch('time.sleep'):
                with self.assertRaises(OSError):
                    download_ranges('https://example.org/data',p,8)
            self.assertEqual(p.read_bytes(),b'0123')


if __name__=='__main__':unittest.main()
