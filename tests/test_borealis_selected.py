import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.battery_models.borealis import fetch_selected
from scripts.battery_models.sources import digest


class PinnedSelection(unittest.TestCase):
    def test_verification_preserves_unselected_manifest_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'raw').mkdir();(root/'publisher-metadata.json').write_text('{}')
            (root/'raw/fit.zip').write_bytes(b'original source')
            held=dict(id=2,path='raw/final.zip',restricted=False,status='not acquired',bytes=100,
                      publisher_checksum={'type':'MD5','value':'unopened'},representation='stored')
            fit=dict(id=1,path='raw/fit.zip',restricted=False,status='not acquired',bytes=15,
                     publisher_checksum={'type':'MD5','value':hashlib.md5(b'original source').hexdigest()},representation='stored')
            manifest=dict(metadata_sha256=digest(root/'publisher-metadata.json'),files=[fit,held])
            p=root/'source-manifest.json';p.write_text(json.dumps(manifest))
            fetch_selected(root,[1]);updated=json.loads(p.read_text())
            self.assertEqual(updated['files'][1],held)
            self.assertEqual(updated['files'][0]['status'],'verified')
            self.assertFalse((root/'raw/final.zip').exists())


if __name__=='__main__':unittest.main()
