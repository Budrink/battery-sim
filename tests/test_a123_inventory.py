import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from scripts.battery_models.a123_archive_inventory import run
from scripts.battery_models.sources import digest,save


class Inventory(unittest.TestCase):
    def test_copied_other_cell_not_counted_and_missing_not_imputed(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);audits=[]
            policy=root/'policy.json';obs=root/'obs.json'
            save(policy,dict(fit=['95k km case','300k km case'],final_validation=['206k km case']))
            save(obs,dict(final_validation_opened=False,cases=[dict(id=c,wltp_repetitions=[0,4]) for c in ['95k km case','300k km case']]))
            for cell,tag in [('95k km case','95'),('300k km case','300')]:
                archive=root/(tag+'.zip');cases={}
                with ZipFile(archive,'w') as z:
                    z.writestr(cell+'/Cycle 0/WLTP'+tag+'a.csv',tag.encode())
                    if tag=='300':z.writestr(cell+'/Cycle 0/WLTP95a.csv',b'95')
                with ZipFile(archive) as z:
                    for info in z.infolist():
                        cases[info.filename]=dict(drive_cycles=2,counter_min=1,counter_max=2,source_crc32=info.CRC)
                a=root/(tag+'.json');save(a,dict(cell=cell,source=str(archive),source_sha256=digest(archive),cases=cases,final_validation_opened=False));audits.append(a)
            run(policy,obs,audits,root/'out')
            report=json.loads((root/'out/report.json').read_text())
            c=report['cases']['300k km case']
            self.assertEqual(len(c['exact_copied_files']),1)
            self.assertEqual(c['distinct_logged_drive_ids_within_reference_span'],2)
            self.assertEqual(c['missing_drive_id_ranges'],[[3,4]])
            self.assertFalse(report['full_lifetime_exposure_qualified'])

    def test_final_rejected_before_archive_access(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);save(root/'policy',dict(fit=['95k km case'],final_validation=['206k km case']))
            save(root/'obs',dict(cases=[]))
            save(root/'audit',dict(cell='206k km case',source='/does-not-exist'))
            with self.assertRaisesRegex(ValueError,'training archives'):
                run(root/'policy',root/'obs',[root/'audit'],root/'out')
            self.assertFalse((root/'out').exists())
