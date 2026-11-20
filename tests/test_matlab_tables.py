"""MCOS references must not silently swap physical source channels."""
import struct
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from battery_models.matlab_tables import Workspace, MAGIC, read_tables


def fixture():
    names = ['table', 'data', 'ndims', 'nrows', 'rownames', 'nvars', 'varnames', 'props']
    strings = ('\0'.join(names)+'\0').encode()
    classes = (40+len(strings)+7)//8*8
    objects = classes+32
    properties = objects+48
    # The data is stored LAST, and properties are deliberately reordered.
    slots = [2., 3., np.array([], dtype=object), 1., 'temperature', object(),
             np.array([31., np.nan, 35.])]
    records = [(7, 1, 4), (2, 1, 6), (4, 1, 1), (3, 1, 0),
               (8, 1, 5), (6, 1, 3), (5, 1, 2)]
    payload = [0, 0, 7]+[n for row in records for n in row]
    tail = properties+len(payload)*4
    raw = bytearray(tail)
    struct.pack_into('<10I', raw, 0, 4, len(names), classes, objects, objects, properties, tail, tail, 0, 0)
    raw[40:40+len(strings)] = strings
    struct.pack_into('<4I', raw, classes+16, 0, 1, 0, 0)
    struct.pack_into('<6I', raw, objects+24, 1, 0, 0, 0, 1, 1)
    struct.pack_into('<'+str(len(payload))+'I', raw, properties, *payload)
    cells = [np.frombuffer(raw, dtype='uint8'), np.array([])] + slots
    return cells, np.array([MAGIC, 2, 1, 1, 1, 1], dtype='uint32')


class MatlabTableTests(unittest.TestCase):
    def test_reordered_references_and_invalid_rows_preserved(self):
        cells, ref = fixture()
        data, schema = Workspace(cells).column(ref)
        np.testing.assert_equal(data, [31., np.nan, 35.])
        self.assertEqual(schema['variable_name'], 'temperature')
        self.assertEqual(schema['rows'], 3)

    def test_unknown_version_and_class_rejected(self):
        cells, ref = fixture()
        cells[0] = cells[0].copy(); cells[0][0] = 5
        with self.assertRaises(ValueError):
            Workspace(cells)
        cells, ref = fixture(); ref[5] = 3
        with self.assertRaises(ValueError):
            Workspace(cells).column(ref)

    def test_missing_rows_and_multicolumn_rejected(self):
        cells, ref = fixture(); cells[3] = 4.
        with self.assertRaises(ValueError):
            Workspace(cells).column(ref)
        cells, ref = fixture(); cells[5] = 2.
        with self.assertRaises(ValueError):
            Workspace(cells).column(ref)

    def test_real_fit_reference_mapping(self):
        path = Path('data/experiments/lg-e66-mcmaster-v1/extracted/Module Data/20240209_0.7C_CP_Loss.mat')
        if not path.exists():
            self.skipTest('Public source not downloaded')
        # This is a fit file, never a held-out experiment.
        from battery_models.sources import digest
        self.assertEqual(digest(path), '8a1dabef7588361170924a6e1bb514e0c81c1a913ebe8b32c14803cb119e13ac')
        data, schema = read_tables(path)
        self.assertEqual(schema['AVL_Current']['variable_name'], 'ACT_I')
        self.assertEqual(schema['Ambient']['variable_name'], 'AMB')
        self.assertEqual(schema['CoolingPlate7']['variable_name'], 'CP7')
        self.assertEqual(len(data['A1']), 7731)
        self.assertAlmostEqual(data['A1'][0], 31.17)
        self.assertTrue(np.isnan(data['A1'][-1]))
        self.assertNotIn('TimeStamp', data)
        self.assertFalse(schema['TimeStamp']['decoded'])


if __name__ == '__main__':
    unittest.main()
