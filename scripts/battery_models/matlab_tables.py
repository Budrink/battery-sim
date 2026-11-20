"""Restricted reader for the MCOS v4 scalar tables in the E66 module source.

This is a source adapter, not a general MATLAB deserializer. Resolve explicit
object/property references; never associate signals by array order or range.
Unknown versions, property types and multi-column tables fail closed. Original
rows, including NaNs, are returned unchanged. Datetime stays opaque.
"""
from io import BytesIO

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab._mio5 import varmats_from_mat


MAGIC = 3707764736


def reference(value):
    value = np.asarray(value)
    if value.dtype.names and 'arr' in value.dtype.names:
        value = np.asarray(value['arr'].reshape(-1)[0])
    words = value.reshape(-1)
    if (words.dtype != np.dtype('uint32') or len(words) != 6
            or words[:4].tolist() != [MAGIC, 2, 1, 1]):
        raise ValueError('Expected scalar MCOS object reference')
    return int(words[4]), int(words[5])


class Workspace:
    def __init__(self, cells):
        self.cells = cells
        raw = np.asarray(cells[0])
        if raw.dtype != np.dtype('uint8') or raw.size < 40 or raw.size % 8:
            raise ValueError('Invalid MCOS metadata size/type')
        self.words = words = np.frombuffer(raw.tobytes(), dtype='<u4')
        version, count, classes, unused, objects, properties, tail, end, z1, z2 = map(int, words[:10])
        if (version != 4 or z1 or z2 or unused != objects or end != raw.size
                or not 40 <= classes <= objects <= properties <= tail <= end
                or any(x % 8 for x in (classes, objects, properties, tail, end))
                or (objects-classes) % 16 or (properties-objects) % 24):
            raise ValueError('Unsupported MCOS metadata layout')
        strings = raw.tobytes()[40:classes].split(b'\0')
        if len(strings) < count or any(strings[count:]):
            raise ValueError('Invalid MCOS names')
        self.names = [''] + [s.decode('ascii') for s in strings[:count]]
        self.classes = words[classes//4:objects//4].reshape(-1, 4)
        self.objects = words[objects//4:properties//4].reshape(-1, 6)
        if np.any(self.classes[0]) or np.any(self.objects[0]) or np.any(words[tail//4:]):
            raise ValueError('Unsupported MCOS defaults')
        if np.any(words[properties//4:properties//4+2]):
            raise ValueError('Unsupported MCOS property preamble')
        self.groups = [None]
        at = properties//4+2
        while at < tail//4:
            size = int(words[at]); at += 1
            if not 0 < size <= len(self.names) or at+3*size > tail//4:
                raise ValueError('Invalid MCOS property count')
            group = {}
            for name, kind, slot in words[at:at+3*size].reshape(-1, 3):
                if not 0 < name < len(self.names) or kind != 1 or slot+2 >= len(cells):
                    raise ValueError('Unsupported MCOS property reference')
                key = self.names[name]
                if key in group:
                    raise ValueError('Duplicate MCOS property')
                group[key] = cells[int(slot)+2]
            self.groups.append(group)
            at += 3*size
            if at % 2:
                if words[at]:
                    raise ValueError('Nonzero MCOS alignment padding')
                at += 1

    def resolve(self, ref):
        ident, class_id = reference(ref)
        if not 0 < ident < len(self.objects) or not 0 < class_id < len(self.classes):
            raise ValueError('MCOS reference out of range')
        row = self.objects[ident]
        if row[0] != class_id or np.any(row[1:4]) or not 0 < row[4] < len(self.groups):
            raise ValueError('MCOS object/class mismatch')
        cls = self.classes[class_id]
        if cls[0] or np.any(cls[2:]) or not 0 < cls[1] < len(self.names):
            raise ValueError('Unsupported MCOS class')
        return self.names[cls[1]], self.groups[row[4]]

    def column(self, ref):
        cls, props = self.resolve(ref)
        required = {'data', 'ndims', 'nrows', 'rownames', 'nvars', 'varnames', 'props'}
        if cls != 'table' or set(props) != required:
            raise ValueError('Expected known scalar-table properties')
        if float(props['ndims']) != 2 or float(props['nvars']) != 1:
            raise ValueError('Only single-column tables are supported')
        rows = float(props['nrows'])
        if rows < 1 or rows != int(rows):
            raise ValueError('Invalid table row count')
        data = np.asarray(props['data'])
        if data.dtype == np.dtype('uint32') and data.size == 6 and data.flat[0] == MAGIC:
            nested, _ = self.resolve(data)
            if nested != 'datetime':
                raise ValueError('Unsupported nested table object')
            return None, {'kind': 'datetime', 'rows': int(rows), 'decoded': False}
        if data.dtype.kind != 'f' or data.size != int(rows):
            raise ValueError('Non-numeric or mismatched table data')
        name = str(props['varnames'])
        return data.reshape(-1).copy(), {'kind': 'numeric', 'rows': int(rows),
                                       'variable_name': name, 'decoded': True}


def read_tables(path):
    """Decode only; access policy/checksum must be checked by the caller first."""
    raw = loadmat(path, struct_as_record=False, squeeze_me=True)
    workspace = raw['__function_workspace__'].tobytes()
    if workspace[:8] != b'\x00\x01IM\x00\x00\x00\x00':
        raise ValueError('Unsupported embedded MAT byte order/version')
    with path.open('rb') as stream:
        header = stream.read(128)
    # Loading both unnamed variables at once would overwrite the first one.
    parts = varmats_from_mat(BytesIO(header+workspace[8:]))
    wrappers = []
    for _, stream in parts:
        content = loadmat(stream, struct_as_record=False, squeeze_me=True)
        for item in np.asarray(content.get('__function_workspace__', [])).reshape(-1):
            if hasattr(item, 'MCOS'):
                value = item.MCOS
                if value['s2'][0] != b'FileWrapper__':
                    raise ValueError('Unsupported MCOS wrapper')
                wrappers.append(value['arr'][0].reshape(-1))
    if len(wrappers) != 1:
        raise ValueError('Expected one MCOS workspace')
    decoder = Workspace(wrappers[0])
    data, schema = {}, {}
    meas = raw['meas']
    for name in meas._fieldnames:
        column, description = decoder.column(getattr(meas, name))
        schema[name] = description
        if column is not None:
            data[name] = column
    if len({v['rows'] for v in schema.values()}) != 1:
        raise ValueError('Table clocks/row counts do not agree')
    return data, schema
