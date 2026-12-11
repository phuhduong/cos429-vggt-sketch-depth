"""Frozen, checksum-verified generated inputs; geometry labels remain unchanged."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .manifests import digest


class DrawingCache:
    def __init__(self, root, spec, indices, rows, size, verify=True):
        self.root = Path(root)
        raw = (self.root / spec['manifest']).read_bytes()
        if digest(raw) != spec['sha256']:
            raise ValueError('Drawing manifest changed')
        self.manifest = json.loads(raw)
        if self.manifest['size'] != size:
            raise ValueError('Drawing cache resolution mismatch')
        self.size = size
        self.records = self.manifest['records']
        for row in rows:
            oid = row['object_id']
            for v in row['views'].split(';'):
                v = f'{int(v):05d}'
                record = self.records[f'{oid}/{v}']
                if record['source_sha256'] != indices[oid]['views'][v]['sha256']['rgb']:
                    raise ValueError('Drawing source RGB changed')
                if verify and digest((self.root / record['path']).read_bytes()) != record['sha256']:
                    raise ValueError('Drawing image changed')
        self.signature = spec

    def read(self, oid, view):
        rec = self.records[f'{oid}/{view}']
        with Image.open(self.root / rec['path']) as im:
            if im.size != (self.size, self.size):
                raise ValueError('Drawing image resolution mismatch')
            return np.array(im.convert('RGB'))
