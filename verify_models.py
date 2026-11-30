"""Verify checkpoint integrity without loading pickle data."""
from pathlib import Path
import json,hashlib
root=Path(__file__).resolve().parent
for item in json.loads((root/'models/manifest.json').read_text()):
    p=root/item['path'];h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    assert p.stat().st_size==item['bytes'] and h.hexdigest()==item['sha256'],str(p)
    print('OK',item['path'])
