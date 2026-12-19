"""Audit local samples only. Run from any directory with Python and Pillow."""
from pathlib import Path
import csv, io, json, tarfile, zipfile, hashlib, struct, zlib
import xml.etree.ElementTree as ET
from collections import Counter
from PIL import Image

root = Path(__file__).resolve().parents[1]
tmp = root / 'tmp'
def dimensions(data):
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return im.size

result = {}
with (tmp/'cnr.csv').open(encoding='utf8', newline='') as f:
    rows = list(csv.DictReader(f))
ext = [x for x in rows if x['image_url'].startswith('CNR-EXT/')]
paths = {x['image_url'] for x in ext}
result['cnr'] = dict(all_rows=len(rows),ext=len(ext),unique_paths=len(paths),
    labels=Counter(x['occupancy'] for x in ext), cameras=sorted(set(x['camera'] for x in ext)),
    frames=len(set((x['camera'],x['datetime']) for x in ext)),
    days=len(set(x['datetime'].split('_')[0] for x in ext)))
with tarfile.open(tmp/'full.part','r|') as t:
    m=next(iter(t))
    result['frame']=[m.name,dimensions(t.extractfile(m).read())]
# Read only the first matching complete local ZIP entry in the range response.
buf=(tmp/'cnr.part').read_bytes()
for offset in range(len(buf)-30):
    if buf[offset:offset+4]!=b'PK\x03\x04': continue
    method=struct.unpack_from('<H',buf,offset+8)[0]
    size=struct.unpack_from('<I',buf,offset+18)[0]
    n,e=struct.unpack_from('<HH',buf,offset+26)
    name=buf[offset+30:offset+30+n].decode()
    if 'CNR-EXT/'+name not in paths: continue
    start=offset+30+n+e
    data=buf[start:start+size] if size else buf[start:]
    if method==8: data=zlib.decompress(data,-15)
    result['patch']=[name,dimensions(data)]
    break
assert 'patch' in result
with tarfile.open(tmp/'PKLot.tar.gz.part','r|gz') as t:
    for m in t:
        if m.name.endswith('.xml') and 'xml' not in result:
            spaces=ET.fromstring(t.extractfile(m).read()).findall('space')
            result['xml']=[m.name,len(spaces),Counter(s.get('occupied','missing') for s in spaces),Counter(len(s.findall('contour/point')) for s in spaces)]
        if m.name.startswith('PKLot/PKLot/') and m.name.endswith('.jpg'):
            result['pk_frame']=[m.name,dimensions(t.extractfile(m).read())]
        if 'pk_frame' in result and 'xml' in result: break
files=[tmp/n for n in ('cnr.csv','cnr.part','full.part','PKLot.tar.gz.part','upstream.cls')]+[root/'template/misisarticle.cls']
result['sha256']={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in files}
assert result['sha256']['upstream.cls']==result['sha256']['misisarticle.cls']
(root/'docs/audit.json').write_text(json.dumps(result,indent=2),encoding='utf8')
