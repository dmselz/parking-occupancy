"""Independently verify all persisted PNG files against original full frames."""
from check_data import *
from concurrent.futures import ThreadPoolExecutor

def compare(task):
    f,buf,rows=task
    im=Image.open(io.BytesIO(buf)).convert('RGB')
    assert fingerprint(im)==(f['sha256'],f['dhash'])
    for row in rows:
        path=DATA/row['image_path']
        rect=json.loads(row['bbox'])
        with Image.open(path) as patch:
            assert patch.format=='PNG' and patch.mode=='RGB'
            assert not patch.info and not patch.getexif()
            assert patch.size==(rect[2]-rect[0],rect[3]-rect[1])
            raw=patch.tobytes()
            assert raw==im.crop(rect).tobytes(),row
            assert hashlib.sha256(raw).hexdigest()==row['sha256']
    return len(rows)

def tasks(pk,cnr,frames,grouped):
    for f in frames:
        p=f['archive_path']
        data=pk.read(p) if f['source']=='PKLot' else cnr.extractfile(p).read()
        yield f,data,grouped[key(f)]

def run():
    frames=read(DATA/'frames.csv')
    rows=read(DATA/'manifest.csv')
    grouped=defaultdict(list)
    for r in rows:
        grouped[key(r)].append(r)
    with zipfile.ZipFile(DATA/'pk-index.zip') as pk,tarfile.open(CNR,'r:') as cnr,ThreadPoolExecutor(4) as pool:
        count=sum(pool.map(compare,tasks(pk,cnr,frames,grouped)))
    assert count==len(rows)
    dump('verified.json',dict(manifest=digest(DATA/'manifest.csv'),frames=len(frames),
                             pixel_matches=count,metadata_free=count))
    print(count,'verified')

if __name__=='__main__':run()
