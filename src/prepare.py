"""Build source indices from the original archives and emit immutable crop files."""
from pathlib import Path
from datetime import date
import csv, io, json, hashlib, tarfile, zipfile, re, sys, math
from collections import Counter, defaultdict
from xml.etree import ElementTree as ET
from PIL import Image
from protocol import sample_frames, validation_days, audit_manifest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data'
RAW = DATA/'raw'
OUT = ROOT/'results/data'
PK = RAW/'PKLot.tar.gz'
CNR = RAW/'CNR-EXT_FULL_IMAGE_1000x750.tar'
def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False),encoding='utf8')
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def write_csv(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def index_pk():
    if PK.stat().st_size!=4898276304:
        raise ValueError('Incomplete PKLot')
    tmp = DATA/'pk-index.zip'
    counts=Counter()
    notes=[]
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED) as z, tarfile.open(PK,'r|gz',bufsize=2**20,stream=True) as tar:
        for m in tar:
            if not m.isfile():
                continue
            if m.name.lower().endswith(('.txt','.md')) or 'license' in m.name.lower():
                notes.append(m.name)
                if m.size<100000:
                    notes.append(tar.extractfile(m).read().decode('utf8','replace'))
            if m.name.startswith('PKLot/PKLot/'):
                counts[Path(m.name).suffix]+=1
                z.writestr(m.name,tar.extractfile(m).read())
    dump('pk-archive.json',dict(files=counts,notes=notes,sha256=digest(PK)))
    print(counts,flush=True)

def pk_frames(z):
    names=set(z.namelist())
    frames=[]
    counts=Counter()
    issues=[]
    corrections=Counter()
    files={p[:-4] for p in names if p.lower().endswith(('.jpg','.xml'))}
    for path in sorted(files):
        if not all(path+x in names for x in ('.jpg','.xml')):
            issues.append([path,'unpaired'])
            continue
        _,_,cam,weather,folder_day,frame=path.split('/')
        day=date.fromisoformat(frame[:10]).isoformat()
        if folder_day!=day:
            corrections[f'{cam}/{weather}/{folder_day} -> {day}']+=1
        cam={'PUCPR':'PUC'}.get(cam,cam)
        try:
            root=ET.fromstring(z.read(path+'.xml'))
        except ET.ParseError:
            issues.append([path,'invalid XML'])
            continue
        n=0
        for space in root.findall('space'):
            if space.get('occupied') not in ('0','1'):
                counts['missing_label']+=1
                continue
            pts=[(int(p.get('x')),int(p.get('y'))) for p in space.findall('contour/point')]
            if len(set(pts))<3:
                counts['degenerate']+=1
                continue
            n+=1
        counts['valid_labels']+=n
        if n:
            frames.append(dict(source='PKLot',camera_id=cam,day=day,frame_id=frame,
                              weather=weather,n=n,path=path))
        else:
            issues.append([path,'no valid places'])
    val=validation_days(f['day'] for f in frames if f['camera_id']!='PUC')
    groups=defaultdict(list)
    for f in frames:
        split='test' if f['camera_id']=='PUC' else 'val' if f['day'] in val else 'train'
        groups[split].append(f)
    dump('pk-index.json',dict(archive_frames=len(files),date_corrections=corrections,counts=counts,issues=issues,
         eligible={k:len(v) for k,v in groups.items()},val_days=sorted(val)))
    return {k:sample_frames(groups[k],n) for k,n in [('train',18000),('val',4500),('test',7500)]}

def cnr_frames(t):
    boxes={}
    images={}
    for m in t:
        if m.name.endswith('.csv'):
            cam=f"{int(re.search(r'camera(\d+)',m.name).group(1)):02d}"
            for row in csv.DictReader(io.StringIO(t.extractfile(m).read().decode('utf-8-sig'))):
                x,y,w,h=[int(row[k]) for k in ('X','Y','W','H')]
                a,b,c,d=x*1000//2592,y*750//1944,math.ceil((x+w)*1000/2592),math.ceil((y+h)*750/1944)
                boxes[cam,row['SlotId']]=[[a,b],[c,b],[c,d],[a,d]]
        elif m.name.endswith('.jpg'):
            cam=f"{int(re.search(r'camera(\d+)',m.name).group(1)):02d}"
            dt=Path(m.name).stem
            images[cam,dt[:-2]+'.'+dt[-2:]]=m.name
    assert len(boxes)==320, len(boxes)
    grouped=defaultdict(list)
    with (ROOT/'tmp/cnr.csv').open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if not r['image_url'].startswith('CNR-EXT/'):
                continue
            key=(r['camera'],r['datetime'],r['weather'])
            slot=r['slot_id']
            grouped[key].append((slot,r['occupancy'],boxes[r['camera'],slot]))
    frames=[]
    missing=[]
    for (cam,dt,w),places in grouped.items():
        if (cam,dt) not in images:
            missing.append((cam,dt))
            continue
        frames.append(dict(source='CNR-EXT',camera_id=cam,day=dt[:10],frame_id=dt,weather=w,
                           n=len(places),path=images[cam,dt],places=places))
    dump('cnr-index.json',dict(available=len(images),matched=len(frames),missing=missing,unlabelled=len(images)-len(frames),boxes=len(boxes),
          labels=sum(f['n'] for f in frames),sha256=digest(CNR),csv_sha256=digest(ROOT/'tmp/cnr.csv')))
    return {'external':sample_frames(frames,5000)}

def fingerprint(im):
    pixels=im.convert('L').resize((9,8),Image.Resampling.LANCZOS).tobytes()
    bits=''.join('1' if pixels[i]>pixels[i+1] else '0' for i in range(72) if i%9!=8)
    return hashlib.sha256(im.tobytes()).hexdigest(),f'{int(bits,2):016x}'

def crop(groups,archive,tag):
    rows=[]
    overview=[]
    excluded=Counter()
    for split,frames in groups.items():
        folder=DATA/'images'/split
        folder.mkdir(exist_ok=True,parents=True)
        for f in frames:
            base=f['path']
            if tag=='pk':
                buf=archive.read(base+'.jpg')
                root=ET.fromstring(archive.read(base+'.xml'))
                places=[(s.get('id'),s.get('occupied'),[[int(p.get('x')),int(p.get('y'))] for p in s.findall('contour/point')]) for s in root.findall('space')]
            else:
                buf=archive.extractfile(base).read()
                places=f['places']
            im=Image.open(io.BytesIO(buf)).convert('RGB')
            assert im.size==((1280,720) if tag=='pk' else (1000,750))
            sha,dh=fingerprint(im)
            prefix=f["camera_id"]+'_'+f["frame_id"]
            common={k:f[k] for k in ('source','camera_id','day','frame_id','weather')}
            common['split']=split
            n=0
            for slot,label,points in places:
                if label not in ('0','1'):
                    excluded['missing_label']+=1
                    continue
                if len({tuple(p) for p in points})<3:
                    excluded['invalid_polygon']+=1
                    continue
                xs,ys=zip(*points)
                rect=[max(0,min(xs)),max(0,min(ys)),min(im.width,max(xs)),min(im.height,max(ys))]
                if rect[2]<=rect[0] or rect[3]<=rect[1]:
                    excluded['empty']+=1
                    continue
                assert re.fullmatch(r'[0-9A-Za-z_.-]+',prefix+slot)
                dest=folder/(prefix+'_'+slot+'.png')
                patch=im.crop(rect)
                patch.info.clear()
                patch.save(dest,compress_level=1)
                pixel_hash=hashlib.sha256(patch.tobytes()).hexdigest()
                rows.append(dict(**common,space_id=slot,polygon=json.dumps(points,separators=(',',':')),
                    bbox=json.dumps(rect),image_path=dest.relative_to(DATA).as_posix(),label=label,sha256=pixel_hash))
                n+=1
            overview.append(dict(**common,archive_path=base+('.jpg' if tag=='pk' else ''),
                                 n=n,sha256=sha,dhash=dh))
    write_csv(DATA/(tag+'-rows.csv'),rows)
    write_csv(DATA/(tag+'-frames.csv'),overview)
    dump(tag+'-selected.json',dict(frames=len(overview),places=len(rows),excluded=excluded))
    print(tag,len(overview),len(rows),excluded,flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    if 'index' in sys.argv:
        index_pk()
    if 'pk' in sys.argv:
        with zipfile.ZipFile(DATA/'pk-index.zip') as archive:
            crop(pk_frames(archive),archive,'pk')
    if 'cnr' in sys.argv:
        with tarfile.open(CNR,'r:') as archive:
            crop(cnr_frames(archive),archive,'cnr')

