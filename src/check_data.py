"""Audit pixels, frame isolation and the final table. No neural predictions."""
from prepare import *
import itertools,random
import numpy as np
from PIL import ImageDraw, ImageFont, ImageOps

def read(p):
    with p.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))

def key(r):
    return r['source'],r['camera_id'],r['frame_id']

def summary(rows):
    return dict(n=len(rows),frames=len({key(r) for r in rows}),
                days=len({r['day'] for r in rows}),cameras=sorted({r['camera_id'] for r in rows}),
                labels=dict(Counter(r['label'] for r in rows)),
                weather=dict(Counter(r['weather'] for r in rows)),
                unique_pixels=len({r['sha256'] for r in rows}))

def source_image(f,pk,cnr):
    p=f['archive_path']
    b=pk.read(p) if f['source']=='PKLot' else cnr.extractfile(p).read()
    return Image.open(io.BytesIO(b)).convert('RGB')

def pairs(frames):
    matches=[]
    cache={}
    with zipfile.ZipFile(DATA/'pk-index.zip') as pk,tarfile.open(CNR,'r:') as cnr:
        def small(f):
            if key(f) not in cache:
                im=source_image(f,pk,cnr)
                cache[key(f)]=np.asarray(im.resize((160,120)),dtype=np.int16)
            return cache[key(f)]
        for a,b in itertools.combinations(frames,2):
            if a['split']==b['split']:
                continue
            distance=(int(a['dhash'],16)^int(b['dhash'],16)).bit_count()
            if distance>4:
                continue
            mae=np.abs(small(a)-small(b)).mean()
            matches.append(dict(a=a['archive_path'],b=b['archive_path'],distance=distance,
                                mean_absolute_difference=round(float(mae),4)))
    matches.sort(key=lambda r:r['mean_absolute_difference'])
    if matches:
        write_csv(OUT/'similar.csv',matches)
        lookup={r['archive_path']:r for r in frames}
        with zipfile.ZipFile(DATA/'pk-index.zip') as pk,tarfile.open(CNR,'r:') as cnr:
            for start in range(0,len(matches),24):
                group=matches[start:start+24]
                page=Image.new('RGB',(960,100*math.ceil(len(group)/3)),'white')
                for i,m in enumerate(group):
                    for j,k in enumerate(('a','b')):
                        im=source_image(lookup[m[k]],pk,cnr)
                        page.paste(im.resize((150,90)),(320*(i%3)+j*152,100*(i//3)))
                page.save(OUT/f'pairs-{start//24:03}.jpg',quality=90)
    return len(matches)

def sheet(rows):
    rng=random.Random(1729)
    cams=sorted({r['camera_id'] for r in rows})
    page=Image.new('RGB',(920,90*len(cams)+35),'#f4f6fb')
    draw=ImageDraw.Draw(page)
    font=ImageFont.truetype('arial.ttf',16)
    draw.text((90,6),'0   FREE',font=font,fill='#076356')
    draw.text((510,6),'1   OCCUPIED',font=font,fill='#183962')
    selected=[]
    for i,cam in enumerate(cams):
        y=33+90*i
        draw.text((5,y+30),cam,font=font,fill='#183962')
        for label in ('0','1'):
            sub=[r for r in rows if r['camera_id']==cam and r['label']==label]
            for j,r in enumerate(rng.sample(sub,min(4,len(sub)))):
                with Image.open(DATA/r['image_path']) as im:
                    page.paste(ImageOps.pad(im,(98,82),color='white'),(85+420*int(label)+102*j,y))
                selected.append(r)
    page.save(OUT/'examples.jpg',quality=94)
    write_csv(OUT/'examples.csv',selected)

def main():
    rows=read(DATA/'pk-rows.csv')+read(DATA/'cnr-rows.csv')
    frames=read(DATA/'pk-frames.csv')+read(DATA/'cnr-frames.csv')
    assert all(f["day"]==f["frame_id"][:10] and date.fromisoformat(f["day"]) for f in frames)
    assert len(set(map(key,frames)))==len(frames)
    assert sum(int(f['n']) for f in frames)==len(rows)
    assert len({r['image_path'] for r in rows})==len(rows)
    labels=audit_manifest(rows)
    for items,kind in [(frames,'frames'),(rows,'crops')]:
        hashes=defaultdict(list)
        for r in items:
            hashes[r['sha256']].append(r)
        dup=[v for v in hashes.values() if len(v)>1]
        dump('duplicates-'+kind+'.json',dup)
        print(kind,'duplicate groups',len(dup),flush=True)
        if any(len({r['split'] for r in v})>1 for v in dup):
            raise ValueError('cross-split identical pixels')
    near=pairs(frames)
    stats={}
    dist=[]
    for s in ('train','val','test','external'):
        sub=[r for r in rows if r['split']==s]
        stats[s]=summary(sub)
        for cam in sorted({r['camera_id'] for r in sub}):
            x=summary([r for r in sub if r['camera_id']==cam])
            dist.append(dict(split=s,camera=cam,days=x['days'],frames=x['frames'],free=x['labels'].get('0',0),
                        occupied=x['labels'].get('1',0),total=x['n']))
    write_csv(OUT/'distribution.csv',dist)
    sheet(rows)
    write_csv(DATA/'manifest.csv',rows)
    write_csv(DATA/'frames.csv',frames)
    dump('report.json',dict(version='1.0',manifest_sha256=digest(DATA/'manifest.csv'),frames_sha256=digest(DATA/'frames.csv'),
         total=summary(rows),public=summary([r for r in rows if r['source']=='PKLot']),splits=stats,
         near_pairs=near,benchmark_frames=sum(f['split']=='val' and f['camera_id']=='UFPR04' and int(f['n'])==28 for f in frames)))
    print('near pairs',near,'labels',labels)

if __name__=='__main__':main()
