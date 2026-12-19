"""Inference on decoded frames with known bounding boxes. Use seed 17."""
import argparse, io, zipfile, time, json
from pathlib import Path
from PIL import Image,ImageDraw
from collections import defaultdict
import torch
import numpy as np
from inputs import ROOT,DATA,manifest,digest,resize
from experiment import init,load_model,tensor,read,save
from metrics import records,write
from protocol import order
BASE=ROOT/'results/runs'

def selected(key):
    frozen=read(BASE/'frozen.json')
    assert len(frozen)==9
    info=frozen[key+'-17']
    path=BASE/(key+'-17')/'best.pt'
    assert digest(path)==info['weights']
    return load_model(key,path),info['threshold']

@torch.inference_mode()
def classify(model,t,im,boxes):
    x=tensor(np.stack([resize(im.crop(box)) for box in boxes]))
    with torch.autocast('cuda',dtype=torch.float16):
        p=model(x).float().softmax(1)[:,1]
    return (p>=t).cpu().tolist()

def examples():
    val=manifest()['val']
    by_frame=defaultdict(list)
    for r in val:
        if r['camera_id']=='UFPR04':by_frame[r['frame_id']].append(r)
    frames=[r for r in records(DATA/'frames.csv') if r['camera_id']=='UFPR04' and r['split']=='val' and int(r['n'])==28]
    frames.sort(key=lambda f:order(f['source'],f['camera_id'],f['day'],f['frame_id']))
    result=[]
    with zipfile.ZipFile(DATA/'pk-index.zip') as archive:
        for f in frames[:100]:
            im=Image.open(io.BytesIO(archive.read(f['archive_path']))).convert('RGB')
            rows=by_frame[f['frame_id']]
            assert len(rows)==28
            result.append((f['frame_id'],im,[json.loads(r['bbox']) for r in rows]))
    return result

def benchmark():
    samples=examples()
    raw=[]
    summary=[]
    for key in ('v3','v4','tiny'):
        model,t=selected(key)
        for n in (1,28):
            values=[]
            for i in range(-20,100):
                fid,im,boxes=samples[i%len(samples)]
                torch.cuda.synchronize()
                start=time.perf_counter()
                labels=classify(model,t,im,boxes[:n])
                torch.cuda.synchronize()
                ms=(time.perf_counter()-start)*1000
                if i>=0:
                    values.append(ms)
                    raw.append(dict(model=key,places=n,iteration=i,frame_id=fid,ms=ms))
            summary.append(dict(model=key,places=n,median_ms=np.median(values),p95_ms=np.percentile(values,95)))
        del model
    write(BASE/'tables/latency_raw.csv',raw)
    write(BASE/'tables/latency.csv',summary)

def demo(args):
    model,t=selected(args.model)
    if args.image:
        if not args.boxes: raise ValueError('Provide --boxes JSON')
        im=Image.open(args.image).convert('RGB')
        boxes=read(args.boxes)
    else:
        _,im,boxes=examples()[0]
    labels=classify(model,t,im,boxes)
    draw=ImageDraw.Draw(im)
    for rect,label in zip(boxes,labels):
        draw.rectangle(rect,outline='#ef522a' if label else '#13d8aa',width=3)
    im.save(args.output)
    print('free',labels.count(False),'occupied',sum(labels))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--benchmark',action='store_true')
    p.add_argument('--image')
    p.add_argument('--boxes',type=Path)
    p.add_argument('--model',default='v4',choices=['v3','v4','tiny'])
    p.add_argument('--output',default='demo.png')
    args=p.parse_args()
    init()
    if args.benchmark:benchmark()
    else:demo(args)

