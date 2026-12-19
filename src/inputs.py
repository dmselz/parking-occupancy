"""Pixel-verified, memory mapped data cache. Paths relative to project root."""
from pathlib import Path
import csv, json, hashlib, sys, os
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
import numpy as np
from protocol import audit_manifest, CFG
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'
SHA='20ff8d1532a877f68239dd539780221cdffa5098e0cd5b61d778cbcf77a07bad'
def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def manifest():
    p=DATA/'manifest.csv'
    if digest(p)!=SHA: raise ValueError('Manifest version mismatch')
    with p.open(encoding='utf8') as f: rows=list(csv.DictReader(f))
    audit_manifest(rows)
    return {s:[r for r in rows if r['split']==s] for s in ('train','val','test','external')}
def resize(im):
    return np.asarray(im.resize((CFG['size'],)*2,Image.Resampling.BILINEAR))
def loadone(r):
    with Image.open(DATA/r['image_path']) as im:
        if hashlib.sha256(im.tobytes()).hexdigest()!=r['sha256']: raise ValueError(r['image_path'])
        return resize(im)
def cached(split,rows):
    folder=ROOT/'tmp'/'rgb224'
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/f'{split}-{SHA}.npy'
    check=file.with_suffix('.sha256')
    if not (check.exists() and file.exists() and digest(file)==check.read_text()):
        temp=file.with_suffix('.partial')
        a=np.lib.format.open_memmap(temp,mode='w+',dtype=np.uint8,shape=(len(rows),CFG['size'],CFG['size'],3))
        with ThreadPoolExecutor(5) as pool:
            for start in range(0,len(rows),512):
                for i,x in enumerate(pool.map(loadone,rows[start:start+512]),start): a[i]=x
        a.flush()
        del a
        os.replace(temp,file)
        check.write_text(digest(file))
    return np.load(file,mmap_mode='r')
if __name__=='__main__':
    rows=manifest()
    for s in ('train','val'): print(s,cached(s,rows[s]).shape,flush=True)
