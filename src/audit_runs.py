"""Independent audit of saved scores, thresholds, input metadata and timings."""
import hashlib, json, csv, itertools
from pathlib import Path
import numpy as np
from collections import Counter, defaultdict
from datetime import date

root=Path(__file__).resolve().parents[1]
runs=root/'results/runs'
tables=runs/'tables'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csvrows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def close(x,y):assert np.isclose(float(x),float(y),atol=1e-12,rtol=0),(x,y)
def calc(y,z):
    a,b,c,d=np.bincount(y*2+z,minlength=4).tolist()
    f=(a/max(1,2*a+b+c)+d/max(1,2*d+b+c))
    return dict(n=len(y),tn=a,fp=b,fn=c,tp=d,macro_f1=f,accuracy=(a+d)/len(y),
        precision_0=a/max(a+c,1),recall_0=a/max(a+b,1),precision_1=d/max(d+b,1),
        recall_1=d/max(d+c,1),false_free_rate=c/max(c+d,1))
def save(name,rows):
    with (tables/name).open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

env=read(runs/'environment.json')
assert sha(root/'data/manifest.csv')==env['manifest']
assert sha(root/'protocol.json')==env['protocol']
for name,h in env['code'].items():assert sha(root/'src'/name)==h
assert sha(runs/'frozen.json')==read(runs/'evaluated.json')['frozen']
fixed=read(runs/'frozen.json')
assert set(fixed)=={f'{k}-{s}' for k in ('v3','v4','tiny') for s in [17,42,2026]}
meta=defaultdict(dict)
for r in csvrows(root/'data/manifest.csv'):meta[r['split']][r['image_path']]=r
fields=['model','seed','split','field','group']
reference={tuple(r[x] for x in fields):r for r in csvrows(tables/'per_run.csv')}
summary=defaultdict(list)
votes=defaultdict(list)
details=[]
thresholds=[]
cross={}
seen=0
for name,info in fixed.items():
    folder=runs/name
    assert sha(folder/'best.pt')==info['weights'] and read(folder/'selection.json')==info
    epochs=[json.loads(line) for line in (folder/'epochs.jsonl').read_text().splitlines()]
    assert max(epochs,key=lambda x:x['val_macro_f1'])['epoch']==info['epoch']
    assert len(epochs)==info['epochs'] and (len(epochs)==10 or len(epochs)-info['epoch']==3)
    for s in ('val','test','external'):
        pred=csvrows(folder/(s+'.csv'))
        paths=[r['image_path'] for r in pred]
        assert len(paths)==len(set(paths))==len(meta[s]) and set(paths)==set(meta[s])
        seen+=len(paths)
        y=np.array([int(meta[s][p]['label']) for p in paths])
        assert (y==[int(r['label']) for r in pred]).all()
        pr=np.array([float(r['probability']) for r in pred])
        assert np.all((pr>=0)&(pr<=1))
        z=(pr>=info['threshold']).astype(int)
        assert (z==[int(r['predicted']) for r in pred]).all()
        if s=='val':
            t=max(range(5,96),key=lambda i:(calc(y,pr>=i/100)['macro_f1'],-abs(50-i),-i))
            close(info['threshold'],t/100)
            close(info['score_050'],calc(y,pr>=.5)['macro_f1'])
            close(info['score_tuned'],calc(y,z)['macro_f1'])
        else:
            for path,v in zip(paths,z):votes[path].append(int(v))
            alt=calc(y,pr>=.5)
            thresholds.append(dict(run=name,split=s,threshold=info['threshold'],actual=calc(y,z)['macro_f1'],fixed_050=alt['macro_f1']))
        for field in ('overall','weather','camera_id'):
            g=np.array([meta[s][p].get(field,'all') for p in paths])
            for group in np.unique(g):
                ix=g==group
                stats=calc(y[ix],z[ix])
                key=info['model'],str(info['seed']),s,field,group
                row=reference.pop(key)
                for k,v in stats.items():close(v,row[k])
                if field=='overall':cross[name,s]=stats['macro_f1']
                summary[info['model'],s,field,group].append(stats)
assert not reference
for row in csvrows(tables/'transfer.csv'):
    name=row['model']+'-'+row['seed']
    for s in meta.keys()-{'train'}:close(cross[name,s],row[s])
    close(cross[name,'external']-cross[name,'test'],row['external_minus_test'])
for row in csvrows(tables/'summary.csv'):
    key=tuple(row[k] for k in ('model','split','field','group'))
    items=summary.pop(key)
    assert len(items)==3
    for k in ('macro_f1','accuracy','precision_0','precision_1','recall_0','recall_1','false_free_rate'):
        vals=[x[k] for x in items]
        close(row[k+'_mean'],np.mean(vals));close(row[k+'_sd'],np.std(vals,ddof=1))
    if row['split']!='val':
        details.append(dict(model=key[0],split=key[1],field=key[2],group=key[3],n=items[0]['n'],
            free=items[0]['tn']+items[0]['fp'],occupied=items[0]['tp']+items[0]['fn'],
            f1_pct=round(float(row['macro_f1_mean'])*100,3),sd_pp=round(float(row['macro_f1_sd'])*100,3),
            fn_mean=round(np.mean([x['fn'] for x in items]),2),fp_mean=round(np.mean([x['fp'] for x in items]),2)))
assert not summary
timings=csvrows(tables/'latency_raw.csv')
assert len(timings)==600
expected=[]
for r in csvrows(tables/'latency.csv'):
    sub=[x for x in timings if x['places']==r['places'] and x['model']==r['model']]
    assert [int(x['iteration']) for x in sub]==list(range(100))
    ids=[x['frame_id'] for x in sub]
    if not expected:expected=ids
    assert ids==expected and len(set(ids))==62
    vals=[float(x['ms']) for x in sub]
    close(r['median_ms'],np.median(vals));close(r['p95_ms'],np.percentile(vals,95))
hard=[]
for s in ('test','external'):
    for path,r in meta[s].items():
        assert len(votes[path])==9
        errors=sum(x!=int(r['label']) for x in votes[path])
        if errors==9:hard.append({k:r[k] for k in ['split','camera_id','weather','space_id','label','image_path']})
save('consensus_errors.csv',hard)
save('groups.csv',details)
save('threshold_check.csv',thresholds)
report=dict(predictions=seen,runs=len(fixed),epochs=sum(x['epochs'] for x in fixed.values()),
    timings=len(timings),groups=len(details),consensus_errors=dict(Counter(r['split']+'-label'+r['label'] for r in hard)),
    manifest=env['manifest'],frozen=sha(runs/'frozen.json'))
(tables/'audit.json').write_text(json.dumps(report,indent=2))
print(report)
# Exploratory diagnostics, never used for checkpoint or threshold selection.
checks=[]
for split,col,value in [('test','frame_id','2012-09-14_15_46_27'),('external','camera_id','01')]:
    for name in fixed:
        pred=csvrows(runs/name/(split+'.csv'))
        mask=np.array([meta[split][r['image_path']][col]!=value for r in pred])
        y=np.array([int(r['label']) for r in pred])
        z=np.array([int(r['predicted']) for r in pred])
        checks.append(dict(run=name,split=split,omitted=value,original=calc(y,z)['macro_f1'],
                           without_group=calc(y[mask],z[mask])['macro_f1'],n_retained=int(mask.sum())))
save('sensitivity.csv',checks)
for split in ('test','external'):
    for model in ('v3','v4','tiny'):
        print(split,model,np.mean([r['without_group'] for r in checks if r['split']==split and r['run'].startswith(model)]))
for r in csvrows(tables/'gradcam.csv'):
    for model in ('v3','v4','tiny'):
        p=next(x for x in csvrows(runs/(model+'-17')/(r['split']+'.csv')) if x['image_path']==r['image_path'])
        assert p['predicted']==r[model] and r['label']==p['label']
