"""Recompute the aggregate table from probabilities using only Python 3.13."""
from pathlib import Path
import csv,json,statistics,math
base=Path(__file__).resolve().parents[1]/'results/runs'
def metrics(labels,probs,t):
    bins=[0]*4
    for y,p in zip(labels,probs,strict=True):
        if y not in (0,1) or not 0<=p<=1:raise ValueError((y,p))
        bins[y*2+int(p>=t)]+=1
    a,b,c,d=bins
    return dict(macro_f1=a/max(1,2*a+b+c)+d/max(1,2*d+b+c),
        accuracy=(a+d)/sum(bins),false_free_rate=c/max(1,c+d),
        recall_0=a/max(1,a+b),recall_1=d/max(1,c+d),
        precision_0=a/max(1,a+c),precision_1=d/max(1,b+d))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def main():
    frozen=json.loads((base/'frozen.json').read_text())
    target={(r['model'],r['split']):r for r in rows(base/'tables/summary.csv') if r['field']=='overall'}
    n=0
    for s in ('val','test','external'):
        ref=None
        for model in ('v3','v4','tiny'):
            result=[]
            row=target[model,s]
            for seed in (17,42,2026):
                key=f'{model}-{seed}'
                t=frozen[key]['threshold']
                records=rows(base/key/(s+'.csv'))
                ids=[(r['image_path'],int(r['label'])) for r in records]
                if ref is None:ref=ids
                if ids!=ref or len(set(x for x,y in ids))!=len(ids) or len(ids)!=int(row['n']):raise ValueError(key)
                probs=[float(r['probability']) for r in records]
                if any(int(r['predicted'])!=int(p>=t) for r,p in zip(records,probs)):raise ValueError(key)
                result.append(metrics([y for x,y in ids],probs,t))
                n+=len(ids)
            for k in result[0]:
                v=[r[k] for r in result]
                for suffix,f in [('_mean',statistics.mean),('_sd',statistics.stdev)]:
                    if abs(float(row[k+suffix])-f(v))>1e-12:raise ValueError((model,s,k))
            print(model,s,row['macro_f1_mean'])
    print(n,'predictions OK')
if __name__=='__main__':main()
