"""Read saved predictions and recompute all statistics without loading networks."""
import csv,json,sys,statistics
from collections import defaultdict
from inputs import ROOT,manifest,digest
from protocol import macro_f1,CFG

def records(path):
    with path.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))

def write(path,rows):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def measures(entries):
    cm=[[0,0],[0,0]]
    for y,p in entries: cm[y][p]+=1
    (tn,fp),(fn,tp)=cm
    m=dict(n=len(entries),tn=tn,fp=fp,fn=fn,tp=tp,accuracy=(tp+tn)/len(entries))
    m['missing_denominator']=''
    def ratio(a,b,k):
        if b:return a/b
        m['missing_denominator']+=k+' '
        return 0.
    for i in [0,1]:
        m[f'precision_{i}']=ratio(cm[i][i],cm[0][i]+cm[1][i],f'precision_{i}')
        m[f'recall_{i}']=ratio(cm[i][i],sum(cm[i]),f'recall_{i}')
    m['false_free_rate']=ratio(fn,fn+tp,'false_free_rate')
    m['macro_f1']=macro_f1([y for y,p in entries],[p for y,p in entries],.5)
    return m

def main(smoke):
    base=ROOT/'results'/('smoke4' if smoke else 'runs')
    out=base/'tables'
    out.mkdir(exist_ok=True)
    data=manifest()
    if smoke:
        frozen={p.parent.name:json.loads(p.read_text()) for p in base.glob('*/selection.json')}
    else:
        done=json.loads((base/'evaluated.json').read_text())
        assert done['frozen']==digest(base/'frozen.json')
        frozen=json.loads((base/'frozen.json').read_text())
        assert set(frozen)=={f'{k}-{s}' for k in CFG['models'] for s in CFG['seeds']}
    result=[]
    diffs=[]
    for name,info in frozen.items():
        scores={}
        for split in (['val'] if smoke else ['val','test','external']):
            metadata={r['image_path']:r for r in data[split]}
            groups=defaultdict(list)
            for r in records(base/name/(split+'.csv')):
                meta=metadata.pop(r['image_path'])
                y,p=int(r['label']),int(r['predicted'])
                assert y==int(meta['label']) and p==int(float(r['probability'])>=info['threshold'])
                for field in ('overall','weather','camera_id'):
                    groups[(field,meta.get(field,'all'))].append((y,p))
            if not smoke: assert not metadata
            for (field,val),examples in groups.items():
                metrics=measures(examples)
                result.append(dict(model=info['model'],seed=info['seed'],split=split,field=field,group=val,**metrics))
                if field=='overall':scores[split]=metrics['macro_f1']
        assert abs(scores['val']-info['score_tuned'])<1e-10
        if not smoke:
            diffs.append(dict(model=info['model'],seed=info['seed'],**scores,
                         external_minus_test=scores['external']-scores['test']))
    write(out/'per_run.csv',result)
    if smoke:return
    write(out/'transfer.csv',diffs)
    grouped=defaultdict(list)
    for r in result: grouped[r['model'],r['split'],r['field'],r['group']].append(r)
    summary=[]
    for (model,split,field,group),items in grouped.items():
        assert len(items)==3 and len({x['n'] for x in items})==1
        row=dict(model=model,split=split,field=field,group=group,n=items[0]['n'])
        for k in ('macro_f1','accuracy','false_free_rate','precision_0','precision_1','recall_0','recall_1'):
            values=[r[k] for r in items]
            row[k+'_mean']=statistics.mean(values)
            row[k+'_sd']=statistics.stdev(values)
        summary.append(row)
    write(out/'summary.csv',summary)
if __name__=='__main__':
    main('--smoke' in sys.argv)
