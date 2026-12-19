"""Run smoke validation, or the pre-registered nine fits and then held-out evaluation."""
import gc, random, time, platform, traceback, shutil
from datetime import datetime
import torch, torchvision, timm
from inputs import ROOT, SHA, CFG, cached, manifest, digest
from protocol import validation_threshold, macro_f1
from models import build
import json,csv,sys
import numpy as np

def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    temp.replace(path)
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def log(*args):
    print(datetime.now().isoformat(timespec='seconds'),*args,flush=True)
def tensor(a):
    x=torch.from_numpy(np.require(a,requirements=['C','W'])).to('cuda').permute(0,3,1,2).float()
    return x.div_(255).sub_(mean).div_(std)
def init():
    global mean,std
    torch.set_num_threads(4)
    mean,std=[torch.tensor(CFG[k],device='cuda')[None,:,None,None] for k in ('mean','std')]
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
def load_model(key,path):
    m,_=build(key)
    m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    return m.to('cuda',memory_format=torch.channels_last).eval()
@torch.inference_mode()
def predict(m,images):
    m.eval()
    out=[]
    with torch.autocast('cuda',dtype=torch.float16):
        for i in range(0,len(images),32):
            out.append(m(tensor(images[i:i+32])).float().softmax(1)[:,1])
    p=torch.cat(out).cpu().tolist()
    if not np.isfinite(p).all():raise ValueError('Non-finite probability')
    return p
def write_preds(path,rows,probs,t):
    with path.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['image_path','label','probability','predicted'])
        for r,p in zip(rows,probs,strict=True):w.writerow([r['image_path'],r['label'],p,int(p>=t)])
def fit(base,key,seed,rows,arrays,smoke):
    folder=base/f'{key}-{seed}'
    if (folder/'selection.json').exists():
        info=read(folder/'selection.json')
        assert digest(folder/'best.pt')==info['weights']
        return info
    if folder.exists():
        folder.rename(base/(folder.name+'-interrupted-'+datetime.now().strftime('%Y%m%d%H%M%S')))
    folder.mkdir()
    seed_all(seed)
    m,pre=build(key)
    m=m.to('cuda',memory_format=torch.channels_last)
    opt=torch.optim.AdamW(m.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'],fused=True)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    batch=CFG['batch']
    acc=CFG['accumulation']
    group=batch*acc
    epochs=1 if smoke else CFG['epochs']
    n=len(arrays['train'])//group*group
    y=torch.tensor([int(r['label']) for r in rows['train']],device='cuda')
    val_y=[int(r['label']) for r in rows['val']]
    best=-1
    best_epoch=0
    torch.cuda.reset_peak_memory_stats()
    log('training',key,seed,n)
    save(folder/'config.json',dict(model=key,seed=seed,pretrained=pre,manifest=SHA,config=CFG,smoke=smoke))
    for epoch in range(1,epochs+1):
        m.train()
        start=time.perf_counter()
        rng=np.random.default_rng([seed,epoch])
        idx=rng.permutation(len(arrays['train']))[:n]
        flips=rng.random(n)<0.5
        yy=y[torch.from_numpy(idx).to('cuda')]
        losses=[]
        for i in range(0,n,group):
            a=arrays['train'][idx[i:i+group]]
            flip=flips[i:i+group]
            a[flip]=a[flip,:,::-1,:]
            x=tensor(a)
            opt.zero_grad(set_to_none=True)
            for j in range(0,group,batch):
                with torch.autocast('cuda',dtype=torch.float16):
                    loss=torch.nn.functional.cross_entropy(m(x[j:j+batch]),yy[i+j:i+j+batch])
                losses.append(loss.detach())
                scaler.scale(loss/acc).backward()
            scaler.step(opt)
            scaler.update()
        train_loss=torch.stack(losses).mean().item()
        if not np.isfinite(train_loss): raise ValueError('Non-finite loss')
        p=predict(m,arrays['val'])
        score=macro_f1(val_y,p,.5)
        if score>best:
            best=score
            best_epoch=epoch
            torch.save(m.state_dict(),folder/'next.pt')
            (folder/'next.pt').replace(folder/'best.pt')
        record=dict(epoch=epoch,loss=train_loss,val_macro_f1=score,seconds=round(time.perf_counter()-start,2),
                    peak_MiB=round(torch.cuda.max_memory_allocated()/2**20,1),scale=scaler.get_scale())
        with (folder/'epochs.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
        log(key,seed,record)
        if epoch-best_epoch>=CFG['patience']:break
    del opt,m
    m=load_model(key,folder/'best.pt')
    p=predict(m,arrays['val'])
    threshold=validation_threshold(val_y,p)
    write_preds(folder/'val.csv',rows['val'],p,threshold)
    info=dict(model=key,seed=seed,epoch=best_epoch,epochs=epoch,threshold=threshold,
              score_050=best,score_tuned=macro_f1(val_y,p,threshold),weights=digest(folder/'best.pt'))
    save(folder/'selection.json',info)
    return info
def main(smoke):
    init()
    base=ROOT/'results'/('smoke4' if smoke else 'runs')
    base.mkdir(exist_ok=True,parents=True)
    rows=manifest()
    code={n:digest(ROOT/'src'/n) for n in ('experiment.py','inputs.py','models.py','protocol.py')}
    env=dict(protocol=digest(ROOT/'protocol.json'),code=code,manifest=SHA,smoke=smoke,
             torch=str(torch.__version__),torchvision=torchvision.__version__,cuda=torch.version.cuda,
             device=torch.cuda.get_device_name(),python=platform.python_version(),timm=timm.__version__,numpy=np.__version__)
    if (base/'environment.json').exists():assert read(base/'environment.json')==env
    save(base/'environment.json',env)
    arrays={}
    for s in ('train','val'):
        a=cached(s,rows[s])
        if smoke:
            indices=np.random.default_rng(42).choice(len(a),128,replace=False)
            a=a[indices]
            rows[s]=[rows[s][i] for i in indices]
        arrays[s]=a
    selected={}
    for seed in CFG['seeds'][:1 if smoke else 3]:
        for key in CFG['models']:
            selected[f'{key}-{seed}']=fit(base,key,seed,rows,arrays,smoke)
            gc.collect()
            torch.cuda.empty_cache()
    if smoke:
        log('smoke complete',len(selected))
        return
    assert len(selected)==9
    frozen=base/'frozen.json'
    if frozen.exists():assert read(frozen)==selected
    else:save(frozen,selected)
    del arrays
    log('frozen',digest(frozen))
    for s in ('test','external'):
        data=cached(s,rows[s])
        for name,info in selected.items():
            folder=base/name
            assert digest(folder/'best.pt')==info['weights']
            model=load_model(info['model'],folder/'best.pt')
            probs=predict(model,data)
            write_preds(folder/(s+'.csv'),rows[s],probs,info['threshold'])
            log('evaluated',s,name,len(probs))
            del model
    save(base/'evaluated.json',dict(frozen=digest(frozen),completed=datetime.now().isoformat()))
if __name__=='__main__':
    if sys.argv[1:] not in (['smoke'],['run']):raise SystemExit('Specify smoke or run')
    main(sys.argv[1]=='smoke')
