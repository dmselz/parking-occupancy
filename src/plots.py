"""Grad-CAM for predicted classes and confusion matrices for the fixed seed 17."""
from PIL import Image,ImageDraw,ImageFont
import numpy as np
import torch
from metrics import records,write
from inference import BASE,selected
from inputs import ROOT,DATA,resize,manifest
from experiment import init,tensor
FIG=ROOT/'figures'
NAMES={'v3':'MobileNetV3-Small','v4':'MobileNetV4-Conv-S','tiny':'ConvNeXt-Tiny'}
font=ImageFont.truetype('arial.ttf',18)
bold=ImageFont.truetype('arialbd.ttf',21)
def heatmap(m,key,im,cls):
    layer=m.blocks[-1] if key=='v4' else m.features[-1]

    act=[]
    hook=layer.register_forward_hook(lambda module,inputs,output:act.append(output))
    try:
        x=tensor(resize(im)[None])
        scores=m(x)
        grad=torch.autograd.grad(scores[0,cls],act[0])[0]
        cam=(grad.mean((2,3),keepdim=True)*act[0]).sum(1).relu()
        heat=cam[0].detach().cpu().numpy()
    finally: hook.remove()
    peak=float(heat.max())
    a=np.asarray(Image.fromarray(heat/max(peak,1e-12)).resize((224,224),Image.Resampling.BILINEAR))
    base=np.array(resize(im),dtype=float)
    color=np.stack([255*np.ones_like(a),190*(1-a),55*(1-a)],2)
    alpha=.72*a[:,:,None]
    return Image.fromarray((base*(1-alpha)+color*alpha).astype(np.uint8)),peak

def matrices():
    page=Image.new('RGB',(1020,690),'white')
    d=ImageDraw.Draw(page)
    rows=records(BASE/'tables/per_run.csv')
    d.text((24,12),'Строки — истинный класс, столбцы — прогноз. 0 — свободно, 1 — занято. Seed 17.',font=font,fill='#143353')
    for j,key in enumerate(NAMES):
        x=j*340+55
        d.text((x,52),NAMES[key],font=bold,fill='#143353')
        for k,split in enumerate(['test','external']):
            y=135+k*296
            row=next(r for r in rows if r['field']=='overall' and r['split']==split and r['seed']=='17' and r['model']==key)
            d.text((x,y-50),['PKLot · PUC','CNR-EXT'][k],font=font,fill='#143353')
            for i,n in enumerate(['tn','fp','fn','tp']):
                a,b=divmod(i,2)
                xx=x+b*120
                yy=y+a*110
                d.rectangle((xx,yy,xx+116,yy+106),fill='#cbe9e4' if a==b else '#ffe1cc')
                d.text((xx+58,yy+53),row[n],font=bold,anchor='mm',fill='#15344d')
                if a==0:d.text((xx+58,y-12),str(b),font=font,anchor='mm',fill='#15344d')
                if b==0:d.text((x-17,yy+53),str(a),font=font,anchor='mm',fill='#15344d')
    page.save(FIG/'matrices.png')

def main():
    init()
    FIG.mkdir(exist_ok=True)
    matrices()
    data=manifest()
    selection=[]
    for split in ['test','external']:
        pred={key:{r['image_path']:r for r in records(BASE/(key+'-17')/(split+'.csv'))} for key in NAMES}
        for r in sorted(data[split],key=lambda r:r['sha256']):
            path=r['image_path']
            correct=[pred[k][path]['predicted']==r['label'] for k in NAMES]
            kind='correct' if all(correct) else 'error' if not any(correct) else 'mixed'
            if not any(s['split']==split and s['kind']==kind for s in selection):
                selection.append(dict(split=split,kind=kind,image_path=path,label=r['label'],
                                      **{k:int(pred[k][path]['predicted']) for k in NAMES}))
    page=Image.new('RGB',(960,65+len(selection)*256),'white')
    d=ImageDraw.Draw(page)
    for i,name in enumerate(['Исходная область',*NAMES.values()]):
        d.text((12+i*237,15),name,font=bold,fill='#143353')
    for col,key in enumerate(NAMES,1):
        m,_=selected(key)
        for i,r in enumerate(selection):
            with Image.open(DATA/r['image_path']) as im:
                heat,peak=heatmap(m,key,im,r[key])
                r[key+'_max']=peak
                y=52+i*256
                if col==1:
                    page.paste(Image.fromarray(resize(im)),(12,y))
                    d.text((12,y+226),f"{r['split']} · класс {r['label']}",font=font,fill='#143353')
                x=12+237*col
                page.paste(heat,(x,y))
                d.text((x,y+226),f"Прогноз {r[key]}",font=font,fill='#147364' if str(r[key])==r['label'] else '#ad3f12')
        del m
    page.save(FIG/'gradcam.png')
    write(BASE/'tables/gradcam.csv',selection)
if __name__=='__main__':main()

