"""Local-only author holdout. One directory per fixed view."""
from pathlib import Path
import csv,json,hashlib,sys,re
from collections import Counter
from datetime import datetime
from PIL import Image,ImageOps
from replay import metrics,rows
ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'data/private'
def rgb(path):
    with Image.open(path) as im:return ImageOps.exif_transpose(im).convert('RGB')
def sha(im):return hashlib.sha256(im.tobytes()).hexdigest()
def frames(folder):
    files=sorted(p for p in folder.iterdir() if p.suffix.lower() in ('.png','.jpg','.jpeg'))
    if not files or any(not re.fullmatch('D[0-9]+_S[0-9]+_F[0-9]+',p.stem) for p in files):
        raise ValueError(f'{folder}: нужны фото D01_S01_F001.jpg и т. д.')
    if len(set(p.stem for p in files))!=len(files):raise ValueError('Повтор ID')
    return files
def annotate(folder):
    import tkinter as tk
    from tkinter import simpledialog
    from PIL import ImageTk
    files=frames(folder)
    path=folder/'labels.json'
    data=json.loads(path.read_text(encoding='utf8')) if path.exists() else dict(boxes=[],labels={})
    boxes=data['boxes']
    win=tk.Tk()
    win.title('Разметка • '+folder.name)
    msg=tk.Label(win,font=('Arial',12))
    msg.pack()
    canvas=tk.Canvas(win,highlightthickness=0)
    canvas.pack()
    idx=0
    start=None
    def save():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
        tmp.replace(path)
    def draw():
        canvas.delete('all')
        canvas.create_image(0,0,image=canvas.img,anchor='nw')
        entry=data['labels'].get(files[idx].name)
        for i,b in enumerate(boxes):
            label=entry['values'][i] if entry else ''
            color={'':'cyan','0':'lime','1':'orange'}.get(label,'magenta')
            coords=[int(v*scale) for v in b]
            canvas.create_rectangle(*coords,outline=color,width=3)
            x,y=coords[:2]
            canvas.create_text(x+3,y+3,text=str(i+1)+' '+label[:1],anchor='nw',fill=color,font=('Arial',14,'bold'))
        msg.config(text=f'{files[idx].name}  {idx+1}/{len(files)}   '+(
            'Тяните мышью вокруг места • Backspace отменяет • Enter фиксирует области' if not entry else
            'Щелчок по центру места меняет 0/1 • правая кнопка — спорное • ← → кадр • осталось '+str(entry['values'].count(''))))
    def show():
        nonlocal scale
        im=rgb(files[idx])
        if list(im.size)!=data.setdefault('size',list(im.size)):raise ValueError('Другой размер кадра')
        scale=min((win.winfo_screenwidth()-100)/im.width,(win.winfo_screenheight()-180)/im.height,1)
        im.thumbnail((int(im.width*scale),int(im.height*scale)))
        canvas.img=ImageTk.PhotoImage(im)
        canvas.config(width=im.width,height=im.height)
        if data['labels']:
            item=data['labels'].setdefault(files[idx].name,dict(values=['']*len(boxes),digest=sha(rgb(files[idx]))))
            if item['digest']!=sha(rgb(files[idx])):raise ValueError('Фото изменено')
            save()
        draw()
    def key(e):
        nonlocal idx
        if not data['labels']:
            if e.keysym=='BackSpace' and boxes:boxes.pop();draw()
            if e.keysym=='Return' and boxes:
                data['labels'][files[idx].name]=dict(values=['']*len(boxes),digest=sha(rgb(files[idx])))
                show()
        elif e.keysym in ('Left','Right'):
            idx=max(0,min(len(files)-1,idx+(1 if e.keysym=='Right' else -1)))
            show()
    def down(e):
        nonlocal start
        start=(e.x,e.y)
    def drag(e):
        if not data['labels'] and start:
            canvas.delete('drag')
            canvas.create_rectangle(*start,e.x,e.y,outline='yellow',tags='drag')
    def up(e):
        if not data['labels']:
            if e.num!=1 or not start:return
            x,y=start
            w,h=data['size']
            b=[max(0,int(min(x,e.x)/scale)),max(0,int(min(y,e.y)/scale)),min(w,int(max(x,e.x)/scale)),min(h,int(max(y,e.y)/scale))]
            if b[2]-b[0]>=5 and b[3]-b[1]>=5 and b not in boxes:boxes.append(b)
        else:
            x,y=e.x/scale,e.y/scale
            hits=[((x-(a+c)/2)**2+(y-(b+d)/2)**2,i) for i,(a,b,c,d) in enumerate(boxes) if a<=x<c and b<=y<d]
            if not hits:return
            i=min(hits)[1]
            v=data['labels'][files[idx].name]['values']
            if e.num==3:
                reason=simpledialog.askstring('Спорное место','Причина исключения')
                if reason and reason.strip():v[i]='?'+reason.strip()
            else:v[i]='1' if v[i]=='0' else '0'
            save()
        draw()
    scale=1
    canvas.bind('<Button-1>',down)
    canvas.bind('<B1-Motion>',drag)
    canvas.bind('<ButtonRelease-1>',up)
    canvas.bind('<ButtonRelease-3>',up)
    win.bind('<Key>',key)
    show()
    win.mainloop()
def collect(base):
    known={r['sha256'] for f in ('frames','manifest') for r in rows(ROOT/f'data/{f}.csv')}
    seen=set()
    items=[]
    crops=[]
    for folder in sorted(base.glob('A[0-9][0-9]')):
        data=json.loads((folder/'labels.json').read_text(encoding='utf8'))
        files=frames(folder)
        if set(data['labels'])!={p.name for p in files}:raise ValueError('Неполная разметка')
        for p in files:
            entry=data['labels'][p.name]
            im=rgb(p)
            h=sha(im)
            if list(im.size)!=data['size'] or h!=entry['digest'] or h in seen|known:raise ValueError(p)
            seen.add(h)
            for i,(box,label) in enumerate(zip(data['boxes'],entry['values'],strict=True)):
                a,b,c,d=box
                if not (0<=a<c<=im.width and 0<=b<d<=im.height):raise ValueError(box)
                if label not in ('0','1') and not re.fullmatch(r'\?.+',label):raise ValueError((p,i))
                patch=im.crop(box)
                if sha(patch) in known:raise ValueError('Совпадение с открытыми данными')
                items.append(dict(camera=folder.name,frame=p.stem,slot=i+1,box=box,label=label,digest=h,crop=sha(patch)))
                if label in ('0','1'):crops.append(patch)
    if not items:raise ValueError('Нет авторских данных')
    return items,crops
def evaluate(items,crops,out):
    import numpy as np
    from experiment import init,load_model,predict,read,save
    from inputs import digest,resize
    run=ROOT/'results/runs'
    frozen=read(run/'frozen.json')
    if digest(run/'frozen.json')!=read(run/'evaluated.json')['frozen'] or len(frozen)!=9:raise ValueError('Изменились параметры')
    y=[int(r['label']) for r in items if r['label'] in ('0','1')]
    if set(y)!={0,1}:raise ValueError('Нужны оба класса')
    out.mkdir(parents=True,exist_ok=False)
    save(out/'manifest.json',items)
    init()
    x=np.stack([resize(p) for p in crops])
    results={}
    for key,info in frozen.items():
        path=run/key/'best.pt'
        if digest(path)!=info['weights']:raise ValueError(path)
        probs=predict(load_model(info['model'],path),x)
        save(out/(key+'.json'),dict(probabilities=probs,threshold=info['threshold'],weights=info['weights']))
        results[key]=metrics(y,probs,info['threshold'])
    save(out/'metrics.json',results)
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='label' and re.fullmatch('A[0-9]{2}',sys.argv[2]):
        annotate(PRIVATE/sys.argv[2])
    elif sys.argv[1:] in (['check'],['evaluate']):
        items,crops=collect(PRIVATE)
        print(len(set(r['digest'] for r in items)), 'frames',Counter(r['label'][:1] for r in items))
        if sys.argv[1]=='evaluate':evaluate(items,crops,PRIVATE/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S'))
    else:raise SystemExit('author.py label A01 | check | evaluate')
