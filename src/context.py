"""Create local QC sheets for checking the position of sampled regions."""
from check_data import *

def context(tag):
    rows=read(DATA/(tag+'-rows.csv'))
    frames=read(DATA/(tag+'-frames.csv'))
    cams=sorted(set(f['camera_id'] for f in frames))
    page=Image.new('RGB',(960,245*math.ceil(len(cams)/3)),'white')
    draw=ImageDraw.Draw(page)
    font=ImageFont.truetype('arial.ttf',14)
    with tarfile.open(CNR,'r:') as cnr:
        pk=zipfile.ZipFile(DATA/'pk-index.zip') if tag=='pk' else None
        for i,cam in enumerate(cams):
            sub=[f for f in frames if f['camera_id']==cam]
            f=sorted(sub,key=lambda f:f['frame_id'])[len(sub)//2]
            im=source_image(f,pk,cnr)
            overlay=ImageDraw.Draw(im)
            for r in rows:
                if key(f)!=key(r):continue
                overlay.rectangle(json.loads(r['bbox']),outline='#ff892b' if r['label']=='1' else '#11edd0',width=3)
            x,y=i%3*320,i//3*245
            page.paste(im.resize((300,225)),(x,y+18))
            draw.text((x,y),cam+'   '+f['frame_id'],font=font,fill='#17364b')
        if pk:pk.close()
    page.save(OUT/(tag+'-context.jpg'),quality=92)
if __name__=='__main__':context(sys.argv[1])
