from check_data import *
from datetime import date

lookup={x['archive_path']:x for x in read(DATA/'frames.csv')}
pairs_list=read(OUT/'similar.csv')
days=[]
groups=Counter()
for row in pairs_list:
    a,b=lookup[row['a']],lookup[row['b']]
    groups[(a['camera_id'],b['camera_id'],a['split'],b['split'])]+=1
    days.append(abs((date.fromisoformat(a['day'])-date.fromisoformat(b['day'])).days))
dump('near-summary.json',dict(n=len(pairs_list),minimum_days=min(days),groups={str(k):v for k,v in groups.items()},
     min_mae=float(pairs_list[0]['mean_absolute_difference']),max_mae=float(pairs_list[-1]['mean_absolute_difference'])))
pages=math.ceil(len(pairs_list)/24)
for group in range(math.ceil(pages/8)):
    out=Image.new('RGB',(960,1600),'white')
    for i in range(8):
        if group*8+i>=pages:break
        p=Image.open(OUT/f'pairs-{group*8+i:03}.jpg')
        out.paste(p.resize((480,p.height//2)),(480*(i%2),400*(i//2)))
    out.crop((0,0,960,math.ceil(min(8,pages-group*8)/2)*400)).save(ROOT/f'tmp/overview{group}.jpg',quality=90)
