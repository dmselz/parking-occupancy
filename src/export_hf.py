"""Build and verify an offline Hugging Face package containing only PKLot crops."""
import os
os.environ['HF_DATASETS_OFFLINE']='1'
os.environ['HF_HUB_OFFLINE']='1'
from check_data import *
import datasets as ds
import pyarrow as pa
import pyarrow.parquet as pq

DEST=ROOT/'hf_dataset'
SPLITS={'train':'train','val':'validation','test':'test'}
features=ds.Features({
    'image':ds.Image(), 'label':ds.ClassLabel(names=['free','occupied']),
    **{k:ds.Value('string') for k in ('camera_id','day','frame_id','weather','space_id','sha256')},
    'polygon':ds.List(ds.List(ds.Value('int32'))), 'bbox':ds.List(ds.Value('int32'))
})

def export(split,rows):
    target=DEST/'data'/(SPLITS[split]+'.parquet')
    with pq.ParquetWriter(target,features.arrow_schema,compression='snappy') as w:
        for i in range(0,len(rows),512):
            out=[]
            for r in rows[i:i+512]:
                assert r['source']=='PKLot' and r['split']==split
                path=DATA/r['image_path']
                item={k:r[k] for k in features if k in r}
                item.update(image={'bytes':path.read_bytes(),'path':None},label=int(r['label']),
                          bbox=json.loads(r['bbox']),polygon=json.loads(r['polygon']))
                out.append(item)
            w.write_table(pa.Table.from_pylist(out,schema=features.arrow_schema))
    return digest(target)

def card(stats):
    rows='\n'.join(f"| {k} | {v['frames']} | {v['days']} | {v['labels']['0']} | {v['labels']['1']} | {v['n']} |" for k,v in stats.items())
    template=(ROOT/'docs/card-template.md').read_text(encoding='utf8')
    (DEST/'README.md').write_text(template.replace('@@ROWS@@',rows).replace('@@N@@',str(sum(v['n'] for v in stats.values()))),encoding='utf8')

def verify():
    loaded=ds.load_dataset(str(DEST),cache_dir=str(ROOT/'tmp/hf_check'),download_mode='force_redownload')
    assert set(loaded)==set(stats)
    for k,data in loaded.items():
        assert data.features['label'].names==['free','occupied']
        assert len(data)==stats[k]['n']
        for row,raw in zip(data,expected[k],strict=True):
            im=row['image']
            assert im.mode=='RGB' and not im.getexif() and not im.info
            assert hashlib.sha256(im.tobytes()).hexdigest()==row['sha256']==raw['sha256']
            assert row['label']==int(raw['label'])
            for col in ('camera_id','frame_id','day','space_id','weather'):
                assert row[col]==raw[col]
            for col in ('polygon','bbox'):
                assert row[col]==json.loads(raw[col])
        print(k,len(data),'verified',flush=True)

if __name__=='__main__':
    report=json.loads((OUT/'report.json').read_text())
    assert digest(DATA/'manifest.csv')==report['manifest_sha256']
    rows=read(DATA/'manifest.csv')
    audit_manifest(rows)
    (DEST/'data').mkdir(exist_ok=True,parents=True)
    stats={}
    files={}
    expected={}
    for s,k in SPLITS.items():
        part=[r for r in rows if r['split']==s]
        stats[k]=summary(part)
        expected[k]=part
        files[k]=export(s,part)
        print(k,'exported',flush=True)
    card(stats)
    verify()
    dump('package.json',dict(version='1.0',all_pixels_and_labels_verified=True,parquet_sha256=files,
          readme_sha256=digest(DEST/'README.md'),datasets=ds.__version__,pyarrow=pa.__version__))
