"""Synthetic smoke test. Never writes to data/private."""
import tempfile,json,sys
import author
from unittest.mock import patch
from author import collect,evaluate,sha,Path,Image
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    folder=root/'A01'
    folder.mkdir()
    im=Image.new('RGB',(90,40),'gray')
    im.paste('blue',(30,0,60,40))
    name='D01_S01_F001.png'
    im.save(folder/name)
    data=dict(size=list(im.size),boxes=[[0,0,30,40],[30,0,60,40],[60,0,90,40]],
              labels={name:dict(values=['0','1','?test'],digest=sha(im))})
    def store():(folder/'labels.json').write_text(json.dumps(data))
    store()
    fixture = root / 'data'
    fixture.mkdir()
    for name_csv in ('frames','manifest'):
        (fixture / (name_csv + '.csv')).write_text('sha256\n', encoding='utf8')
    with patch.object(author, 'ROOT', root):
        items,crops=collect(root)
        manifest = fixture / 'manifest.csv'
        manifest.write_text('sha256\n' + sha(crops[0]) + '\n', encoding='utf8')
        try:
            collect(root)
        except ValueError:
            pass
        else:
            raise AssertionError('training overlap accepted')
        manifest.write_text('sha256\n', encoding='utf8')
    assert len(items)==3 and len(crops)==2
    dup='D01_S01_F002.png'
    im.save(folder/dup)
    data['labels'][dup]=data['labels'][name]
    store()
    try:
        with patch.object(author, "ROOT", root):
            collect(root)
    except ValueError:pass
    else:raise AssertionError('duplicate accepted')
    print('Synthetic labels, unknown, duplicate and overlap OK')
    if '--gpu' in sys.argv:
        evaluate(items,crops,root/'out')
        assert len(json.loads((root/'out/metrics.json').read_text()))==9
        print('9 frozen checkpoints OK')
