"""Resume the official PKLot archive via independently validated byte ranges."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,shutil,time
root=Path(__file__).resolve().parents[1]
url='https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz'
archive=root/'data/raw/PKLot.tar.gz'
size=4898276304
part=root/'tmp/pk_parts'
part.mkdir(exist_ok=True)
step=64*1024**2
def fetch(start):
    end=min(size,start+step)-1
    dest=part/str(start)
    if dest.exists() and dest.stat().st_size==end-start+1:return
    for i in range(4):
        ret=subprocess.run(['curl.exe','-fsSL','--max-time','360','--speed-limit','10000','--speed-time','30','--range',f'{start}-{end}',url,'-o',str(dest),'-w','%{http_code}'],capture_output=True)
        if ret.returncode==0 and ret.stdout==b'206' and dest.stat().st_size==end-start+1:
            print(start,flush=True)
            return
        time.sleep(2**i)
    raise RuntimeError(start)
if __name__=='__main__':
    starts=range(archive.stat().st_size if archive.exists() else 0,size,step)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch,starts))
    with archive.open('ab') as out:
        for i in starts:
            with (part/str(i)).open('rb') as f:shutil.copyfileobj(f,out)
    assert archive.stat().st_size==size
    print('complete')
