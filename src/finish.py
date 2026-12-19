"""Run CPU summaries, speed tests and visual diagnostics only after evaluation."""
import sys,subprocess,time,json,os
from pathlib import Path
from datetime import datetime
root=Path(__file__).resolve().parents[1]
runs=root/'results/runs'
if '--wait' in sys.argv:
    import ctypes
    pid=int((runs/'pid.txt').read_text(encoding='utf-8-sig'))
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.restype=ctypes.c_void_p
    h=kernel.OpenProcess(0x100000,False,pid)
    if h:
        print('Waiting for PID',pid,flush=True)
        status=kernel.WaitForSingleObject(ctypes.c_void_p(h),ctypes.c_uint32(0xffffffff))
        kernel.CloseHandle(ctypes.c_void_p(h))
        if status!=0: raise RuntimeError(status)
if not (runs/'evaluated.json').is_file():
    raise SystemExit('Evaluation incomplete. Inspect stderr.log before resuming.')
for args in [['metrics.py'],['inference.py','--benchmark'],['plots.py'],['inference.py','--output','figures/demo.png']]:
    print(datetime.now(),args,flush=True)
    subprocess.run([sys.executable,'-X','utf8','src/'+args[0],*args[1:]],cwd=root,check=True)
print('Postprocessing complete',flush=True)
