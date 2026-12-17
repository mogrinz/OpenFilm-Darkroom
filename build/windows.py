"""Run from a fresh checkout with Python 3.12 x64, pip and ziglang 0.13.0."""
import os, subprocess, sys, urllib.request, json
from pathlib import Path
from assemble import ROOT, BUILD, check, assemble

def run(*args):
    subprocess.run(args,check=True)

if __name__=='__main__':
    os.chdir(ROOT)
    work=ROOT/'work'
    work.mkdir()
    runtime=work/'runtime'
    runtime.mkdir()
    for name,digest in json.loads((BUILD/'runtime.json').read_text()).items():
        path=work/name
        urllib.request.urlretrieve('https://www.python.org/ftp/python/3.12.10/amd64/'+name,path)
        check(path,digest)
        run('msiexec.exe','/a',str(path),'/qn','TARGETDIR='+str(runtime))
        (runtime/name).unlink(missing_ok=True)
    run(sys.executable,'-m','pip','download','--no-deps','--only-binary=:all:','--require-hashes','-r','build/win64.lock','-d','work/wheels')
    run(sys.executable,'-m','ziglang','rc','/fo','work/launcher.res','build/launcher.rc')
    run(sys.executable,'-m','ziglang','cc','-target','x86_64-windows-gnu','-O2','-s','-Wl,--subsystem,windows','-municode','build/launcher.c','work/launcher.res','-luser32','-o','work/OpenFilmDarkroom.exe')
    assemble(work,ROOT/'models',ROOT/'dist')
