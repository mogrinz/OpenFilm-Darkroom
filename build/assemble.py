"""Assemble a portable Windows x64 release from extracted CPython, verified wheels and models."""
from pathlib import Path
import argparse, hashlib, json, shutil, zipfile
ROOT=Path(__file__).resolve().parents[1]
BUILD=ROOT/'build'
def check(path,digest):
    with path.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
            raise ValueError('Checksum mismatch for '+str(path))
def assemble(work,models,output):
    dst=output/'OpenFilm-Darkroom'
    dst.mkdir(parents=True,exist_ok=False)
    for file in ['OpenFilmDarkroom.py','Darkroom.ico','Darkroom.webp','Readme.txt','THIRD_PARTY.md',*[f.name for f in ROOT.glob('*LICENSE.txt')]]:
        shutil.copy2(ROOT/file,dst/file)
    for name,digest in json.loads((BUILD/'models.json').read_text()).items():
        check(models/name,digest)
        shutil.copy2(models/name,dst/name)
    shutil.copy2(work/'OpenFilmDarkroom.exe',dst)
    runtime=dst/'runtime'
    shutil.copytree(work/'runtime',runtime,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for file in ['pythonw.exe','python.exe','python312.dll','Lib/encodings/__init__.py','DLLs/_tkinter.pyd','tcl/tcl8.6/init.tcl','tcl/tk8.6/tk.tcl','LICENSE.txt']:
        if not (runtime/file).is_file():raise FileNotFoundError(file)
    site=runtime/'Lib'/'site-packages'
    site.mkdir(exist_ok=True)
    for line in (BUILD/'win64.lock').read_text().splitlines():
        spec,digest=line.split(' --hash=sha256:')
        wheel,=(work/'wheels').glob(spec.replace('==','-')+'-*.whl')
        check(wheel,digest)
        with zipfile.ZipFile(wheel) as archive:
            for entry in archive.namelist():
                if '.data/' in entry:
                    raise ValueError('Unexpected wheel layout '+entry)
            archive.extractall(site)
    for name in ['cv2/cv2.pyd','numpy/__init__.py','PIL/Image.py','onnxruntime/__init__.py','rapidocr/__init__.py']:
        if not (site/name).is_file():raise FileNotFoundError(name)
    print('Ready:',dst)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('work','models','output'):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    assemble(args.work,args.models,args.output)
