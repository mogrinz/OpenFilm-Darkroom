"""Create the two public archives and list their SHA-256 hashes."""
import hashlib,json,zipfile
from assemble import ROOT,BUILD
folder=ROOT/'dist'/'OpenFilm-Darkroom'
with (ROOT/'SHA256SUMS.txt').open('w',encoding='ascii',newline='\n') as hashes:
    for kind in ('Windows-x64','Models'):
        out=ROOT/('OpenFilm-Darkroom-1.0-'+kind+'.zip')
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
            if kind=='Models':
                for file in json.loads((BUILD/'models.json').read_text()):z.write(folder/file,file)
                for f in [*sorted(folder.glob('*LICENSE.txt')),folder/'THIRD_PARTY.md']:z.write(f,f.name)
            else:
                for f in sorted(folder.rglob('*')):
                    if f.is_file():z.write(f,f.relative_to(folder.parent))
        with zipfile.ZipFile(out) as z:
            if z.testzip() is not None:raise ValueError('Corrupt package')
        with out.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        print(digest,out.name)
        hashes.write(digest+'  '+out.name+'\n')
