"""Restore verified model inputs from a release archive or first-release Git blobs."""
from pathlib import Path
from assemble import ROOT,BUILD,check
import hashlib,json,urllib.request,base64,os,zipfile,time

def fetch(sha):
    request=urllib.request.Request('https://api.github.com/repos/mogrinz/OpenFilm-Darkroom/git/blobs/'+sha,
        headers={'Authorization':'Bearer '+os.environ['GH_TOKEN'],'Accept':'application/vnd.github+json'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request,timeout=90) as response:
                data=base64.b64decode(json.load(response)['content'])
            if hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()!=sha:
                raise ValueError('Model input chunk failed verification')
            return data
        except OSError:
            if attempt==2:raise
            time.sleep(3)

def main():
    target=ROOT/'models'
    target.mkdir(exist_ok=True)
    archive=ROOT/'OpenFilm-Darkroom-1.0-Models.zip'
    hashes=json.loads((BUILD/'models.json').read_text())
    parts=json.loads((BUILD/'parts.json').read_text())
    for name,digest in hashes.items():
        path=target/name
        if archive.exists():
            with zipfile.ZipFile(archive) as z:path.write_bytes(z.read(name))
        else:
            with path.open('wb') as f:
                for sha in parts[name]:f.write(fetch(sha))
        check(path,digest)
        print('Verified',name,flush=True)

if __name__=='__main__':main()
