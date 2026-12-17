"""Exercise the extracted app in a temporary folder without personal images."""
import sys
from pathlib import Path
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
import OpenFilmDarkroom as d
import cv2, imagecodecs, onnxruntime, rapidocr
import tempfile, threading
from PIL import Image
with tempfile.TemporaryDirectory() as tmp:
    source=Path(tmp)/'frame.jpg'
    Image.new('RGB',(320,180),(50,140,200)).save(source)
    im=d.preview(source)
    assert d.move(im,(1,0)).size==(180,320)
    assert d.automatic(im).size==im.size
    assert d.Detector(False).predict(im)[0] in range(4)
    target=Path(tmp)/'out.png'
    assert d.save_frame(im,target,threading.Event(),lambda s:None)
    assert Image.open(target).size==im.size
    d.PREF=Path(tmp)/'preferences.json'
    app=d.App()
    app.update()
    assert 'Darkroom' in app.title()
    app.destroy()
print('Darkroom smoke test passed')
