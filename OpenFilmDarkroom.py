"""OpenFilm Darkroom 1.0 • Python 3.12+ • local photo review and export."""
import os, fnmatch, hashlib, urllib.request, tempfile, threading, queue, shutil, csv, re
from pathlib import Path
from dataclasses import dataclass, replace
from datetime import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import tifffile
from PIL import Image, ImageOps, ImageTk

HOME = Path(__file__).resolve().parent
MODEL = HOME / 'orientation-int8.onnx'
URL = 'https://huggingface.co/tinylens/image-orientation-small/resolve/main/onnx/model_quantized.onnx'
SHA = 'df53b42101d5b9eaf9acbfb88b82aed9ea491118c2f81b981571f971ceb0ee3c'
JPEG = {'.jpg','.jpeg'}
TIFF = {'.tif','.tiff'}
# Clockwise quarter turns followed by a horizontal mirror.
EXIF = [None,(0,0),(0,1),(2,0),(2,1),(1,1),(1,0),(3,1),(3,0)]
def compose(a,b):
    k,m=a
    j,n=b
    return ((k-j if m else k+j)%4,m^n)

def move(im,t):
    k,m=t
    if k: im=im.transpose([None,Image.Transpose.ROTATE_270,Image.Transpose.ROTATE_180,Image.Transpose.ROTATE_90][k])
    return ImageOps.mirror(im) if m else im

def describe(t):
    k,m=t
    return ' + '.join(filter(None,[['','90° R','180°','90° L'][k],'Flip' if m else ''])) or 'Keep'

def match(folder,pattern,jpg,tif):
    allowed=(JPEG if jpg else set()) | (TIFF if tif else set())
    return sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in allowed
        and fnmatch.fnmatchcase(p.stem.casefold(),pattern.casefold())),key=lambda p:p.name.casefold())

def stamp(p):
    s=p.stat()
    return s.st_size,s.st_mtime_ns

def tiff(p):
    with tifffile.TiffFile(p) as f:
        page=f.pages[0]
        if len(f.pages)!=1 or page.subifds or page.photometric not in (1,2) or page.samplesperpixel not in (1,3):
            raise ValueError('Only single-page grayscale or RGB TIFF supported')
        a=page.asarray()
        if a.dtype.kind!='u' or a.dtype.itemsize not in (1,2) or a.ndim not in (2,3):
            raise ValueError('Expected unsigned 8/16-bit TIFF')
        if page.planarconfig==2 and a.ndim==3: a=np.moveaxis(a,0,-1)
        def tag(n,default=None):
            return page.tags[n].value if n in page.tags else default
        k,m=EXIF[int(tag(274,1))]
        a=np.rot90(a,-k)
        if m:a=a[:,::-1]
        opts=dict(iccprofile=tag(34675),metadata=None,photometric=page.photometric)
        if tag(282) and tag(283):
            opts.update(resolution=(tag(282),tag(283))[::(-1 if k%2 else 1)],resolutionunit=tag(296,2))
        return a,opts

def preview(p,limit=1350):
    if p.suffix.lower() in TIFF:
        a,_=tiff(p)
        step=max(1,max(a.shape[:2])//limit)
        a=a[::step,::step]
        im=Image.fromarray((a>>8).astype('uint8') if a.dtype.itemsize==2 else a)
    else:
        with Image.open(p) as src:
            if src.format!='JPEG':raise ValueError('Expected JPEG')
            src.draft('RGB',(limit//2,limit//2))
            im=ImageOps.exif_transpose(src)
    im.thumbnail((limit,limit))
    return im.convert('RGB')

class Detector:
    def __init__(self,ocr):
        import onnxruntime as ort
        if not MODEL.exists() or hashlib.sha256(MODEL.read_bytes()).hexdigest()!=SHA:
            with urllib.request.urlopen(URL,timeout=60) as f: data=f.read(30000000)
            if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError('Model checksum mismatch. Check download or model version.')
            with tempfile.NamedTemporaryFile(dir=HOME,delete=False) as tmp:tmp.write(data)
            os.replace(tmp.name,MODEL)
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=3
        self.model=ort.InferenceSession(str(MODEL),opt,providers=['CPUExecutionProvider'])
        self.reader=None
        if ocr:
            from rapidocr import RapidOCR
            self.reader=RapidOCR(params={'EngineConfig.onnxruntime.intra_op_num_threads':2,
                                        'EngineConfig.onnxruntime.inter_op_num_threads':1})
    def predict(self,im):
        s=224/max(im.size)
        small=im.resize(tuple(max(1,round(x*s)) for x in im.size),Image.Resampling.BICUBIC)
        box=Image.new('RGB',(224,224),(128,128,128))
        box.paste(small,((224-small.width)//2,(224-small.height)//2))
        x=(np.asarray(box,np.float32)/255).transpose(2,0,1)[None]
        p=self.model.run(None,{self.model.get_inputs()[0].name:x})[0][0]
        i=int(np.argmax(p))
        return -i%4,float(p[i])
    def words(self,im):
        r=self.reader(np.asarray(im)[:,:,::-1].copy(),use_cls=False)
        hits=[]
        for word,score in zip(r.txts or (),r.scores if r.scores is not None else ()):
            for w in re.findall('[A-Za-z]{3,}',word):
                if score>=.85 and len(set(w.lower()))>=3:
                    hits.append((len(w)*float(score),w))
        return sum(x for x,_ in hits),' '.join(w for _,w in hits)[:60]
    def mirror(self,im):
        a,normal=self.words(im)
        b,reverse=self.words(ImageOps.mirror(im))
        if b>=5.0 and b>=2*a+3:return 1,'Check flip • '+reverse
        return 0,('Text • '+normal if normal else 'No clear text')

@dataclass
class Row:
    path:Path
    source:tuple
    edit:tuple=(0,0)
    note:str=''
    score:str=''
    plan:tuple=()
    cache:Path|None=None
    delta:tuple=(0,0)
    # Session-only recipes. Patch files live in the session directory.
    history:tuple=()
    future:tuple=()
    frame_size:tuple=()

def jpeg_tag(src,dest,t):
    # Keep the compressed scan data unchanged. Replace only the EXIF APP1 segment.
    with Image.open(src) as im:
        exif=im.getexif()
        exif[274]=EXIF.index(compose(EXIF[exif.get(274,1)],t))
        body=exif.tobytes()
        old=im.info.get('exif')
    def segment(b):return b'\xff\xe1'+(len(b)+2).to_bytes(2,'big')+b
    data=src.read_bytes()
    if old:
        if segment(old) not in data:raise ValueError('Unusual EXIF segment')
        data=data.replace(segment(old),segment(body),1)
    else:
        pos=2
        if data[2:4]==b'\xff\xe0':pos=4+int.from_bytes(data[4:6],'big')
        data=data[:pos]+segment(body)+data[pos:]
    dest.write_bytes(data)
    with Image.open(dest) as check:
        if check.getexif().get(274)!=exif[274]:raise ValueError('Orientation verification failed')

def export(row,out,lossless):
    p,t=row.path,row.edit
    if stamp(p)!=row.source:raise ValueError('Source changed since review')
    if row.plan:
        save_frame(applied(row),out/(p.name+'.png'),threading.Event(),lambda s:None)
        return
    tmp=out/(p.name+'.part')
    try:
        if t==(0,0):shutil.copyfile(p,tmp)
        elif p.suffix.lower() in JPEG:
            if lossless:jpeg_tag(p,tmp,t)
            else:
                with Image.open(p) as im:
                    result=move(ImageOps.exif_transpose(im),t)
                    ex=im.getexif()
                    previous=EXIF[ex.get(274,1)]
                    ex[274]=1
                    for key,v in zip((256,257),result.size):
                        if key in ex:ex[key]=v
                    dpi=im.info.get('dpi',(72,72))
                    if compose(previous,t)[0]%2:dpi=dpi[::-1]
                    result.save(tmp,'JPEG',quality=98,subsampling=0,icc_profile=im.info.get('icc_profile'),exif=ex.tobytes(),dpi=dpi)
        else:
            a,opts=tiff(p)
            k,m=t
            a=np.rot90(a,-k)
            if m:a=a[:,::-1]
            if k%2 and 'resolution' in opts:opts['resolution']=opts['resolution'][::-1]
            tifffile.imwrite(tmp,np.ascontiguousarray(a),**opts)
        if stamp(p)!=row.source:raise ValueError('Source changed during export')
        tmp.rename(out/p.name)
    finally:tmp.unlink(missing_ok=True)

class Viewer:
    """Viewport coordinates are measured in output pixels."""
    def __init__(self,frame):
        self.canvas=c=tk.Canvas(frame,bg='#16242e',highlightthickness=0,width=470,height=330)
        self.im=None
        self.scale=None
        self.anchor=None
        self.label=tk.StringVar(value='Fit')
        bar=ttk.Frame(frame)
        bar.pack(side='bottom',fill='x',pady=3)
        c.pack(fill='both',expand=True)
        ttk.Label(bar,textvariable=self.label,width=13,anchor='center').pack(side='left')
        ttk.Button(bar,text='100%',width=6,command=self.fit).pack(side='left',padx=1)
        ttk.Label(bar,text='Scroll to zoom  ·  Drag to pan').pack(side='right')
        c.bind('<Configure>',self.draw)
        c.bind('<MouseWheel>',lambda e:self.zoom(1.25 if e.delta>0 else .8,e))
        c.bind('<Button-4>',lambda e:self.zoom(1.25,e))
        c.bind('<Button-5>',lambda e:self.zoom(.8,e))
        c.bind('<ButtonPress-1>',self.press)
        c.bind('<B1-Motion>',self.drag)
        c.bind('<Double-Button-1>',lambda e:self.fit())
    def show(self,im,reset=False,msg='Photo preview'):
        if reset or im is None or self.im is None or im.size!=self.im.size:self.scale=None
        self.im=im
        self.msg=msg
        self.draw()
    def fit(self):
        self.scale=None
        self.draw()
    def press(self,e):
        self.anchor=(e.x,e.y)
    def drag(self,e):
        if self.anchor and self.im and self.scale:
            self.cx+=(self.anchor[0]-e.x)/self.scale
            self.cy+=(self.anchor[1]-e.y)/self.scale
            self.draw()
        self.press(e)
    def zoom(self,f,e=None):
        if not self.im or not hasattr(self,'s'):return
        old=self.s
        self.scale=1 if f is None else max(self.minimum,min(16,old*f))
        if e:
            self.cx+=(e.x-self.canvas.winfo_width()/2)*(1/old-1/self.scale)
            self.cy+=(e.y-self.canvas.winfo_height()/2)*(1/old-1/self.scale)
        self.draw()
    def draw(self,event=None):
        c=self.canvas
        w,h=c.winfo_width(),c.winfo_height()
        if min(w,h)<20:return
        c.delete('all')
        if self.im is None:
            self.photo=None
            self.label.set('Fit')
            c.create_text(w/2,h/2,text=getattr(self,'msg','Photo preview'),fill='#b2c6d2',width=w-16,font=('Segoe UI',12))
            return
        a,b=self.im.size
        self.minimum=min(1,(w-12)/a,(h-12)/b)
        if self.scale is None:self.cx,self.cy=a/2,b/2
        s=self.s=max(self.scale or self.minimum,self.minimum)
        def bounds(n,span,center):
            length=min(n,span/s)
            start=max(0,min(n-length,round(center-length/2)))
            return start,min(n,start+length),start+length/2,max(1,round(length*s))
        x,u,self.cx,dw=bounds(a,w,self.cx)
        y,v,self.cy,dh=bounds(b,h,self.cy)
        method=Image.Resampling.NEAREST if s>=1 else Image.Resampling.LANCZOS
        view=self.im.resize((dw,dh),method,box=(x,y,u,v),reducing_gap=2)
        self.photo=ImageTk.PhotoImage(view)
        c.create_image(w//2,h//2,image=self.photo)
        self.label.set(f'Zoom: {s/self.minimum:.0%}')

import time

from functools import lru_cache
@lru_cache(maxsize=1)
def grain_net():
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=min(4,os.cpu_count() or 1)
    return ort.InferenceSession(str(HOME/'realesr-general-x4v3.onnx'),opts,providers=['CPUExecutionProvider'])

def estimate_grain(src):
    # Estimate typical luma residual on sixteen native-scale patches.
    # Exclude boundaries where unrelated patches meet.
    w,h=src.size
    size=min(56,w,h)
    if size<20:return 12.
    patches=np.empty((size*4,size*4,3),np.float32)
    for j in range(4):
        for i in range(4):
            x=round((w-size)*(i+.5)/4)
            y=round((h-size)*(j+.5)/4)
            patches[j*size:(j+1)*size,i*size:(i+1)*size]=np.asarray(src.crop((x,y,x+size,y+size)))
    a=np.ascontiguousarray((patches/255).transpose(2,0,1)[None])
    residual=grain_net().run(None,{'rgb':a})[0][0]
    # Average residuals over each 4x4 output cell and convert to luma.
    n=4*size
    rgb=residual.reshape(3,n,4,n,4).mean(axis=(2,4))*255
    y=.299*rgb[0]+.587*rgb[1]+.114*rgb[2]
    margin=size//4
    blocks=y.reshape(4,size,4,size).transpose(0,2,1,3)[:,:,margin:-margin,margin:-margin]
    blocks=blocks-np.median(blocks,axis=(2,3),keepdims=True)
    return float(1.4826*np.median(np.abs(blocks)))

@lru_cache(maxsize=1)
def scratch_net():
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=min(4,os.cpu_count() or 1)
    return ort.InferenceSession(str(HOME/'scratch.onnx'),opt,providers=['CPUExecutionProvider'])

@lru_cache(maxsize=1)
def quality_net():
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=min(4,os.cpu_count() or 1)
    return ort.InferenceSession(str(HOME/'quality.onnx'),opt,providers=['CPUExecutionProvider'])

def restore_quality(src,stop,notify,whole):
    import cv2 as cv
    cv.setNumThreads(min(4,os.cpu_count() or 1))
    w,h=src.size
    scale=min(384/max(w,h),(96000/(w*h))**.5)
    size=tuple(max(32,round(n*scale/4)*4) for n in (w,h))
    a=np.asarray(src.resize(size,Image.Resampling.LANCZOS),dtype='float32')
    notify(10,100)
    net=quality_net()
    x=np.ascontiguousarray(a.transpose(2,0,1)[None]/127.5-1)
    pred=net.run(None,{'rgb':x})[0][0].transpose(1,2,0)
    if stop.is_set():return
    notify(65,100)
    # Use the model's change in luminance. Remove broad color/exposure shifts.
    delta=(pred+1)*127.5-a
    dy=cv.cvtColor(delta,cv.COLOR_RGB2GRAY)
    dy-=cv.GaussianBlur(dy,(0,0),9)
    dy=np.clip(dy,-48,48)
    correction=cv.resize(dy,(w,h),interpolation=cv.INTER_CUBIC)
    out=Image.new('RGB',(w,h))
    fade=min(24,max(1,min(w,h)//8))
    for top in range(0,h,256):
        if stop.is_set():return
        end=min(h,top+256)
        lo=max(0,top-6)
        rgb=np.asarray(src.crop((0,lo,w,min(h,end+6))))
        y=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
        cut=slice(top-lo,end-lo)
        change=.72*correction[top:end]
        if scale<.85:
            clean=cv.bilateralFilter(y,7,18,2)
            change+=.66*(clean[cut].astype('f')-y[cut])
            change+=.32*(clean[cut].astype('f')-cv.GaussianBlur(clean,(9,9),1.6)[cut])
        if not whole:
            yy,xx=np.ogrid[top:end,:w]
            change*=np.minimum(1,np.minimum(np.minimum(xx,w-1-xx),np.minimum(yy,h-1-yy))/fade)
        # Clean chroma noise without copying the network's color shifts.
        chroma=rgb.astype('float32')-y[:,:,None]
        smooth=cv.GaussianBlur(chroma,(7,7),1.2)
        chroma_delta=.75*(smooth[cut]-chroma[cut])
        if not whole:chroma_delta*=np.minimum(1,np.minimum(np.minimum(xx,w-1-xx),np.minimum(yy,h-1-yy))/fade)[:,:,None]
        pixels=np.clip(np.rint(rgb[cut]+change[:,:,None]+chroma_delta),0,255).astype('uint8')
        out.paste(Image.fromarray(pixels),(0,top))
        notify(65+35*end/h,100)
    return out,None,1

COLOR_TOOLS=('Colorize B&W','Enrich Color')
NO_TOOL='Select tool…'

@lru_cache(maxsize=1)
def color_net():
    import onnxruntime as ort
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=min(4,os.cpu_count() or 1)
    return ort.InferenceSession(str(HOME/'ddcolor_paper_tiny.onnx'),opts,providers=['CPUExecutionProvider'])

def color_photo(src,kind,stop,notify):
    import cv2 as cv
    cv.setNumThreads(min(4,os.cpu_count() or 1))
    w,h=src.size
    small=np.asarray(src.resize((512,512),Image.Resampling.LANCZOS,reducing_gap=2),dtype='float32')/255
    lab=cv.cvtColor(small,cv.COLOR_RGB2LAB)
    lab[:,:,1:]=0
    gray=cv.cvtColor(lab,cv.COLOR_LAB2RGB)
    notify(7,100)
    model=color_net()
    if stop.is_set():return
    notify(15,100)
    pred=model.run(None,{model.get_inputs()[0].name:np.ascontiguousarray(gray.transpose(2,0,1)[None])})[0][0]
    if not np.isfinite(pred).all():raise ValueError('Invalid color prediction')
    if stop.is_set():return
    notify(63,100)
    # Bilinear resampling in strips keeps the original full-resolution L channel.
    output=Image.new('RGB',src.size)
    xx=(np.arange(w,dtype='f')+.5)*512/w-.5
    colors=np.ascontiguousarray(pred.transpose(1,2,0))
    for top in range(0,h,192):
        if stop.is_set():return
        end=min(h,top+192)
        grid=np.meshgrid(xx,(np.arange(top,end,dtype='f')+.5)*512/h-.5)
        ab=cv.remap(colors,*grid,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        rgb=np.asarray(src.crop((0,top,w,end)),dtype='f')/255
        lab=cv.cvtColor(rgb,cv.COLOR_RGB2LAB)
        if kind=='Colorize B&W':
            lab[:,:,1:]=ab
        else:
            # Only increase chroma along the existing hue, with bounded gain.
            orig=lab[:,:,1:]
            mag=np.sqrt(np.sum(orig*orig,axis=2))
            target=np.sqrt(np.sum(ab*ab,axis=2))
            gain=np.clip((target-mag)/(mag+6),0,.85)*np.clip((mag-2)/6,0,1)
            orig*=1+gain[:,:,None]
            lab[:,:,1:][mag<=2]=0
        rgb=cv.cvtColor(lab,cv.COLOR_LAB2RGB)
        output.paste(Image.fromarray(np.clip(rgb*255+.5,0,255).astype('uint8')),(0,top))
        notify(63+37*end/h,100)
    return output,None,1

def fine_lines(src,bounds):
    # Recover faint or clipped ridges when the box leaves little scene context.
    import cv2 as cv
    x,y,u,v=bounds
    patch=np.asarray(src.convert('L'))[y:v,x:u]
    h,w=patch.shape
    if min(w,h)<5:return None
    k=min(31,max(5,(min(h,w)//4)|1))
    smooth=cv.medianBlur(patch,k)
    residual=cv.absdiff(patch,smooth)
    threshold=max(14,round(5*float(np.median(residual))))
    hot=np.uint8(residual>=threshold)
    if hot.mean()>.28 or hot.size>2500000:return None
    n,labels,stats,_=cv.connectedComponentsWithStats(hot)
    if n>3000:return None
    keep=np.zeros(n,'uint8')
    for j in range(1,n):
        l,t,bw,bh,area=stats[j]
        length=max(bw,bh)
        if length<max(6,.12*max(h,w)) or length**2<3*area:continue
        margin=max(3,k//2)
        around=smooth[max(0,t-margin):t+bh+margin,max(0,l-margin):l+bw+margin]
        lo,hi=np.percentile(around,[15,85])
        if hi-lo>28 and np.median(np.abs(around.astype('f')-np.median(around)))>6:continue
        keep[j]=255
    mask=keep[labels]
    if not mask.any():return None
    return cv.dilate(mask,cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))

def box_filter(base,box,kind,stop,notify):
    if kind in COLOR_TOOLS:return color_photo(base,kind,stop,notify)
    x,y,u,v=box
    w,h=u-x,v-y
    if kind=='Noise & Blur':
        return restore_quality(base.crop(box),stop,notify,box==(0,0,*base.size))
    # Include nearby context for detection and interpolation, clip every write to the box.
    pad=max(12,round(max(w,h)*.08))
    margin=max(64,min(128,round(min(base.size)*.12)),round(max(w,h)*.46))
    l=max(0,min(x-pad,(x+u)//2-margin))
    t=max(0,min(y-pad,(y+v)//2-margin))
    r=min(base.width,max(u+pad,(x+u)//2+margin))
    b=min(base.height,max(v+pad,(y+v)//2+margin))
    bounds=(x-l,y-t,u-l,v-t)
    result=repair_scratches(base.crop((l,t,r,b)),stop,notify,kind=='Dust & Spots',bounds)
    if not result or not result[2]:return None
    fixed,mask,count=result
    m=mask.crop(bounds)
    if not m.getbbox():return None
    return fixed.crop(bounds),m,count

def repair_scratches(src,stop,notify,dust,bounds):
    import cv2 as cv
    cv.setNumThreads(min(4,os.cpu_count() or 1))
    w,h=src.size
    if min(w,h)<32:raise ValueError('Scratch detection needs at least 32 pixels per side.')
    scale=min(208/min(w,h),336/max(w,h),max(1,144/max(w,h)))
    size=tuple(max(32,round(n*scale/16)*16) for n in (w,h))
    gray=src.convert('L').resize(size,Image.Resampling.LANCZOS)
    a=np.asarray(gray,dtype='float32')/127.5-1
    net=scratch_net()
    notify(5,100)
    scores=[]
    for i,polarity in enumerate((1,-1)):
        if stop.is_set():return None
        scores.append(net.run(None,{'image':(a*polarity)[None,None]})[0][0,0])
        notify(38+33*i,100)
    if stop.is_set():return None
    # Ignore isolated low-resolution pixels. Limit repairs to elongated regions.
    mask=np.zeros_like(a,dtype='uint8')
    count=0
    for direction,prob in enumerate(scores):
        k,labels,stats,_=cv.connectedComponentsWithStats((prob>=.5).astype('uint8'))
        for j in range(1,k):
            x,y,bw,bh,area=stats[j]
            if dust:
                if area>160 or max(bw,bh)>16 or max(bw,bh)>3*min(bw,bh):continue
            elif area<6 or max(bw,bh)<6 or max(bw,bh)**2<area*1.4:continue
            region=labels[y:y+bh,x:x+bw]==j
            if prob[y:y+bh,x:x+bw][region].max()<(.65 if dust else .8):continue
            mask[y:y+bh,x:x+bw][region]|=1<<direction
            count+=1
    extra=None if dust else fine_lines(src,bounds)
    if not count and extra is None:return src,None,0
    # Constrain low-resolution predictions to narrow light/dark ridges.
    luma=np.asarray(src.convert('L'))
    refined=np.zeros((h,w),np.uint8)
    radius=max(3,min(25,round(1.45*max(w/size[0],h/size[1]))))
    kernel=cv.getStructuringElement(cv.MORPH_RECT,(2*radius+1,2*radius+1))
    for flag,op in [(2,cv.MORPH_BLACKHAT),(1,cv.MORPH_TOPHAT)]:
        candidate=np.uint8((mask & flag)>0)*255
        if not candidate.any():continue
        zone=cv.resize(candidate,(w,h),interpolation=cv.INTER_LINEAR)
        ridges=cv.morphologyEx(luma,op,kernel)
        refined[(zone>50)&(ridges>=14)]=255
    mask=cv.dilate(refined,np.ones((3,3),np.uint8))
    x0,y0,x1,y1=bounds
    if extra is not None:
        mask[y0:y1,x0:x1]=cv.bitwise_or(mask[y0:y1,x0:x1],extra)
        count+=1
    mask[:y0]=0
    mask[y1:]=0
    mask[:,:x0]=0
    mask[:,x1:]=0
    if not mask.any():return src,None,0
    if cv.countNonZero(mask)>.65*(x1-x0)*(y1-y0):
        raise ValueError('Too much of the box is marked. Include more background.')
    notify(76,100)
    # Restrict inpainting to affected tiles. Include context beyond each edge.
    output=src.copy()
    jobs=[(x,y) for y in range(0,h,512) for x in range(0,w,512) if mask[y:y+512,x:x+512].any()]
    for n,(x,y) in enumerate(jobs):
        if stop.is_set():return None
        l,t=max(0,x-64),max(0,y-64)
        r,b=min(w,x+576),min(h,y+576)
        zone=mask[t:b,l:r]
        fixed=cv.inpaint(np.asarray(src.crop((l,t,r,b))),zone,3,cv.INPAINT_TELEA)
        output.paste(Image.fromarray(fixed[y-t:y-t+min(512,h-y),x-l:x-l+min(512,w-x)]),(x,y))
        notify(76+24*(n+1)/len(jobs),100)
    if extra is not None:
        # Suppress edge bleed from a dissimilar margin in otherwise smooth areas.
        box=(x0,y0,x1,y1)
        clean=np.asarray(src.crop(box))
        patch=np.asarray(output.crop(box)).copy()
        expanded=cv.dilate(extra,np.ones((5,5),np.uint8))
        allowed=(expanded>0)&(mask[y0:y1,x0:x1]>0)
        # Estimate a robust neighboring color for each connected line.
        k,labs,stats,_=cv.connectedComponentsWithStats(expanded)
        for j in range(1,k):
            a,b,bw,bh,_=stats[j]
            region=np.s_[max(0,b-4):b+bh+4,max(0,a-4):a+bw+4]
            samples=clean[region][mask[y0:y1,x0:x1][region]==0]
            if len(samples)<10:continue
            mid=np.median(samples,axis=0)
            if np.median(np.abs(samples-mid),axis=0).max()>6:continue
            at=(labs[region]==j)&allowed[region]
            values=patch[region][at]
            bad=np.max(np.abs(values-mid),axis=1)>20
            values[bad]=np.round(mid).astype('uint8')
            patch[region][at]=values
        output.paste(Image.fromarray(patch),box)
    return output,Image.fromarray(mask),count

def filter_pixels(rgb,mode,grain=12.):
    import cv2 as cv
    y,cr,cb=cv.split(cv.cvtColor(rgb,cv.COLOR_RGB2YCrCb))
    if mode=='Reduce grain':
        sigma=float(np.clip(10+2.6*grain,15,65))
        y=cv.bilateralFilter(y,11,sigma,3.4)
        # A second pass at a wider radius suppresses coarse grain.
        low=cv.bilateralFilter(y,13,sigma*.54,4.6)
        y=cv.addWeighted(y,.35,low,.65,0)
        cr=cv.bilateralFilter(cr,9,12+sigma*.32,3)
        cb=cv.bilateralFilter(cb,9,12+sigma*.32,3)
    elif mode=='Enhance detail':
        blur=cv.GaussianBlur(y,(15,15),2.4)
        # Suppress small differences to avoid sharpening noise.
        d=y.astype(np.int16)-blur
        d=np.sign(d)*np.clip((np.abs(d)-2)*2,0,45)
        y=np.clip(y+d,0,255).astype(np.uint8)
    elif mode in ('Local contrast','Soften contrast'):
        # Three box passes approximate a wide Gaussian with bounded support.
        low=y
        for _ in range(3):low=cv.blur(low,(65,65))
        gain=.85 if mode=='Local contrast' else -.85
        y=cv.addWeighted(y,1+gain,low,-gain,0)
    else:raise ValueError('Unknown enhancement')
    return cv.cvtColor(cv.merge((y,cr,cb)),cv.COLOR_YCrCb2RGB)

def process(src,mode,stop,notify,grain=12.):
    import cv2 as cv
    cv.setNumThreads(min(4,os.cpu_count() or 1))
    w,h=src.size
    out=Image.new('RGB',src.size)
    pad=98 if mode in ('Local contrast','Soften contrast') else 12
    for top in range(0,h,256):
        if stop.is_set():return None
        bottom=min(top+256,h)
        start=max(0,top-pad)
        chunk=src.crop((0,start,w,min(h,bottom+pad)))
        a=filter_pixels(np.asarray(chunk),mode,grain)
        out.paste(Image.fromarray(a[top-start:bottom-start]),(0,top))
        notify(bottom,h)
    return out

def save_frame(result,path,stop,notify):
    if stop.is_set():return False
    notify('Encoding PNG')
    # Encode once, next to the destination. Publish only complete files.
    fd,name=tempfile.mkstemp(dir=path.parent,suffix='.tmp',prefix='.darkroom-')
    try:
        with os.fdopen(fd,'wb') as f:
            result.save(f,format='PNG',compress_level=1)
        if stop.is_set():return False
        notify('Finishing copy')
        if os.name=='nt':os.rename(name,path)
        else:os.link(name,path)
        return True
    finally:
        Path(name).unlink(missing_ok=True)

import json
from PIL import ImageFilter, ImageStat

SLIDERS=('Reduce grain','Enhance detail','Local contrast','Shadows','Highlights')
GLOBAL=(*COLOR_TOOLS,'Auto Enhance','Restore Faded Colors','Noise & Blur')
LOCAL=('Scratch Repair','Dust & Spots','Reconstruction','Noise & Blur')
BW='Convert to B&W'
TOOLS=sorted(set(GLOBAL+LOCAL+('White Balance','Crop',BW)))
PREF=Path(os.getenv('LOCALAPPDATA',Path.home()))/'OpenFilm'/'Darkroom.json'

def preferences():
    try:
        data=json.loads(PREF.read_text('utf8'))
        if isinstance(data,dict):return data
    except (ValueError,OSError):pass
    return {}

@lru_cache(maxsize=2)
def network(name):
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=min(4,os.cpu_count() or 1)
    return ort.InferenceSession(str(HOME/name),opt,providers=['CPUExecutionProvider'])

def automatic(src):
    small=np.asarray(src.resize((256,256),Image.Resampling.BILINEAR),np.float32)/255
    coeff=network('auto.onnx').run(None,{'rgb':small.transpose(2,0,1)[None].copy()})[0].ravel()
    lut=np.tensordot(coeff,np.load(HOME/'basis.npy',allow_pickle=False),axes=1)
    if not np.isfinite(lut).all():raise ValueError('Invalid color prediction')
    return src.filter(ImageFilter.Color3DLUT(33,np.clip(lut,-.5,1.5).ravel().tolist()))

def reconstruct(src,box,notify):
    import cv2 as cv
    x,y,u,v=box
    n=max(u-x,v-y)
    if n>512 or (u-x)*(v-y)>.3*src.width*src.height:
        raise ValueError('Select a smaller defect, at most 512 pixels across.')
    side=max(96,n*3)
    l,t=(x+u-side)//2,(y+v-side)//2
    a,b,r,s=max(l,0),max(t,0),min(l+side,src.width),min(t+side,src.height)
    crop=np.array(src.crop((a,b,r,s)))
    mask=np.zeros(crop.shape[:2],np.uint8)
    mask[y-b:v-b,x-a:u-a]=255
    def context(im):
        padded=cv.copyMakeBorder(im,b-t,t+side-s,a-l,l+side-r,cv.BORDER_REFLECT)
        return cv.resize(padded,(192,192),interpolation=cv.INTER_AREA)
    rgb=context(crop).astype(np.float32)/127.5-1
    holes=context(mask)
    rgb[holes>0]=1
    valid=(cv.resize(holes,(48,48),interpolation=cv.INTER_AREA)==0).astype('f')
    notify(15,100)
    pred=network('reconstruction.onnx').run(None,dict(rgb=rgb.transpose(2,0,1)[None].copy(),valid=valid[None,None]))[0]
    notify(90,100)
    data=pred[0].transpose(1,2,0)*127.5+127.5
    if not np.isfinite(data).all():raise ValueError('Invalid reconstruction')
    restored=cv.resize(data,(side,side),interpolation=cv.INTER_CUBIC)
    rim=cv.dilate(mask,np.ones((7,7),np.uint8))>mask
    if rim.any():
        shift=np.median(crop[rim]-restored[b-t:s-t,a-l:r-l][rim],axis=0)
        restored+=np.clip(shift,-40,40)
    return Image.fromarray(np.clip(restored[y-t:v-t,x-l:u-l],0,255).astype('uint8'))

def adjustments(plan):
    return tuple(op for op in plan if op[0] not in ('Patch','Crop'))

def repaired(src,plan):
    out=src
    for kind,arg in plan:
        if kind!='Patch':continue
        if out is src:out=src.copy()
        path,box,transform=arg
        with Image.open(path) as patch:out.paste(move(patch,transform),box)
    return out

def rotate_plan(plan,size,t):
    def point(a,b):
        w,h=size
        for _ in range(t[0]):a,b,w,h=h-b,a,h,w
        return (w-a if t[1] else a,b)
    def rotated(op):
        if op[0]=='Crop':
            a,b,r,d=op[1]
            x,y=point(a,b)
            u,v=point(r,d)
            return ('Crop',(min(x,u),min(y,v),max(x,u),max(y,v)))
        if op[0]!='Patch':return op
        path,(x,y,u,v),old=op[1]
        x,y=point(x,y)
        u,v=point(u,v)
        return ('Patch',(path,(min(x,u),min(y,v),max(x,u),max(y,v)),compose(old,t)))
    return tuple(map(rotated,plan))

def effect(im,op,stop,notify):
    k,v=op
    if k==BW:
        gray=im.convert('L').convert('RGB')
        return gray if v==100 else Image.blend(im,gray,v/100)
    if k=='Auto Enhance':return automatic(im)
    if k=='Restore Faded Colors':
        from PIL import ImageEnhance
        return ImageEnhance.Color(ImageOps.autocontrast(im,cutoff=.5)).enhance(1.18)
    if k=='White Balance':return im.point([min(255,round(i*g)) for g in v for i in range(256)])
    if k in ('Shadows','Highlights'):
        x=np.arange(256)/255.
        curve=255*(x+v/50*1.45*x*(1-x)*(1-x if k=='Shadows' else x))
        return im.point(np.clip(curve.round(),0,255).astype(int).tolist()*3)
    if k in GLOBAL:
        val=box_filter(im,(0,0,*im.size),k,stop,notify)
        return val[0] if val else None
    filtered=process(im,'Soften contrast' if v<0 else k,stop,notify,estimate_grain(im) if k=='Reduce grain' else 12.)
    if filtered is not None:return Image.blend(im,filtered,abs(v)/(50 if k=='Local contrast' else 100))

def develop(src,plan,stop,notify,prior=(),current=None):
    if current is not None and plan[:len(prior)]==prior:
        out=current
        plan=plan[len(prior):]
    else:out=src
    out=repaired(out,plan)
    steps=adjustments(plan)
    for i,op in enumerate(steps):
        if stop.is_set():return
        out=effect(out,op,stop,lambda a,b:notify((i+a/b),len(steps)))
        if out is None:return
        notify(i+1,len(steps))
    return out

def cache_image(directory,image,fmt='BMP'):
    with tempfile.NamedTemporaryFile(dir=directory,suffix='.'+fmt.lower(),delete=False) as f:
        image.save(f,format=fmt,compress_level=1)
        return Path(f.name)

def frame_box(plan,src):
    return dict(plan).get('Crop',(0,0,*src.size))

def framed(im,plan):
    box=dict(plan).get('Crop')
    return im.crop(box) if box else im

def applied(row):
    return framed(full_image(row),row.plan)

def full_image(row):
    with Image.open(row.cache) as im:return move(im.copy(),row.delta)

class Studio(tk.Toplevel):
    def __init__(self,app,r,src):
        super().__init__(app)
        self.app,self.row,self.src=app,r,src
        self.index=app.rows.index(r)
        self.pending_step=None
        self.update_title()
        self.geometry(app.prefs.get('editor',f'{min(1360,self.winfo_screenwidth()-60)}x{min(860,self.winfo_screenheight()-100)}'))
        self.minsize(960,480)
        self.prefix=None
        self.plan=r.plan
        self.result=full_image(r) if r.plan else src
        self.cropping=None
        self.bw_seen=BW in dict(self.plan)
        self.bw_drag=False
        self.history,self.future=list(r.history),list(r.future)
        self.q,self.stop=queue.Queue(),threading.Event()
        self.running=self.syncing=self.peek=self.dividing=False
        self.key=self.resize_timer=self.anchor_box=self.origin=self.delay=self.held=None
        self.zoom,self.split=1,.5
        self.cx,self.cy=src.width/2,src.height/2
        self.status=tk.StringVar(value='Scroll to zoom. Right-drag to pan. Hold Space for the original.')
        self.tool=tk.StringVar(value=NO_TOOL)
        self.mode=tk.StringVar(value=app.prefs.get('compare','Side by side'))
        self.controls=[]
        def bar(bottom=False):
            f=ttk.Frame(self,padding=(12,4))
            f.pack(side='bottom' if bottom else 'top',fill='x')
            return f
        def button(f,label,fn,side='left'):
            widget=ttk.Button(f,text=label,command=fn)
            widget.pack(side=side,padx=3)
            self.controls.append(widget)
            return widget
        f=bar()
        ttk.Label(f,text='Tool  ').pack(side='left')
        self.ai=ttk.Combobox(f,textvariable=self.tool,state='readonly',width=21,values=[NO_TOOL,*TOOLS])
        self.ai.pack(side='left')
        self.whole=button(f,'Whole photo',self.whole_photo)
        self.bwbar=ttk.Frame(f)
        self.strength_label=ttk.Label(self.bwbar,width=14)
        self.strength_label.pack(side='left')
        self.strength=ttk.Scale(self.bwbar,from_=0,to=100,length=110,command=self.bw_change)
        self.strength.pack(side='left')
        self.strength.bind('<ButtonPress-1>',lambda e:setattr(self,'bw_drag',True))
        self.strength.bind('<ButtonRelease-1>',lambda e:self.after_idle(self.commit_bw))
        self.controls.append(self.strength)
        self.cropbar=ttk.Frame(f)
        self.dim=ttk.Label(self.cropbar,width=17)
        self.dim.pack(side='left')
        button(self.cropbar,'Full frame',lambda:self.set_crop((0,0,*self.src.size)))
        self.selector=ttk.Combobox(f,textvariable=self.mode,state='readonly',width=13,values=('Side by side','Slider'))
        self.selector.pack(side='left',padx=8)
        self.level=ttk.Label(f,width=13)
        self.level.pack(side='left')
        ttk.Button(f,text='100%',width=6,command=lambda:self.mag(None,0)).pack(side='left')
        self.found=ttk.Label(f)
        self.found.pack(side='right')
        self.sliders,self.labels={},{}
        f=bar()
        for mode in SLIDERS:
            group=ttk.Frame(f)
            group.pack(side='left',expand=True,fill='x',padx=6)
            self.labels[mode]=ttk.Label(group,width=21)
            self.labels[mode].pack(anchor='w')
            signed=mode in SLIDERS[2:]
            slider=ttk.Scale(group,from_=-50 if signed else 0,to=50 if signed else 100,orient='horizontal',
                command=lambda v,m=mode:self.adjust(m,v))
            slider.bind('<ButtonPress-1>',lambda e,m=mode:setattr(self,'held',m))
            slider.bind('<ButtonRelease-1>',lambda e:self.after_idle(self.commit))
            slider.pack(fill='x')
            self.sliders[mode]=slider
            self.controls.append(slider)
        f=bar(True)
        self.prev_btn=button(f,'‹ Previous',lambda:self.step(-1))
        self.next_btn=button(f,'Next ›',lambda:self.step(1))
        self.copy_btn=button(f,'Copy Adjustments',self.copy)
        self.paste_btn=button(f,'Paste Adjustments',self.paste)
        self.clear_btn=button(f,'Discard All Changes',lambda:self.change(()),'right')
        self.apply_btn=tk.Button(f,text='Apply',command=self.apply,font=('Segoe UI',10,'bold'),
                                 bg='#006963',fg='white',activebackground='#075650',activeforeground='white',
                                 relief='flat',padx=20,pady=4)
        self.apply_btn.pack(side='right',padx=(3,16))
        self.controls.append(self.apply_btn)
        self.save=button(f,'Save Copy…',self.write,'right')
        f=bar(True)
        self.cancel=ttk.Button(f,text='Cancel',command=self.stop.set)
        # Reserve the same height during processing to keep the images stationary.
        f.config(height=max(32,self.cancel.winfo_reqheight()+10))
        f.pack_propagate(False)
        self.progress=ttk.Progressbar(f,length=140)
        ttk.Label(f,textvariable=self.status,anchor='w').pack(side='left',expand=True,fill='x')
        body=ttk.Frame(self)
        body.pack(fill='both',expand=True,padx=10)
        body.columnconfigure((0,1),weight=1,uniform='view')
        body.rowconfigure(0,weight=1)
        self.panes=[]
        for i,title in enumerate(('Original','Enhanced')):
            c=tk.Canvas(body,bg='#16242e',highlightthickness=0,width=1,height=1)
            c.grid(row=0,column=i,sticky='nsew',padx=3)
            ttk.Label(body,text=title,font=('Segoe UI',11,'bold')).grid(row=1,column=i,pady=4)
            self.panes.append(c)
            c.bind('<Configure>',self.resized)
            c.bind('<Button-1>',self.press if i==0 else self.pan_start)
            c.bind('<B1-Motion>',self.drag if i==0 else self.pan_move)
            c.bind('<ButtonRelease-1>',self.release_box)
            c.bind('<ButtonPress-3>',self.right_click)
            c.bind('<B3-Motion>',self.pan_move)
            c.bind('<MouseWheel>',lambda e:self.mag(e,1 if e.delta>0 else -1))
            c.bind('<Button-4>',lambda e:self.mag(e,1))
            c.bind('<Button-5>',lambda e:self.mag(e,-1))
        self.panes[0].bind('<Motion>',self.hover)
        self.protocol('WM_DELETE_WINDOW',self.close)
        self.bind('<Escape>',lambda e:self.abort() if self.anchor_box or self.cropping else self.close())
        self.bind('<Control-z>',lambda e:self.travel(False))
        self.bind('<Control-y>',lambda e:self.travel(True))
        self.bind('<Control-c>',lambda e:self.copy())
        self.bind('<Control-v>',lambda e:self.paste())
        self.bind('<KeyPress-space>',lambda e:self.original(True))
        self.bind('<KeyRelease-space>',lambda e:self.original(False))
        self.bind('<FocusOut>',lambda e:self.original(False))
        self.tool.trace_add('write',self.tool_changed)
        self.mode.trace_add('write',self.compare)
        self.restore_tool(app.prefs.get('tool',NO_TOOL))
        self.grab_set()
        self.focus_set()
        self.after(35,self.poll)

    def update_title(self):
        self.title(f'OpenFilm Darkroom   /   Enhance photo   •   Photo {self.index+1} of {len(self.app.rows)}   •   {self.row.path.name}')

    def restore_tool(self,name):
        # Restoring a tool must never initiate a new edit.
        self.restoring=True
        try:self.tool.set(name if name in TOOLS else NO_TOOL)
        finally:self.restoring=False
        if name==BW and BW not in dict(self.plan):
            self.status.set('Move Strength to convert this photo to B&W.')
        elif name==NO_TOOL:self.status.set('Previous and Next apply edits to the review. Select and export photos to keep them.')

    def step(self,delta):
        target=self.index+delta
        if self.running or self.held or self.bw_drag or not 0<=target<len(self.app.rows):return
        if self.delay:
            if self.tool.get()==BW:self.commit_bw()
            else:self.commit()
            if self.running:
                self.pending_step=delta
                return
        row=self.app.rows[target]
        changed=self.plan!=self.row.plan
        def prepare(progress):
            if stamp(row.path)!=row.source:raise ValueError('The next file changed. Reload matches first.')
            raw=preview(row.path,1000000)
            progress(1,3)
            if self.stop.is_set():return ('message','Cancelled.')
            src=move(raw,row.edit)
            result=full_image(row) if row.plan else src
            progress(2,3)
            if self.stop.is_set():return ('message','Cancelled.')
            path=cache_image(self.app.temp.name,self.result) if changed and self.plan else None
            return ('navigate',target,raw,src,result,changed,path)
        self.launch('Applying and opening photo' if changed else 'Opening photo',prepare)

    def navigate(self,event):
        _,target,raw,src,result,changed,path=event
        app=self.app
        if changed:app.retain(self.index,self.plan,path,self.stacks(),refresh=False)
        else:self.row.history,self.row.future=self.stacks()
        self.index=target
        self.row=app.rows[target]
        self.src,self.result,self.plan=src,result,self.row.plan
        self.prefix=None
        self.history=list(self.row.history)
        self.future=list(self.row.future)
        self.bw_seen=BW in dict(self.plan)
        self.held=self.delay=None
        self.peek=self.bw_drag=False
        self.zoom=1
        self.cx,self.cy=src.width/2,src.height/2
        app.cached=(self.row.path,raw)
        app.table.focus(str(target))
        app.table.selection_set(str(target))
        app.table.see(str(target))
        self.update_title()
        self.restore_tool(self.tool.get())
        if changed:self.status.set('Previous photo applied to this review. Select and export photos to keep your edits.')

    def close(self,force=False):
        if self.running:
            self.stop.set()
            self.status.set('Stopping… Close again when finished.')
            return
        if not force and (self.plan!=self.row.plan or self.delay or self.held):
            if not messagebox.askyesno('Enhance photo','Discard changes?',default='yes',parent=self):return
        for timer in (self.delay,self.resize_timer):
            if timer:self.after_cancel(timer)
        self.app.buttons()
        self.app.prefs.update(tool=self.tool.get(),editor=f'{self.winfo_width()}x{self.winfo_height()}',compare=self.mode.get())
        self.destroy()

    def original(self,on):
        if self.cropping and on:return
        if self.peek!=on:
            self.peek=on
            if hasattr(self,'left'):self.paint()

    def compare(self,*args):
        self.abort()
        self.overlay=self.mode.get()=='Slider' and self.tool.get()!='Crop'
        if self.overlay:self.panes[1].grid_remove()
        else:self.panes[1].grid()
        self.panes[0].grid_configure(columnspan=2 if self.overlay else 1)
        self.refresh()

    def resized(self,event):
        if self.resize_timer:self.after_cancel(self.resize_timer)
        self.resize_timer=self.after(45,self.layout_images)

    def layout_images(self):
        if self.resize_timer:self.after_cancel(self.resize_timer)
        self.resize_timer=None
        w,h=self.panes[0].winfo_width(),self.panes[0].winfo_height()
        if min(w,h)<3:return
        x,y,u,v=self.key[0]
        self.scale=min(w/(u-x),h/(v-y))
        size=max(1,round((u-x)*self.scale)),max(1,round((v-y)*self.scale))
        def fit(im):return im.resize(size,Image.Resampling.LANCZOS,box=(x,y,u,v),reducing_gap=2)
        self.left=fit(self.src)
        self.right=fit(self.result) if self.result is not self.src else self.left
        if self.tool.get()=='Crop':
            a,b,r,d=frame_box(self.plan,self.src)
            z=min(w/(r-a),h/(d-b))
            self.right=self.result.resize((max(1,round((r-a)*z)),max(1,round((d-b)*z))),Image.Resampling.LANCZOS,box=(a,b,r,d),reducing_gap=2)
        self.paint()

    def paint(self):
        a,b=self.panes
        right=self.left if self.peek else self.right
        for c,im in ((a,self.left),(b,right)):
            if c is b and self.overlay:break
            c.delete('all')
            c.photo=ImageTk.PhotoImage(im)
            c.create_image(c.winfo_width()//2,c.winfo_height()//2,image=c.photo)
        if self.overlay:self.reveal()
        if self.tool.get()=='Crop' and not self.peek:self.crop_outline(frame_box(self.plan,self.src))

    def reveal(self):
        c=self.panes[0]
        c.delete('split')
        w,h=self.left.size
        l,t=c.winfo_width()//2-w//2,c.winfo_height()//2-h//2
        x=round(self.split*w)
        self.handle=l+x
        if self.peek:return
        if x<w:
            c.slice=ImageTk.PhotoImage(self.right.crop((x,0,w,h)))
            c.create_image(l+x,t,image=c.slice,anchor='nw',tags='split')
        y=t+h//2
        c.create_line(l+x,t,l+x,t+h,fill='white',width=2,tags='split')
        c.create_oval(l+x-14,y-14,l+x+14,y+14,fill='#006963',outline='white',tags='split')
        for direction in (-1,1):
            c.create_polygon(l+x+direction*9,y,l+x+direction*3,y-5,l+x+direction*3,y+5,fill='white',tags='split')

    def crop_pixels(self,box):
        c=self.panes[0]
        x,y,u,v=self.key[0]
        w,h=self.left.size
        ox,oy=c.winfo_width()//2-w//2,c.winfo_height()//2-h//2
        a,b,r,s=box
        return (ox+(a-x)*w/(u-x),oy+(b-y)*h/(v-y),ox+(r-x)*w/(u-x),oy+(s-y)*h/(v-y))

    def crop_outline(self,box):
        c=self.panes[0]
        c.delete('crop')
        x,y,u,v=self.crop_pixels(box)
        l,t,r,b=self.crop_pixels(self.key[0])
        for a,d,j,k in [(l,t,r,min(y,b)),(l,max(v,t),r,b),(l,max(y,t),min(x,r),min(v,b)),(max(u,l),max(y,t),r,min(v,b))]:
            if a<j and d<k:c.create_rectangle(a,d,j,k,fill='black',stipple='gray50',outline='',tags='crop')
        for color,width in (('#112432',3),('white',1)):
            c.create_rectangle(x,y,u,v,outline=color,width=width,tags='crop')
        if self.cropping:
            for i in (1,2):
                a=x+(u-x)*i/3
                d=y+(v-y)*i/3
                c.create_line(a,y,a,v,fill='white',dash=(4,4),tags='crop')
                c.create_line(x,d,u,d,fill='white',dash=(4,4),tags='crop')
        for a in (x,(x+u)/2,u):
            for d in (y,(y+v)/2,v):
                if a!=(x+u)/2 or d!=(y+v)/2:
                    c.create_rectangle(a-4,d-4,a+4,d+4,fill='white',outline='#006963',tags='crop')
        self.dim.config(text=f'{box[2]-box[0]} × {box[3]-box[1]} px')

    def crop_hit(self,e):
        x,y,u,v=self.crop_pixels(frame_box(self.plan,self.src))
        if not (x-10<=e.x<=u+10 and y-10<=e.y<=v+10):return ''
        edge=''
        if min(abs(y-e.y),abs(v-e.y))<=10:edge+='n' if e.y<(y+v)/2 else 's'
        if min(abs(x-e.x),abs(u-e.x))<=10:edge+='w' if e.x<(x+u)/2 else 'e'
        return edge or 'move'

    def hover(self,e):
        if self.tool.get()!='Crop' or not hasattr(self,'left') or self.cropping:return
        hit=self.crop_hit(e)
        cursor={'nw':'top_left_corner','se':'bottom_right_corner','ne':'top_right_corner',
                'sw':'bottom_left_corner','n':'sb_v_double_arrow','s':'sb_v_double_arrow',
                'w':'sb_h_double_arrow','e':'sb_h_double_arrow','move':'fleur'}
        e.widget.config(cursor=cursor.get(hit,'arrow'))

    def crop_drag(self,e):
        edge,(a,b),(x,y,u,v)=self.cropping
        p,q=self.point(e)
        dx,dy=p-a,q-b
        w,h=self.src.size
        if edge=='move':
            dx=max(-x,min(w-u,dx))
            dy=max(-y,min(h-v,dy))
            box=(x+dx,y+dy,u+dx,v+dy)
        else:
            if 'w' in edge:x=max(0,min(x+dx,u-1))
            if 'n' in edge:y=max(0,min(y+dy,v-1))
            if 'e' in edge:u=min(w,max(u+dx,x+1))
            if 's' in edge:v=min(h,max(v+dy,y+1))
            box=(x,y,u,v)
        self.crop_outline(box)
        return box

    def set_crop(self,box):
        self.cropping=None
        if box==frame_box(self.plan,self.src):
            self.crop_outline(box)
            return
        plan=tuple(op for op in self.plan if op[0]!='Crop')
        if box!=(0,0,*self.src.size):plan+=(('Crop',box),)
        self.change(plan)

    def bw_change(self,value):
        n=round(float(value))
        self.strength_label.config(text=f'Strength {n}%')
        if self.syncing or self.running or self.bw_drag:return
        if self.delay:self.after_cancel(self.delay)
        self.delay=self.after(250,self.commit_bw)

    def commit_bw(self):
        self.bw_drag=False
        if self.delay:self.after_cancel(self.delay)
        self.delay=None
        if self.running:return
        n=round(self.strength.get())
        self.bw_seen=True
        plan=tuple((k,n if k==BW else v) for k,v in self.plan if k!=BW or n)
        if n and BW not in dict(plan):plan+=((BW,n),)
        self.change(plan)

    def tool_changed(self,*args):
        self.abort()
        k=self.tool.get()
        for widget in (self.whole,self.bwbar,self.cropbar,self.selector):widget.pack_forget()
        if k!='Crop':self.selector.pack(side='left',before=self.level,padx=8)
        control=self.cropbar if k=='Crop' else self.bwbar if k==BW else self.whole
        control.pack(side='left',before=self.level if k=='Crop' else self.selector,padx=4)
        if k=='Crop' or getattr(self,'last_tool',None)=='Crop':self.zoom=1
        self.last_tool=k
        self.compare()
        self.sync()
        self.panes[0].config(cursor='crosshair' if k in LOCAL or k=='White Balance' else 'fleur')
        if k==BW and not self.bw_seen and not self.restoring:
            self.change(self.plan+((BW,100),))
        tip={'Crop':'Drag an edge, corner or the inside of the frame on Original. Right-click cancels the drag.',
             BW:'Release the strength slider to update the black-and-white preview.',NO_TOOL:'Scroll to zoom. Right-drag to pan. Hold Space for the original.',
             'White Balance':'Click a neutral gray or white area on Original.',
             'Reconstruction':'Draw a small box on Original. AI replaces everything inside and may invent detail.',
             'Noise & Blur':'Draw on Original or click Whole photo.'}
        self.status.set(tip.get(k,'Click Whole photo to process this image.' if k in GLOBAL else 'Draw a box on Original. Right-click to cancel.'))

    def abort(self):
        if self.cropping:
            self.cropping=None
            self.crop_outline(frame_box(self.plan,self.src))
        self.anchor_box=self.origin=None
        self.dividing=False
        self.panes[0].delete('box')

    def right_click(self,e):
        if self.anchor_box or self.dividing or self.cropping:self.abort()
        else:self.pan_start(e)

    def point(self,e):
        c=e.widget
        x,y,u,v=self.key[0]
        w,h=self.left.size
        a=(e.x-(c.winfo_width()//2-w//2))/w
        b=(e.y-(c.winfo_height()//2-h//2))/h
        return round(x+min(1,max(0,a))*(u-x)),round(y+min(1,max(0,b))*(v-y))
    def press(self,e):
        self.abort()
        if not hasattr(self,'left'):return
        if self.tool.get()=='Crop':
            if self.running or self.peek:return
            hit=self.crop_hit(e)
            if hit and not self.running:self.cropping=(hit,self.point(e),frame_box(self.plan,self.src))
            return
        if self.overlay and not self.peek:
            if abs(e.x-self.handle)<=10:
                self.dividing=True
                return
            if e.x>self.handle:return self.pan_start(e)
        if abs(e.x-e.widget.winfo_width()/2)>self.left.width/2 or abs(e.y-e.widget.winfo_height()/2)>self.left.height/2:return
        if self.running or self.delay:return
        k=self.tool.get()
        x,y=self.point(e)
        if k=='White Balance':
            w,h=self.src.size
            sample=self.result.crop((max(0,x-4),max(0,y-4),min(w,x+5),min(h,y+5)))
            rgb=np.array(ImageStat.Stat(sample).mean)
            if min(rgb)<10:return self.status.set('Choose a lighter, neutral area.')
            self.change(self.plan+((k,tuple(np.clip(rgb.mean()/rgb,.45,2.2))),))
        elif k in LOCAL:self.anchor_box=(x,y)
        else:self.pan_start(e)

    def drag(self,e):
        if self.cropping:return self.crop_drag(e)
        if self.dividing:
            self.split=min(1,max(0,.5+(e.x-e.widget.winfo_width()/2)/self.left.width))
            return self.reveal()
        if not self.anchor_box:return self.pan_move(e)
        x,y,u,v=self.key[0]
        w,h=self.left.size
        for c in self.panes[:1]:
            c.delete('box')
            coords=[]
            for a,b in (self.anchor_box,self.box_point(e)):
                coords.extend((c.winfo_width()//2-w//2+w*(a-x)/(u-x),c.winfo_height()//2-h//2+h*(b-y)/(v-y)))
            c.create_rectangle(*coords,outline='#101c22',width=4,tags='box')
            c.create_rectangle(*coords,outline='#50ffe3',width=2,tags='box')
    def box_point(self,e):
        if self.overlay and not self.peek and e.x>self.handle:
            from types import SimpleNamespace
            e=SimpleNamespace(x=self.handle,y=e.y,widget=e.widget)
        return self.point(e)

    def release_box(self,e):
        if self.cropping and e.widget is self.panes[0]:return self.set_crop(self.crop_drag(e))
        anchor=self.anchor_box
        self.abort()
        if not anchor or self.running:return
        x,y=anchor
        u,v=self.box_point(e)
        if min(abs(x-u),abs(y-v))<2:return
        box=(min(x,u),min(y,v),max(x,u),max(y,v))
        k=self.tool.get()
        def work(progress):
            base=repaired(self.src,self.plan)
            if k=='Reconstruction':patch=reconstruct(base,box,progress)
            else:
                result=box_filter(base,box,k,self.stop,progress)
                if not result:return ('message','No defect found. Try a larger box.')
                patch=result[0]
            path=cache_image(self.app.temp.name,patch,'PNG')
            plan=tuple(op for op in self.plan if op[0] in ('Patch','Crop'))+(('Patch',(path,box,(0,0))),)+adjustments(self.plan)
            return ('change',plan,develop(self.src,plan,self.stop,progress))
        self.launch(k,work)

    def whole_photo(self):
        if self.tool.get() in GLOBAL:self.change(self.plan+((self.tool.get(),None),))

    def pan_start(self,e):
        self.origin=(e.x,e.y,self.cx,self.cy)

    def pan_move(self,e):
        if self.zoom==1 or not self.origin:return
        x,y,a,b=self.origin
        self.cx=a+(x-e.x)/self.scale
        self.cy=b+(y-e.y)/self.scale
        self.refresh()

    def mag(self,e,n):
        if self.anchor_box or self.cropping or not hasattr(self,'scale'):return
        old=self.zoom
        self.zoom=1 if not n else min(64,max(1,old*1.4**n))
        if n:
            k=(1-old/self.zoom)/self.scale
            self.cx+=(e.x-e.widget.winfo_width()/2)*k
            self.cy+=(e.y-e.widget.winfo_height()/2)*k
        self.refresh()

    def refresh(self,*args):
        self.level.config(text=f'Zoom: {self.zoom:.0%}')
        def bounds(n,c):
            d=max(1,round(n/self.zoom))
            start=min(n-d,max(0,round(c-d/2)))
            return start,start+d
        l,t,r,b=(0,0,*self.src.size) if self.tool.get()=='Crop' else frame_box(self.plan,self.src)
        x,u=bounds(r-l,self.cx-l)
        y,v=bounds(b-t,self.cy-t)
        x,y,u,v=x+l,y+t,u+l,v+t
        self.cx,self.cy=(x+u)/2,(y+v)/2
        self.key=((x,y,u,v),)
        self.layout_images()

    def sync(self):
        # Keep the user's position during processing. ttk.Scale ignores
        # set() while disabled, so unlock before displaying the final plan.
        for w in self.controls:w.config(state='disabled' if self.running else 'normal')
        if not self.running:
            self.syncing=True
            try:
                values=dict(adjustments(self.plan))
                if BW in values:self.bw_seen=True
                self.strength.set(values.get(BW,0))
                self.bw_change(self.strength.get())
                for k,s in self.sliders.items():
                    s.set(values.get(k,0))
                    self.adjust(k,s.get())
            finally:
                self.syncing=False
        n=len(self.plan)
        self.found.config(text=(f'{n} edit'+('s' if n!=1 else '')+'   •   Ctrl-Z to Undo') if n else '')
        self.ai.config(state='disabled' if self.running else 'readonly')
        if not self.running:
            for w,ok in [(self.prev_btn,self.index>0),(self.next_btn,self.index+1<len(self.app.rows)),(self.whole,self.tool.get() in GLOBAL),(self.save,n),(self.copy_btn,adjustments(self.plan)),
                         (self.paste_btn,self.app.clip),(self.clear_btn,n)]:
                if not ok:w.config(state='disabled')

    def adjust(self,k,v):
        value=round(float(v))
        self.labels[k].config(text=k+'   '+str(value)+('%' if k in SLIDERS[:2] else ''))
        if not self.syncing and not self.held and not self.running:
            if self.delay:self.after_cancel(self.delay)
            self.delay=self.after(300,self.commit)

    def commit(self):
        if self.delay:self.after_cancel(self.delay)
        self.held=self.delay=None
        if self.running:return
        values={k:round(s.get()) for k,s in self.sliders.items()}
        plan=tuple((k,values.get(k,v)) for k,v in self.plan if values.get(k,1))
        self.change(plan+tuple((k,v) for k,v in values.items() if v and k not in dict(plan)))

    def change(self,plan,action='change'):
        if self.running or plan==self.plan:return
        if self.delay:self.after_cancel(self.delay)
        self.delay=self.held=None
        def work(progress):
            if tuple(o for o in plan if o[0]!='Crop')==tuple(o for o in self.plan if o[0]!='Crop'):
                return (action,plan,self.result)
            # Reuse the image just before the last slider on repeated adjustments.
            if self.prefix and plan==self.prefix[0]:return (action,plan,self.prefix[1])
            if plan and plan[-1][0] in (*SLIDERS,BW):
                before=plan[:-1]
                if self.prefix and self.prefix[0]==before:base=self.prefix[1]
                else:base=develop(self.src,before,self.stop,progress,self.plan,self.result)
                if base is None or self.stop.is_set():return ('message','Cancelled.')
                self.prefix=(before,base)
                return (action,plan,effect(base,plan[-1],self.stop,progress))
            return (action,plan,develop(self.src,plan,self.stop,progress,self.plan,self.result))
        self.launch('Processing',work)

    def stacks(self):
        return tuple(self.history),tuple(self.future)

    def travel(self,redo):
        stack=self.future if redo else self.history
        if not self.running and stack:self.change(stack[-1],'redo' if redo else 'undo')
        elif not redo and not self.running and self.plan:
            self.change(self.plan[:-1],'undo_applied')

    def copy(self):
        if not self.running and adjustments(self.plan):
            self.app.clip=adjustments(self.plan)
            self.app.buttons()
            self.status.set('Copied whole-photo adjustments. Local repairs stay with this photo.')
            self.sync()

    def paste(self):
        if not self.running and self.app.clip:
            self.change(tuple(op for op in self.plan if op[0] in ('Patch','Crop'))+self.app.clip)

    def launch(self,label,fn):
        if self.running:return
        self.running=True
        self.abort()
        self.stop.clear()
        self.sync()
        self.started=time.monotonic()
        self.label=label
        self.status.set(label+'…')
        self.cancel.pack(side='right')
        self.progress.pack(side='right',padx=8)
        self.progress.config(value=0)
        def work():
            try:reply=fn(lambda x,n:self.q.put(('progress',100*x/n)))
            except Exception as e:reply=('message',str(e))
            self.q.put(reply)
        threading.Thread(target=work,daemon=True).start()

    def poll(self):
        if self.running:self.status.set(f'{self.label}…   {time.monotonic()-self.started:.1f} s')
        while not self.q.empty():
            event=self.q.get()
            op=event[0]
            if op=='progress':
                self.progress.config(value=event[1])
                continue
            self.running=False
            self.progress.pack_forget()
            self.cancel.pack_forget()
            elapsed=time.monotonic()-self.started
            step=self.pending_step
            self.pending_step=None
            if self.stop.is_set() and op!='saved':
                if op=='navigate' and event[-1]:event[-1].unlink(missing_ok=True)
                self.status.set('Cancelled.')
            elif op=='navigate':self.navigate(event)
            elif op=='message':self.status.set(event[1])
            elif op=='apply':
                self.app.retain(self.index,self.plan,event[1],self.stacks())
                return self.close(True)
            elif op=='saved':self.status.set(f'Saved {event[1]} in {elapsed:.2f} s. Apply to keep these edits in the review.')
            elif event[2] is not None:
                if op=='undo_applied':self.future.append(self.plan)
                elif op=='undo':
                    self.future.append(self.plan)
                    self.history.pop()
                else:
                    self.history.append(self.plan)
                    if op=='redo':self.future.pop()
                    else:self.future.clear()
                self.plan,self.result=event[1:]
                self.refresh()
                self.status.set(f'Finished in {elapsed:.2f} s. Hold Space for the original.')
            self.sync()
            if step and op=='change' and not self.stop.is_set() and event[2] is not None:
                self.step(step)
        self.after(35,self.poll)

    def apply(self):
        if self.running:return
        if self.delay:return self.commit_bw() if self.tool.get()==BW else self.commit()
        if self.plan==self.row.plan:
            self.row.history,self.row.future=self.stacks()
            return self.close(True)
        self.launch('Applying',lambda p:('apply',cache_image(self.app.temp.name,self.result) if self.plan else None))

    def write(self):
        if self.running or not self.plan:return
        p=self.row.path
        path=filedialog.asksaveasfilename(parent=self,title='Save full-resolution copy',initialdir=self.app.prefs.get('save',str(p.parent)),initialfile=p.stem+'-Enhanced.png',defaultextension='.png',filetypes=[('PNG','*.png')])
        if not path:return
        dest=Path(path)
        if dest.suffix.lower()!='.png' or dest.exists():
            return messagebox.showwarning('Save Copy','Choose a new .png filename. Existing files are protected.',parent=self)
        self.app.prefs['save']=str(dest.parent)
        self.launch('Saving PNG',lambda p:('saved',dest.name) if save_frame(framed(self.result,self.plan),dest,self.stop,lambda s:p(1,2)) else ('message','Cancelled.'))

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('OpenFilm Darkroom   •   1.0')
        self.prefs=preferences()
        self.geometry(self.prefs.get('main','1160x750'))
        self.clip=()
        self.dirty=set()
        self.temp=tempfile.TemporaryDirectory(prefix='Darkroom-')
        if os.name=='nt':self.iconbitmap(default=str(HOME/'Darkroom.ico'))
        self.minsize(940,580)
        self.rows=[]
        self.flagged=set()
        self.busy=False
        self.stop=threading.Event()
        self.events=queue.Queue()
        self.controls=[]
        self.folder=tk.StringVar()
        self.pattern=tk.StringVar(value='*')
        self.jpg=tk.BooleanVar(value=True)
        self.tif=tk.BooleanVar()
        for key in ('jpg','tif','pattern','folder'):
            if key in self.prefs:getattr(self,key).set(self.prefs[key])
        self.ocr=tk.BooleanVar()
        self.tags=tk.BooleanVar(value=True)
        self.status=tk.StringVar(value='Choose a folder. Use * for all names or a pattern like Roll07_?? without the extension.')
        self.cached=None
        self.protocol('WM_DELETE_WINDOW',self.close_app)
        style=ttk.Style()
        style.configure('Treeview',rowheight=27)
        parent=self
        def bar():
            f=ttk.Frame(parent)
            f.pack(fill='x',padx=14,pady=5)
            return f
        def add(w,**kwargs):
            w.pack(side='left',padx=3,**kwargs)
            self.controls.append(w)
            return w
        def btn(f,label,fn):return add(ttk.Button(f,text=label,command=fn))
        def ck(f,label,v):add(ttk.Checkbutton(f,text=label,variable=v))
        f=bar()
        logo=Image.open(HOME/'Darkroom.webp').convert('RGBA')
        logo.thumbnail((44,44),Image.Resampling.LANCZOS)
        self.logo=ImageTk.PhotoImage(logo)
        ttk.Label(f,image=self.logo).pack(side='left')
        ttk.Label(f,text='OpenFilm  /  Darkroom',font=('Segoe UI',15,'bold')).pack(side='left',padx=4)
        ttk.Button(f,text='About',width=7,command=self.about).pack(side='right',padx=(12,0))
        ttk.Label(f,text='Originals stay in place. Each export creates a new folder.').pack(side='right')
        f=bar()
        btn(f,'Folder…',self.choose)
        add(ttk.Entry(f,textvariable=self.folder),fill='x',expand=True)
        ttk.Label(f,text='Name pattern').pack(side='left',padx=5)
        add(ttk.Entry(f,textvariable=self.pattern,width=18))
        ck(f,'JPG',self.jpg)
        ck(f,'TIFF',self.tif)
        f=bar()
        btn(f,'Load matches',lambda:self.start('load'))
        self.auto_btn=btn(f,'Auto-rotate all',lambda:self.start('auto'))
        ck(f,'Check reversed text with auto-rotate (slower)',self.ocr)
        btn(f,'Flip all matches',lambda:self.start('flip'))
        self.cancel=ttk.Button(f,text='Cancel',command=self.cancel_job,state='disabled')
        self.cancel.pack(side='right')
        body=ttk.Panedwindow(self,orient='horizontal')
        parent=ttk.Frame(self)
        parent.pack(side='bottom',fill='x')
        body.pack(fill='both',expand=True,padx=16,pady=6)
        left=ttk.Frame(body)
        body.add(left,weight=2)
        self.table=t=ttk.Treeview(left,columns=('file','edit','score','note','count'),show='headings',selectmode='extended')
        for k,title,width in zip(t['columns'],['File','Edit','Score','Review','Enhancements'],[150,80,54,125,105]):
            t.heading(k,text=title)
            t.column(k,width=width,minwidth=45)
        scroll=ttk.Scrollbar(left,command=t.yview)
        scroll.pack(side='right',fill='y')
        t.configure(yscrollcommand=scroll.set)
        t.pack(fill='both',expand=True)
        t.tag_configure('check',background='#ffebc2')
        t.tag_configure('error',background='#ffdad5')
        t.bind('<<TreeviewSelect>>',self.render)
        t.bind('<Double-Button-1>',self.open_row)
        right=ttk.Frame(body)
        body.add(right,weight=3)
        header=ttk.Frame(right)
        header.pack(fill='x',pady=(0,5))
        ttk.Label(header,text='Photo preview',font=('Segoe UI',11,'bold')).pack(side='left')
        ai=tk.Button(header,text='Enhance photo…',command=self.studio,font=('Segoe UI',10,'bold'),bg='#006963',fg='white',activebackground='#075650',activeforeground='white',relief='flat',padx=16,pady=5)
        ai.pack(side='right')
        self.controls.append(ai)
        # The moving rectangle is placed inside a permanent, empty header cell.
        # Neither its position nor visibility contributes to window geometry.
        self.activity=ttk.Frame(header,width=1,height=6)
        self.activity.pack(side='left',fill='x',expand=True,padx=14)
        self.progress=tk.Frame(self.activity,bg='#18a558',borderwidth=0,highlightthickness=0)
        self.activity_timer=None
        f=ttk.Frame(left)
        f.pack(side='bottom',fill='x',before=t,pady=4)
        self.copy_btn=btn(f,'Copy Adjustments',self.copy_row)
        self.paste_btn=btn(f,'Paste Adjustments',self.paste_rows)
        self.remove_btn=btn(f,'Remove Adjustments',self.remove_rows)
        t.bind('<Control-a>',self.select_all)
        t.bind('<Control-c>',lambda e:self.copy_row())
        t.bind('<Control-v>',lambda e:self.paste_rows())
        self.view=Viewer(right)
        self.canvas=self.view.canvas
        self.current=None
        self.caption=self.message_area(right,'center',4)
        self.caption.master.pack_configure(side='bottom',before=self.canvas)
        f=bar()
        btn(f,'Previous',lambda:self.nav(-1))
        btn(f,'Next',lambda:self.nav(1))
        self.next_review=btn(f,'Next to Review (0)',lambda:self.nav(1,True))
        self.mark_reviewed=btn(f,'Mark as Reviewed',self.review)
        self.orientation_keys={}
        for label,key,step in [('90° Left','L',(3,0)),('90° Right','R',(1,0)),('Flip horizontal','F',(0,1))]:
            button=btn(f,label,lambda t=step:self.edit(t))
            button.configure(underline=label.index(key))
            self.orientation_keys[key.lower()]=button
        # Tk on Windows uses Mod1 for Num Lock, whereas X11 uses it for Alt.
        self.orientation_modifiers=0x4 | 0x40 | 0x20000
        if self.tk.call('tk','windowingsystem')!='win32':
            self.orientation_modifiers|=0x8
        self.bind('<KeyPress>',self.orientation_key,add='+')
        btn(f,'Reset rotation/flip',lambda:self.edit(None))
        compare=ttk.Button(f,text='Hold for original')
        compare.pack(side='right')
        for button in f.winfo_children():button.configure(width=-1)
        self.minsize(max(940,70+sum(b.winfo_reqwidth()+6 for b in f.winfo_children())),580)
        compare.bind('<ButtonPress-1>',lambda e:self.render(original=True))
        compare.bind('<ButtonRelease-1>',self.render)
        f=bar()
        ck(f,'Lossless JPG for rotation and flip only. Enhanced photos export as PNG.',self.tags)
        self.save=ttk.Button(f,text='Export selected (0)…',command=self.save_selected,state='disabled')
        self.save.pack(side='right')
        self.buttons()
        self.summary_label=self.message_area(parent,'w',17)
        self.summary_label.configure(textvariable=self.status)
        self.bind('<Control-z>',lambda e:self.history_key(e,False))
        self.bind('<Control-y>',lambda e:self.history_key(e,True))
        self.bind('<Control-v>',lambda e:self.paste_rows() if e.widget is not self.table and not isinstance(e.widget,ttk.Entry) else None)
        for field in (self.folder,self.pattern,self.jpg,self.tif):
            field.trace_add('write',lambda *a:self.status.set('Load matches to update the list. Export uses selected rows only.'))
        self.after(60,self.poll)

    @staticmethod
    def message_area(parent,anchor,pad):
        # Reserve two lines so long file names and status changes cannot resize a preview.
        area=ttk.Frame(parent)
        area.pack(fill='x',padx=pad,pady=(1,4))
        label=ttk.Label(area,text='A\nA',anchor=anchor)
        area.configure(height=label.winfo_reqheight()+2)
        label.configure(text='')
        label.place(relwidth=1,relheight=1)
        area.bind('<Configure>',lambda e:label.configure(wraplength=max(1,e.width-4)))
        return label

    def pulse(self):
        width=self.activity.winfo_width()
        length=min(width,max(16,min(58,width//4)))
        phase=(time.monotonic()-self.activity_start)/.95%2
        x=round((width-length)*(1-abs(phase-1)))
        self.progress.place(x=x,y=0,width=length,height=6)
        self.activity_timer=self.after(20,self.pulse)

    def about(self):
        from importlib import metadata
        import sys
        win=tk.Toplevel(self)
        win.title('About OpenFilm Darkroom')
        win.transient(self)
        win.resizable(False,False)
        frame=ttk.Frame(win,padding=18)
        frame.pack()
        import webbrowser
        header=ttk.Frame(frame)
        header.pack(anchor='w',pady=(0,12))
        logo=Image.open(HOME/'Darkroom.webp').convert('RGBA')
        logo.thumbnail((76,76),Image.Resampling.LANCZOS)
        win.logo=ImageTk.PhotoImage(logo)
        ttk.Label(header,image=win.logo).grid(row=0,column=0,rowspan=3,padx=(0,10))
        ttk.Label(header,text=self.title(),font=('Segoe UI',15,'bold')).grid(row=0,column=1,sticky='w')
        ttk.Label(header,text='© 2026 Mike Ogrinz',font=('Segoe UI',10)).grid(row=1,column=1,sticky='w')
        links=ttk.Frame(header)
        links.grid(row=2,column=1,sticky='w')
        for label,url in [('www.ogrinz.com','https://www.ogrinz.com'),(' / ',None),('https://youtube.com/@ogrinz_labs','https://youtube.com/@ogrinz_labs')]:
            link=ttk.Label(links,text=label)
            link.pack(side='left')
            if url:
                link.config(cursor='hand2',foreground='#006963',font=('Segoe UI',10,'underline'),takefocus=True)
                for key in ('<Button-1>','<Return>'):link.bind(key,lambda e,u=url:webbrowser.open(u))
        ttk.Label(frame,wraplength=450,justify='left',text=(
            'Review, crop and restore scanned photos one frame or one roll at a time. '
            'Darkroom processes photos on your computer and saves edited copies in the folder you choose.'
        )).pack(anchor='w')
        tabs=ttk.Notebook(frame)
        tabs.pack(fill='both',pady=14)
        def page(name,content):
            pane=ttk.Frame(tabs,padding=6)
            tabs.add(pane,text=name)
            box=tk.Text(pane,width=58,height=12,font=('Segoe UI',10),wrap='word',
                        relief='flat',padx=6,pady=5,spacing3=3)
            scroll=ttk.Scrollbar(pane,command=box.yview)
            box.configure(yscrollcommand=scroll.set)
            scroll.pack(side='right',fill='y')
            box.pack(fill='both',expand=True)
            box.insert('1.0',content)
            box.configure(state='disabled')
            return pane,box,scroll
        page('Credits',
             'OpenFilm Darkroom is released under the MIT License.\n\n'
             'Auto Enhance\nImage-Adaptive-3DLUT by Hui Zeng et al. Converted to ONNX and NumPy tables. See AutoEnhance-LICENSE.txt.\n\n'
             'Enhance photo\nReal-ESRGAN general x4v3 by Xintao Wang and contributors (BSD-3-Clause, see Real-ESRGAN-LICENSE.txt) estimates grain on samples. OpenCV filters the full image.\n\n'
             'Colorization and color enrichment\nDDColor Tiny, Kang et al. (ICCV 2023), ONNX by ipsilondev. Apache 2.0. See DDColor-LICENSE.txt.\n\n'
             'Scratch and spot detection, reconstruction, noise and blur restoration\nMicrosoft Bringing Old Photos Back to Life. MIT. See Microsoft-LICENSE.txt. Repair uses OpenCV inpainting.\n\n'
             'Photo rotation\nTinyLens image-orientation-small (int8 ONNX), based on DINOv2 by Meta AI via timm. Apache 2.0.\n'
             'https://huggingface.co/tinylens/image-orientation-small\n\n'
             'Text detection and recognition\nRapidOCR, PaddleOCR models and OpenCV.\n\n'
             'Model execution\nONNX Runtime by Microsoft and contributors.\n\n'
             'Image processing\nNumPy, Pillow, tifffile and imagecodecs.\n\n'
             'Desktop interface\nPython, Tkinter and Tcl/Tk.\n\n'
             'Optional setup tool\nuv by Astral and contributors.')
        pane,box,scroll=page('Licenses','')
        documents={'OpenFilm Darkroom (MIT)':'LICENSE.txt',
            'Auto Enhance (Apache 2.0)':'AutoEnhance-LICENSE.txt',
            'DDColor (Apache 2.0)':'DDColor-LICENSE.txt',
            'Microsoft restoration (MIT)':'Microsoft-LICENSE.txt',
            'Real-ESRGAN (BSD 3-Clause)':'Real-ESRGAN-LICENSE.txt',
            'TinyLens orientation (Apache 2.0)':'MODEL-LICENSE.txt'}
        choice=ttk.Combobox(pane,state='readonly',values=list(documents))
        choice.pack(before=scroll,fill='x',pady=(0,6))
        def notice(event=None):
            path=HOME/documents[choice.get()]
            try:raw=path.read_text('utf-8-sig')
            except OSError:raw='See '+path.name+' in the distribution.'
            paragraphs=[]
            for para in re.split(r'\n\s*\n',raw.strip()):
                lines=[line.strip() for line in para.splitlines()]
                separator='\n' if lines[0].startswith(('Apache License','Copyright')) else ' '
                paragraphs.append(separator.join(lines))
            box.configure(state='normal')
            box.delete('1.0','end')
            box.insert('1.0','\n\n'.join(paragraphs))
            box.yview_moveto(0)
            box.configure(state='disabled')
        choice.bind('<<ComboboxSelected>>',notice)
        choice.current(0)
        notice()
        packages=['Python '+sys.version.split()[0],'Tcl/Tk '+str(win.tk.call('package','provide','Tk'))]
        for dist in metadata.distributions():
            name=dist.metadata.get('Name')
            if name:packages.append(f'{name}  {dist.version}')
        page('Installed Packages','\n'.join(sorted(packages,key=str.casefold)))
        close=ttk.Button(frame,text='Close',command=win.destroy)
        close.pack(anchor='e')
        win.bind('<Escape>',lambda e:win.destroy())
        win.update_idletasks()
        win.geometry('+%d+%d'%(max(0,self.winfo_rootx()+(self.winfo_width()-win.winfo_width())//2),
                               max(0,self.winfo_rooty()+(self.winfo_height()-win.winfo_height())//2)))
        win.grab_set()
        close.focus_set()

    def orientation_key(self,event):
        # Accept Shift and Caps Lock, leave modified shortcuts and text input alone.
        if event.state & self.orientation_modifiers:return
        button=self.orientation_keys.get(event.keysym.casefold())
        if button is None or self.busy or len(self.table.selection())!=1:return
        if isinstance(event.widget,(tk.Entry,ttk.Entry,tk.Text)) or self.grab_current():return
        button.invoke()
        return 'break'

    def history_key(self,event,redo):
        if self.busy or len(self.table.selection())!=1:return
        if isinstance(event.widget,(tk.Entry,ttk.Entry,tk.Text)) or self.grab_current():return
        i=self.selected()
        r=self.rows[i]
        stack=r.future if redo else r.history
        if not stack:return
        plan=stack[-1]
        stacks=(r.history+(r.plan,),r.future[:-1]) if redo else (r.history[:-1],r.future+(r.plan,))
        self.status.set(('Redoing' if redo else 'Undoing')+' enhancement…')
        self.begin(self.restore_job,100,i,plan,stacks,redo)
        return 'break'

    def restore_job(self,i,plan,stacks,redo):
        r=self.rows[i]
        if stamp(r.path)!=r.source:raise ValueError('Source file changed. Reload matches first.')
        path=None
        if plan:
            def progress(a,b):self.events.put(('progress',round(95*a/b)))
            # A crop only changes the viewport. Reuse the full frame if possible.
            if r.cache and tuple(op for op in plan if op[0]!='Crop')==tuple(op for op in r.plan if op[0]!='Crop'):
                result=full_image(r)
            else:
                src=move(preview(r.path,1000000),r.edit)
                result=develop(src,plan,self.stop,progress)
            if self.stop.is_set():return 'Canceled. No changes applied.'
            path=cache_image(self.temp.name,result)
        if self.stop.is_set():
            if path:path.unlink(missing_ok=True)
            return 'Canceled. No changes applied.'
        self.events.put(('retain',i,plan,path,stacks))
        self.events.put(('progress',100))
        return ('Redo' if redo else 'Undo')+'   •   '+r.path.name+f'   •   {len(plan)} enhancement'+('' if len(plan)==1 else 's')

    def retain(self,i,plan,path,stacks=None,refresh=True):
        r=self.rows[i]
        if path:
            with Image.open(path) as image:r.frame_size=image.size
        if stacks is not None:r.history,r.future=stacks
        elif plan!=r.plan:
            r.history=r.history+(r.plan,)
            r.future=()
        if r.cache:r.cache.unlink(missing_ok=True)
        r.plan,r.cache,r.delta=plan,path,(0,0)
        self.dirty.add(i)
        self.show(i,r)
        if refresh and self.selected()==i:self.render()
        self.summary()

    def review(self):
        if self.busy or len(self.table.selection())!=1:return
        i=self.selected()
        row=self.rows[i]
        if not row.note.startswith('Check'):return
        row.note='Reviewed'
        self.show(i,row)
        self.buttons()
        self.caption.configure(text=f'{row.path.name}   •   '+describe(row.edit)+'   Reviewed')
        self.summary()

    def select_all(self,event):
        if not self.busy:self.table.selection_set(*self.table.get_children())
        return 'break'

    def buttons(self):
        ids=[int(i) for i in self.table.selection() if int(i)<len(self.rows)]
        self.save.configure(text=f'Export selected ({len(ids)})…',
                            state='normal' if ids and not self.busy else 'disabled')
        if not self.busy:
            self.auto_btn.configure(text=f'Auto-rotate selected ({len(ids)})' if ids else 'Auto-rotate all')
        count=len(self.flagged)
        self.next_review.configure(text=f'Next to Review ({count})',
                                   state='normal' if count and not self.busy else 'disabled')
        can_mark=len(ids)==1 and self.rows[ids[0]].note.startswith('Check')
        self.mark_reviewed.configure(state='normal' if can_mark and not self.busy else 'disabled')
        eligible=any(adjustments(self.rows[i].plan) for i in ids)
        for button,ok in ((self.copy_btn,len(ids)==1 and eligible),(self.paste_btn,ids and self.clip),(self.remove_btn,eligible)):
            button.configure(state='normal' if ok and not self.busy else 'disabled')

    def remove_rows(self):
        if self.busy:return
        ids=[int(i) for i in self.table.selection() if adjustments(self.rows[int(i)].plan)]
        if not ids:return
        if len(self.table.selection())>1 and not messagebox.askyesno('Remove Adjustments',f'Remove whole-photo adjustments from {len(ids)} selected photo(s)? Crops, repairs and orientation will stay in place.',default='no'):return
        self.begin(self.paste_job,len(ids),ids,())

    def copy_row(self):
        if len(self.table.selection())!=1:return
        i=self.selected()
        if self.busy or i is None:return
        recipe=adjustments(self.rows[i].plan)
        if not recipe:return self.status.set('Apply some whole-photo adjustments first.')
        self.clip=recipe
        self.buttons()
        self.status.set(f'Copied {len(recipe)} adjustments. Ctrl-click or Shift-click target photos and press Ctrl-V.')

    def paste_rows(self):
        if self.busy:return
        if not self.clip:return self.status.set('Copy adjustments from an enhanced photo first.')
        ids=[int(i) for i in self.table.selection()]
        if not ids:return
        if len(ids)>1 or any(adjustments(self.rows[i].plan) for i in ids):
            if not messagebox.askyesno('Paste Adjustments',f'Replace whole-photo adjustments on {len(ids)} photos? Crops, local repairs and rotations will stay in place.'):return
        self.begin(self.paste_job,len(ids),ids,self.clip)

    def paste_job(self,ids,clip):
        action="Paste" if clip else "Removal"
        for n,i in enumerate(ids):
            if self.stop.is_set():return action+' cancelled. Completed photos retain their edits.'
            r=self.rows[i]
            if stamp(r.path)!=r.source:raise ValueError('Changed source file '+r.path.name)
            plan=tuple(op for op in r.plan if op[0] in ('Patch','Crop'))+clip
            self.events.put(('stage',f'Processing {n+1} of {len(ids)}   •   {r.path.name}'))
            if plan==r.plan:
                self.events.put(('progress',n+1))
                continue
            if not plan:
                self.events.put(('retain',i,(),None))
                self.events.put(('progress',n+1))
                continue
            src=move(preview(r.path,1000000),r.edit)
            result=develop(src,plan,self.stop,lambda a,b:None)
            if self.stop.is_set():return action+' cancelled. Completed photos retain their edits.'
            self.events.put(('retain',i,plan,cache_image(self.temp.name,result)))
            self.events.put(('progress',n+1))
        if not clip:return f'Removed whole-photo adjustments from {len(ids)} photo(s).'
        return f'Applied adjustments to {len(ids)} photos. Select and export photos to keep them.'

    def remember(self):
        self.prefs.update(main=f'{self.winfo_width()}x{self.winfo_height()}',folder=self.folder.get(),pattern=self.pattern.get(),jpg=self.jpg.get(),tif=self.tif.get())
        try:
            PREF.parent.mkdir(parents=True,exist_ok=True)
            PREF.write_text(json.dumps(self.prefs),'utf8')
        except OSError:pass

    def invalidate(self,*args):
        self.temp.cleanup()
        self.temp=tempfile.TemporaryDirectory(prefix='Darkroom-')
        self.dirty=set()
        self.save.configure(state='disabled')
        self.table.delete(*self.table.get_children())
        self.rows.clear()
        self.flagged.clear()
        self.cached=None
        self.render()
        self.status.set('Load matches, auto-rotate or flip all using the current filters.')

    def choose(self):
        path=filedialog.askdirectory(initialdir=self.folder.get() or None)
        if path:self.start('load',chosen=path)

    def selected(self):
        ids=self.table.selection()
        return int(self.table.focus() if self.table.focus() in ids else ids[0]) if ids else None

    def nav(self,delta,flag=False):
        if not self.rows:return
        n=len(self.rows)
        for step in range(1,n+1):
            current=self.selected()
            if current is None:current=-1 if delta>0 else 0
            i=(current+delta*step)%n
            if not flag or i in self.flagged:
                self.table.selection_set(str(i))
                self.table.focus(str(i))
                self.table.focus_set()
                self.table.see(str(i))
                return
        self.status.set('No flagged photos.')

    def render(self,event=None,original=False):
        self.buttons()
        i=self.selected()
        self.caption.configure(text='')
        if i is None and self.rows:i=0
        if i is None or i>=len(self.rows):
            self.current=None
            self.view.show(None)
            return
        r=self.rows[i]
        try:
            if self.cached is None or self.cached[0]!=r.path:
                self.cached=None
                self.view.show(None,msg='Loading…')
                self.cached=(r.path,preview(r.path,1000000))
            im=self.cached[1] if original else (applied(r) if r.plan else move(self.cached[1],r.edit))
            self.view.show(im,self.current!=r.path)
            self.current=r.path
            self.caption.configure(text=f'{r.path.name}   •   '+('Original' if original else describe(r.edit)+'   '+r.note))
        except Exception as e:self.view.show(None,msg=str(e))

    def open_row(self,event):
        if self.busy or self.table.identify_region(event.x,event.y)!='cell':return
        iid=self.table.identify_row(event.y)
        if iid:
            self.table.selection_set(iid)
            self.table.focus(iid)
            self.render()
            self.studio()
            return 'break'

    def studio(self):
        i=self.selected()
        if self.busy:return
        if len(self.table.selection())>1:return messagebox.showinfo('Enhance photo','Select a single photo to edit.')
        if i is None or not self.cached or not self.view.im:
            return messagebox.showinfo('Enhance photo','Load matches and select a photo first.')
        r=self.rows[i]
        if r.path!=self.cached[0] or not r.path.exists() or stamp(r.path)!=r.source:
            return messagebox.showwarning('Enhance photo','File changed. Reload matches first.')
        Studio(self,r,move(self.cached[1],r.edit))

    def show(self,i,r):
        tags=('error',) if r.note.startswith('Error') else ('check',) if r.note.startswith('Check') else ()
        if tags:self.flagged.add(i)
        else:self.flagged.discard(i)
        self.next_review.configure(text=f'Next to Review ({len(self.flagged)})',
                                   state='normal' if self.flagged and not self.busy else 'disabled')
        values=(r.path.name,describe(r.edit),r.score,r.note,len(r.plan))
        if i==len(self.rows):
            self.rows.append(r)
            self.table.insert('','end',iid=str(i),values=values,tags=tags)
            if i==0:self.table.focus('0')
        else:self.table.item(str(i),values=values,tags=tags)

    def edit(self,t):
        i=self.selected()
        if i is None or self.busy:return
        r=self.rows[i]
        k,m=r.edit
        step=t or (k if m else -k%4,m)
        self.transform(r,step)
        self.dirty.add(i)
        if not r.note.startswith('Error'):r.note='Manual'
        r.score=''
        self.show(i,r)
        self.render()
        self.summary()

    @staticmethod
    def transform(r,step):
        if r.frame_size:
            size=r.frame_size
            r.plan=rotate_plan(r.plan,size,step)
            r.history=tuple(rotate_plan(plan,size,step) for plan in r.history)
            r.future=tuple(rotate_plan(plan,size,step) for plan in r.future)
            if step[0]%2:r.frame_size=size[::-1]
            if r.cache:r.delta=compose(r.delta,step)
        r.edit=compose(r.edit,step)

    def summary(self):
        n=sum(r.edit!=(0,0) or bool(r.plan) for r in self.rows)
        flagged=len(self.flagged)
        self.status.set(f'{len(self.rows)} matches    •    {n} edits    •    {flagged} to review    •    Flip is left to right. Select rows to export. Ctrl+A selects all.')

    def begin(self,fn,total,*args):
        self.busy=True
        self.stop.clear()
        for w in self.controls+[self.save]:w.configure(state='disabled')
        self.cancel.configure(state='normal')
        self.job_total=total
        self.activity_start=time.monotonic()
        self.pulse()
        def work():
            try:msg=fn(*args)
            except Exception as e:msg='Failed: '+str(e)
            self.events.put(('done',msg))
        threading.Thread(target=work,daemon=True).start()

    def start(self,mode,chosen=None):
        if self.busy:return
        if mode=='auto' and self.rows:
            ids=tuple(map(int,self.table.selection())) or tuple(range(len(self.rows)))
            self.auto_btn.configure(text=f'Auto-rotating ({len(ids)})')
            self.status.set('Loading the local orientation model…')
            self.begin(self.rotate_rows,len(ids),[(i,self.rows[i]) for i in ids],self.ocr.get())
            return
        path=chosen or self.folder.get().strip().strip('"')
        folder=Path(path)
        if not path or not folder.is_dir():
            return messagebox.showwarning('Folder','Choose an existing folder.')
        try:files=match(folder,self.pattern.get().strip() or '*',self.jpg.get(),self.tif.get())
        except OSError as e:return messagebox.showerror('Folder',str(e))
        if not files and self.rows and not chosen:
            return messagebox.showinfo('No matches','Check the formats and name pattern. Leave off the extension. The current review was kept.')
        if self.dirty or any(r.plan or r.edit!=(0,0) or r.note=='Manual' for r in self.rows):
            if not messagebox.askyesno('New review','Replace the current edits with a fresh review from the originals?'):return
        if chosen:self.folder.set(chosen)
        self.invalidate()
        if not files:
            return self.status.set('No matches. Check the formats and name pattern, then click Load matches.')
        self.table.focus_set()
        self.status.set('Loading the local orientation model…' if mode=='auto' else 'Reading matches…')
        self.begin(self.analyze,len(files),files,mode,self.ocr.get())

    def analyze(self,files,mode,ocr):
        jobs=[]
        # Index all matches before inference, including when Cancel arrives during startup.
        for i,p in enumerate(files):
            if mode!='auto' and self.stop.is_set():return 'Loading stopped.'
            r=Row(p,(0,0))
            try:
                r.source=stamp(p)
                if mode=='flip':r.edit=(0,1)
            except Exception as e:r.note='Error • '+str(e)
            if mode=='auto':
                jobs.append((i,r))
                self.events.put(('indexed',i,r))
            else:self.events.put(('row',i,r))
        return self.rotate_rows(jobs,ocr) if mode=='auto' else ''

    def rotate_rows(self,jobs,ocr):
        total=len(jobs)
        completed=0
        detector=None
        for i,old in jobs:
            if self.stop.is_set():break
            if detector is None:detector=Detector(ocr)
            if self.stop.is_set():break
            r=replace(old,score='',note='')
            try:
                if stamp(r.path)!=old.source:raise ValueError('File changed. Reload matches first.')
                im=preview(r.path,1350 if ocr else 600)
                k,score=detector.predict(im)
                r.score=f'{score:.0%}'
                if score<.80:
                    r.note='Check rotation • suggested '+describe((k,0))
                    if ocr:
                        choices=[]
                        for j in (k,(k+2)%4):
                            for m in (0,1):
                                if self.stop.is_set():break
                                weight,words=detector.words(move(im,(j,m)))
                                choices.append((weight,j,m,words))
                        choices.sort(reverse=True)
                        if len(choices)==4:
                            weight,j,m,words=choices[0]
                            if weight>=5 and weight>=2*choices[1][0]+3:
                                r.edit=(j,m)
                                r.note=('Check flip • ' if m else 'Check text • ')+words
                else:
                    r.edit=(k,old.edit[1])
                    if ocr and not self.stop.is_set():
                        m,r.note=detector.mirror(move(im,r.edit))
                        r.edit=(k,m)
                if r.edit!=old.edit:
                    target=r.edit
                    r.edit=old.edit
                    k,m=old.edit
                    inverse=(k if m else (-k)%4,m)
                    self.transform(r,compose(inverse,target))
            except Exception as e:r=replace(old,note='Error • '+str(e))
            if self.stop.is_set():break
            completed+=1
            self.events.put(('rotation',i,r,completed))
        if completed<total:
            return f'Auto-rotate canceled. {completed} of {total} checked. Remaining photos unchanged.'
        return 'Auto-rotate finished. 1 photo checked.' if completed==1 else f'Auto-rotate finished. {completed} photos checked.'

    def save_selected(self):
        if self.busy:return
        jobs=tuple((int(i),self.rows[int(i)]) for i in self.table.selection())
        if not jobs:return
        n=sum(r.edit!=(0,0) or bool(r.plan) for _,r in jobs)
        flags=sum(r.note.startswith(('Check','Error')) for _,r in jobs)
        prompt=(f'Export selected photos to a new subfolder?  ({len(jobs)})\n\n'
                f'Edited: {n}    Flagged: {flags}\n'
                'Proposed flips will be applied. Unchanged photos in the selection will be copied.')
        if not messagebox.askyesno('Export selected',prompt):return
        folder=filedialog.askdirectory(title='Choose parent folder for exported copies',initialdir=self.prefs.get('export',str(jobs[0][1].path.parent)))
        if not folder:return
        self.prefs['export']=folder
        self.begin(self.write_selected,len(jobs),jobs,self.tags.get(),folder)

    def write_selected(self,jobs,tags,folder):
        out=Path(tempfile.mkdtemp(prefix=datetime.now().strftime('Darkroom-%Y%m%d-%H%M%S-'),dir=folder))
        saved=[]
        bad=0
        with (out/'review.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            report=csv.writer(stream)
            report.writerow(['File','Edit','Rotation score','Review','Enhancements','Result'])
            for i,(index,r) in enumerate(jobs):
                if self.stop.is_set():break
                try:
                    export(r,out,tags)
                    result='Saved'
                    saved.append(index)
                except Exception as e:
                    result=str(e)
                    bad+=1
                report.writerow([("'"+r.path.name if r.path.name.startswith(('=','+','-','@')) else r.path.name),describe(r.edit),r.score,r.note,len(r.plan),result])
                self.events.put(('progress',i+1))
        self.events.put(('exported',saved))
        return ('Stopped. ' if self.stop.is_set() else '')+f'{len(saved)} saved, {bad} failed. See review.csv in {out}'

    def poll(self):
        for _ in range(80):
            try:event=self.events.get_nowait()
            except queue.Empty:break
            if event[0]=='indexed':
                self.show(*event[1:])
                continue
            if event[0]=='rotation':
                _,i,row,count=event
                if row.edit!=self.rows[i].edit:self.dirty.add(i)
                self.rows[i]=row
                self.show(i,row)
                self.status.set(f'Auto-rotate • {count} of {self.job_total} checked')
                continue
            if event[0]=='retain':
                self.retain(*event[1:])
                continue
            if event[0]=='exported':
                self.dirty.difference_update(event[1])
                continue
            if event[0]=='stage':
                self.status.set(event[1])
                continue
            if event[0]=='done':
                self.after_cancel(self.activity_timer)
                self.activity_timer=None
                self.progress.place_forget()
                self.busy=False
                for w in self.controls:w.configure(state='normal')
                self.render()
                self.cancel.configure(state='disabled')
                self.summary()
                if event[1]:
                    self.status.set(event[1])
                    if event[1].startswith('Failed:'):messagebox.showerror('OpenFilm Darkroom',event[1])
            else:
                if event[0]=='row':
                    self.show(*event[1:])
                    if event[2].edit!=(0,0):self.dirty.add(event[1])
                n=event[1]+int(event[0]=='row')
                self.status.set(f'{n} of {self.job_total} completed')
        self.after(60,self.poll)

    def cancel_job(self):
        self.stop.set()
        self.status.set('Stopping after the current operation…')

    def close_app(self):
        if self.busy:self.cancel_job()
        else:
            if self.dirty and not messagebox.askyesno('OpenFilm Darkroom','Discard unexported changes and quit?',default='no'):return
            self.remember()
            self.temp.cleanup()
            self.destroy()

if __name__=='__main__':
    App().mainloop()
