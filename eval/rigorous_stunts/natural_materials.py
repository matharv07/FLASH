"""Build terrain albedo from natural surface tiles; preserve all collision geometry."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
ASSETS=Path(__file__).resolve().parent/'assets'/'natural_materials'

def prepare():
    atlas=Image.open(ASSETS/'surface_atlas.png').convert('RGB')
    w,h=atlas.size
    for name,box in [('grass',(0,0,w//2,h//2)),('mud',(w//2,0,w,h//2)),('bark',(0,h//2,w//2,h)),('foliage',(w//2,h//2,w,h))]:
        tile=atlas.crop(box)
        tile.save(ASSETS/f'{name}_albedo.png')
        # Derived artistic maps, not measured scan data. Classic renderer ignores them.
        gray=np.asarray(tile.convert('L').filter(ImageFilter.GaussianBlur(1)),dtype=float)/255
        gy,gx=np.gradient(gray);normal=np.dstack([-gx*3,-gy*3,np.ones_like(gray)])
        normal/=np.linalg.norm(normal,axis=2,keepdims=True)
        Image.fromarray(np.uint8(np.clip((normal*.5+.5)*255,0,255))).save(ASSETS/f'{name}_normal.png')
        rough=np.clip(.8+(gray-.5)*.12,.65,.95)
        if name=='mud':rough=np.clip(.6+(gray-.5)*.2,.4,.8)
        Image.fromarray(np.uint8(rough*255)).save(ASSETS/f'{name}_roughness.png')
        Image.fromarray(np.uint8(np.clip(.8+.2*gray,0,1)*255)).save(ASSETS/f'{name}_ao.png')

def terrain(output):
    if not (ASSETS/'grass_albedo.png').exists():prepare()
    w,h=4096,1024
    grass=Image.open(ASSETS/'grass_albedo.png').resize((128,128))
    mud=Image.open(ASSETS/'mud_albedo.png').resize((128,128))
    def tiled(tile):
        out=Image.new('RGB',(w,h))
        for x in range(0,w,128):
            for y in range(0,h,128):out.paste(tile,(x,y))
        return np.asarray(out,dtype=np.float32)
    g,m=tiled(grass),tiled(mud)
    x,y=np.meshgrid(np.linspace(-3,85,w),np.linspace(-6,6,h))
    center=1.4*np.sin(2*np.pi*np.clip(x,0,75)/75)
    wear=np.exp(-((y-center)/.8)**2)*(.18+.12*np.sin(x*.37)**2)
    ruts=np.clip((x-14)/1.2,0,1)*(1-np.clip((x-23)/1.2,0,1))
    mask=np.maximum(wear,ruts*np.exp(-((y-center)/1.0)**2)*.92)
    patch=.08*np.sin(.85*x+1.2*y)*np.cos(.3*x-.7*y)
    blend=np.clip(mask+patch,0,1)[...,None]
    rgb=g*(1-blend)+m*blend
    dry=(.5+.5*np.sin(x*.3+y*.8))*np.clip(np.sin(x*.55-y),0,1)*.12
    rgb=rgb*(1-dry[...,None])+np.array([132,116,67])*dry[...,None]
    Image.fromarray(np.uint8(np.clip(rgb,0,255))).save(output)
    return ASSETS
