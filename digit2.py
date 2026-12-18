import numpy as np
from PIL import Image
im=np.array(Image.open('fig5crop.png').convert('RGB')).astype(int)
r,g,b=im[...,0],im[...,1],im[...,2]
dark=(r<100)&(g<100)&(b<100)
x0,x12=165.,1182.;y0,y1=590.,89.
pts=[]
for x in range(170,1185,3):
    ys=np.where(dark[90-30:588,x])[0]+60
    ys=ys[ys>92] if x<610 and x>320 else ys
    # drop legend zone
    if 320<x<605: ys=ys[ys>90]
    if len(ys)==0: continue
    # take median of the largest connected cluster
    cl=np.split(ys,np.where(np.diff(ys)>4)[0]+1); c=max(cl,key=len)
    pts.append(((x-x0)/(x12-x0)*12,(y0-np.median(c))/(y0-y1)))
pts=np.array(pts); np.save('digit_black.npy',pts)
print(len(pts),pts[:5],pts[-3:])
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
plt.plot(pts[:,0],pts[:,1],'k.');plt.savefig('digcheck.png',dpi=80)
