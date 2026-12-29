"""Compact YOLOv5-style three-scale anchor detector implemented in PyTorch."""
import torch
from torch import nn
from torch.nn import functional as F

WIDTH, HEIGHT = 320, 192
STRIDES = (8, 16, 32)
ANCHORS = (((5,5),(9,6),(11,10)), ((14,12),(20,10),(18,21)), ((27,18),(35,29),(47,31)))

class Conv(nn.Sequential):
    def __init__(self, a,b,k=1,s=1,p=None):
        super().__init__(nn.Conv2d(a,b,k,s,k//2 if p is None else p,bias=False),nn.BatchNorm2d(b,eps=.001,momentum=.03),nn.SiLU())

class Bottleneck(nn.Module):
    def __init__(self,c,shortcut):
        super().__init__()
        self.layers=nn.Sequential(Conv(c,c),Conv(c,c,3));self.shortcut=shortcut
    def forward(self,x):
        y=self.layers(x)
        return x+y if self.shortcut else y

class C3(nn.Module):
    def __init__(self,a,b,n=1,shortcut=True):
        super().__init__()
        c=b//2
        self.left=nn.Sequential(Conv(a,c),*(Bottleneck(c,shortcut) for _ in range(n)))
        self.right=Conv(a,c);self.out=Conv(2*c,b)
    def forward(self,x):return self.out(torch.cat((self.left(x),self.right(x)),1))

class SPPF(nn.Module):
    def __init__(self,c):
        super().__init__();self.reduce=Conv(c,c//2);self.pool=nn.MaxPool2d(5,1,2);self.out=Conv(2*c,c)
    def forward(self,x):
        a=self.reduce(x);b=self.pool(a);c=self.pool(b)
        return self.out(torch.cat((a,b,c,self.pool(c)),1))

class YOLO(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(Conv(3,16,6,2,2),Conv(16,32,3,2),C3(32,32),Conv(32,64,3,2),C3(64,64,2))
        self.stage4=nn.Sequential(Conv(64,128,3,2),C3(128,128,3))
        self.stage5=nn.Sequential(Conv(128,256,3,2),C3(256,256),SPPF(256),Conv(256,128))
        self.up4=nn.Sequential(C3(256,128,1,False),Conv(128,64))
        self.up3=C3(128,64,1,False)
        self.down4=Conv(64,64,3,2);self.mix4=C3(128,128,1,False)
        self.down5=Conv(128,128,3,2);self.mix5=C3(256,256,1,False)
        self.heads=nn.ModuleList(nn.Conv2d(c,3*9,1) for c in (64,128,256))
        with torch.no_grad():
            for head in self.heads:head.bias.view(3,9)[:,4].fill_(-4.)
    def forward(self,x):
        a=self.stem(x);b=self.stage4(a);c=self.stage5(b)
        up=lambda x:F.interpolate(x,scale_factor=2,mode='nearest')
        d=self.up4(torch.cat((up(c),b),1));e=self.up3(torch.cat((up(d),a),1))
        f=self.mix4(torch.cat((self.down4(e),d),1));g=self.mix5(torch.cat((self.down5(f),c),1))
        out=[]
        for h,m in zip(self.heads,(e,f,g)):
            z=h(m);n,_,y,x=z.shape
            out.append(z.view(n,3,9,y,x).permute(0,1,3,4,2))
        return out

def decode(raw,level):
    stride=STRIDES[level]
    y,x=torch.meshgrid(torch.arange(raw.shape[2],device=raw.device),torch.arange(raw.shape[3],device=raw.device),indexing='ij')
    grid=torch.stack((x,y),-1)
    anchor=raw.new_tensor(ANCHORS[level]).view(1,3,1,1,2)
    c=(2*raw[...,:2].sigmoid()-.5+grid)*stride
    s=(2*raw[...,2:4].sigmoid()).square()*anchor
    return torch.cat((c-s/2,c+s/2),-1)

def iou(a,b):
    overlap=(torch.minimum(a[...,2:],b[...,2:])-torch.maximum(a[...,:2],b[...,:2])).clamp(min=0).prod(-1)
    aa=(a[...,2:]-a[...,:2]).clamp(min=0).prod(-1);bb=(b[...,2:]-b[...,:2]).clamp(min=0).prod(-1)
    return overlap/(aa+bb-overlap+1e-7)

def detections(raw,threshold=.2):
    coords=torch.cat([decode(z,j).reshape(z.shape[0],-1,4) for j,z in enumerate(raw)],1)
    conf=torch.cat([(z[...,4:5].sigmoid()*z[...,5:].sigmoid()).reshape(z.shape[0],-1,4) for z in raw],1)
    result=[]
    for box,scores in zip(coords,conf):
        vals,labels=scores.max(-1);idx=torch.where(vals>=threshold)[0]
        idx=idx[vals[idx].argsort(descending=True)[:150]];one=[]
        while len(idx) and len(one)<25:
            k=idx[0];b=box[k].clamp(min=0);b=torch.minimum(b,b.new_tensor([WIDTH,HEIGHT,WIDTH,HEIGHT]))
            one.append((int(labels[k]),float(vals[k]),b.tolist()));idx=idx[1:]
            idx=idx[(labels[idx]!=labels[k])|(iou(box[idx],b)<.45)]
        result.append(one)
    return result
