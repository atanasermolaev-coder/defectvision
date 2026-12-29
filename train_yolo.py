import argparse, csv, io, json, math, random, time, hashlib
from pathlib import Path
from zipfile import ZipFile
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from yolo import YOLO, WIDTH as W, HEIGHT as H, STRIDES, ANCHORS, decode, detections, iou

ROOT=Path(__file__).resolve().parent
TEST={11,22,25,74,89,100,103,122,127}
VAL={17,55,78,106}
NAMES=['tear_or_cut','dent','torn_label','folded_lid_edge']

def load_data(source, labels):
    sets={key:[] for key in ('train','val','test')}
    with ZipFile(labels) as z:
        for row in csv.DictReader(io.StringIO(z.read('manifest.csv').decode('utf-8-sig')),delimiter=';'):
            if row['status']!='annotated':continue
            if not (source/row['source_path']).is_file():
                print('Missing source:',row['id'],row['source_path'],flush=True);continue
            raw=(source/row['source_path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row['sha256']:raise ValueError(row['source_path'])
            image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
            rgb=cv2.cvtColor(cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            targets=np.array([list(map(float,s.split())) for s in z.read(row['label_path']).splitlines()],dtype=np.float32)
            targets[:,1:]*=[W,H,W,H]
            group=int(row['series_id']);key='test' if group in TEST else 'val' if group in VAL else 'train'
            sets[key].append((rgb,targets,int(row['id']),group))
    return sets

def transform(sample,augment):
    img,targets,*_=sample;t=targets.copy()
    if augment:
        scale=random.uniform(.78,1.42);ang=random.uniform(-12,12)
        matrix=cv2.getRotationMatrix2D((W/2,H/2),ang,scale)
        matrix[:,2]+=[random.uniform(-.25,.25)*W,random.uniform(-.22,.22)*H]
        img=cv2.warpAffine(img,matrix,(W,H),borderMode=cv2.BORDER_REPLICATE)
        wh=t[:,3:5]/2;center=t[:,1:3]
        corners=center[:,None,:]+wh[:,None,:]*np.float32([[-1,-1],[1,-1],[1,1],[-1,1]])
        corners=corners@matrix[:,:2].T+matrix[:,2]
        lo=corners.min(1).clip([0,0],[W,H]);hi=corners.max(1).clip([0,0],[W,H])
        t[:,1:3]=(hi+lo)/2;t[:,3:]=hi-lo;t=t[(t[:,3:]>2).all(1)]
        if random.random()<.5:img=img[:,::-1];t[:,1]=W-t[:,1]
        img=np.clip(img.astype('float32')*random.uniform(.76,1.22)+random.uniform(-16,16),0,255).astype('uint8')
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2,0,1))).float()/255,t

def loss(raw,labels):
    rows=np.array([[b,*v] for b,t in enumerate(labels) for v in t],dtype=np.float32).reshape(-1,6)
    total=raw[0].new_zeros(())
    for lev,z in enumerate(raw):
        obj=z[...,4];target=torch.zeros_like(obj);stride=STRIDES[lev]
        if len(rows):
            ratios=rows[:,None,4:6]/np.array(ANCHORS[lev])[None]
            rs,anchors=np.where(np.maximum(ratios,1/ratios).max(2)<2.6)
            if len(rs):
                q=torch.from_numpy(rows[rs]).to(z.device);bi=q[:,0].long();a=torch.from_numpy(anchors).to(z.device);x=(q[:,2]/stride).long().clamp(0,z.shape[3]-1);y=(q[:,3]/stride).long().clamp(0,z.shape[2]-1)
                pred=decode(z,lev)[bi,a,y,x]
                truth=torch.cat((q[:,2:4]-q[:,4:6]/2,q[:,2:4]+q[:,4:6]/2),1)
                overlap=iou(pred,truth)
                total=total+3*(1-overlap).mean()+.3*F.smooth_l1_loss(pred/stride,truth/stride)
                total=total+F.binary_cross_entropy_with_logits(z[bi,a,y,x,5:],F.one_hot(q[:,1].long(),4).float())
                target[bi,a,y,x]=1
        prob=obj.sigmoid()
        positive=target==1;neg=~positive
        if positive.any():total=total+F.softplus(-obj[positive]).mean()
        # Focal weighting suppresses easy background anchors.
        total=total+(F.softplus(obj[neg])*prob[neg].square()).sum()/max(10,int(positive.sum()))
    return total

def match(pred,truth):
    remaining=list(truth);tp=[0]*4;fp=[0]*4;fn=[0]*4
    for k,score,box in pred:
        opts=[]
        for j,(c,x,y,w,h) in enumerate(remaining):
            if int(c)==k:
                ref=torch.tensor([x-w/2,y-h/2,x+w/2,y+h/2]);opts.append((float(iou(torch.tensor(box),ref)),j))
        overlap,j=max(opts,default=(0,-1))
        if overlap>=.5:tp[k]+=1;remaining.pop(j)
        else:fp[k]+=1
    for c,*_ in remaining:fn[int(c)]+=1
    return np.array([tp,fp,fn])

@torch.inference_mode()
def evaluate(model,data,thresholds):
    model.eval();allpred=[];times=[]
    for sample in data:
        x,t=transform(sample,False);start=time.perf_counter()
        pred=detections(model(x[None]),min(thresholds))[0];times.append((time.perf_counter()-start)*1000);allpred.append(pred)
    reports=[]
    for threshold in thresholds:
        counts=np.zeros((3,4),int);records=[]
        for pred,sample in zip(allpred,data):
            found=[v for v in pred if v[1]>=threshold];c=match(found,sample[1]);counts+=c
            records.append([sample[2],sample[3],len(sample[1]),len(found),*c.sum(1).tolist()])
        tp,fp,fn=counts.sum(1).tolist()
        reports.append(dict(threshold=threshold,tp=tp,fp=fp,fn=fn,f1=2*tp/max(1,2*tp+fp+fn),per_class=counts.T.tolist(),records=records,median_ms=round(float(np.median(times)),1)))
    return max(reports,key=lambda r:(r['f1'],r['tp'],-r['fp']))

def main():
    p=argparse.ArgumentParser();p.add_argument('images',type=Path);p.add_argument('labels',type=Path);p.add_argument('--epochs',type=int,default=90);args=p.parse_args()
    random.seed(197);np.random.seed(197);torch.manual_seed(197);torch.set_num_threads(2);cv2.setNumThreads(1)
    data=load_data(args.images,args.labels)
    dest=ROOT/'weights';dest.mkdir(exist_ok=True);res=ROOT/'results';res.mkdir(exist_ok=True)
    print({k:len(v) for k,v in data.items()},flush=True)
    model=YOLO().to(memory_format=torch.channels_last);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0003)
    groups={}
    for s in data['train']:groups.setdefault(s[3],[]).append(s)
    series=list(groups.values())
    best=-1;history=[]
    for epoch in range(1,args.epochs+1):
        model.train();ls=[];start=time.perf_counter()
        for g in opt.param_groups:g['lr']=.0003+.0017*(1+math.cos(math.pi*epoch/args.epochs))/2
        for step in range(8):
            batch=[transform(random.choice(random.choice(series)),random.random()<.90) for _ in range(8)]
            x=torch.stack([v[0] for v in batch]).contiguous(memory_format=torch.channels_last)
            opt.zero_grad(set_to_none=True);err=loss(model(x),[v[1] for v in batch]);err.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10);opt.step();ls.append(float(err.detach()))
        print(epoch,round(float(np.mean(ls)),3),round(time.perf_counter()-start,1),flush=True)
        if epoch%3==0 or epoch==args.epochs:
            r=evaluate(model,data['val'],[.12,.20,.30,.40,.50,.60,.70,.80,.90])
            history.append(dict(epoch=epoch,loss=float(np.mean(ls)),f1=r['f1'],threshold=r['threshold']))
            print('validation',round(r['f1'],3),r['threshold'],flush=True)
            if r['f1']>best or (r['f1']==best and best==0):
                best=r['f1'];torch.save({'model':model.state_dict(),'threshold':r['threshold'],'epoch':epoch,'classes':NAMES},dest/'best.pt')
    saved=torch.load(dest/'best.pt',weights_only=True);model.load_state_dict(saved['model'])
    test=evaluate(model,data['test'],[saved['threshold']])
    with (res/'technical.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f,delimiter=';');writer.writerow(['image_id','series_id','ground_truth','predicted','TP','FP','FN']);writer.writerows(test.pop('records'))
    summary={**test,'best_epoch':saved['epoch'],'epochs':args.epochs,'best_validation_f1':best,'split':{k:[s[2] for s in v] for k,v in data.items()},'history':history}
    (res/'metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('HOLDOUT',test,flush=True)
if __name__=='__main__':main()

