"""Train every convolution and update every model parameter through CUDA.
Uses native PyTorch CUDA if available, otherwise Windows NVIDIA CUDA Driver API.
"""
import argparse,csv,json,random,time,subprocess
from pathlib import Path
import numpy as np
import torch
from train_yolo import ROOT,NAMES,load_data,transform,loss,evaluate
from yolo import YOLO

def main():
    p=argparse.ArgumentParser();p.add_argument('images',type=Path);p.add_argument('labels',type=Path)
    p.add_argument('--initial',type=Path);p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--steps',type=int,default=6);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--out',type=Path,default=ROOT/'weights/gpu.pt');args=p.parse_args()
    random.seed(721);np.random.seed(721);torch.manual_seed(721);torch.set_num_threads(2)
    data=load_data(args.images,args.labels);groups={}
    for sample in data['train']:groups.setdefault(sample[3],[]).append(sample)
    groups=list(groups.values());model=YOLO()
    initial_epoch=0
    if args.initial:
        initial=torch.load(args.initial,map_location='cpu',weights_only=True)
        model.load_state_dict(initial['model']);initial_epoch=initial.get('epoch',0)
    native=not torch.cuda.is_available()
    if native:
        from cuda_native import Driver,DeviceAdam,attach
        driver=Driver();attach(model,driver);opt=DeviceAdam(model,driver)
        backend='CUDA Driver API';gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name','--format=csv,noheader'],text=True).strip()
    else:
        model.cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=.0003)
        backend='PyTorch CUDA';gpu=torch.cuda.get_device_name(0)
    args.out.parent.mkdir(exist_ok=True,parents=True);rdir=ROOT/'results';rdir.mkdir(exist_ok=True)
    print(backend,gpu,'initial_epoch',initial_epoch,flush=True)
    best=-1;history=[];first=model.stem[0][0].weight.detach().cpu().clone()
    for epoch in range(1,args.epochs+1):
        model.train();losses=[];start=time.perf_counter()
        for step in range(args.steps):
            # One representative of each series per cycle, including rare defects.
            picks=[groups[(epoch*args.steps*args.batch+step*args.batch+i)%len(groups)] for i in range(args.batch)]
            samples=[transform(random.choice(a),random.random()<.80) for a in picks]
            ims=torch.stack([x for x,_ in samples]);model.zero_grad(set_to_none=True)
            logits=model(ims if native else ims.cuda())
            err=loss(logits,[lab for _,lab in samples]);err.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),10.)
            if native:opt.step(.0004)
            else:opt.step()
            losses.append(float(err.detach()))
            if epoch==1:print('CUDA update',step+1,'loss',round(losses[-1],4),'elapsed',round(time.perf_counter()-start,1),flush=True)
        # Evaluate identical weights on CPU to keep the 2 GB GPU available for training.
        review=YOLO().to(memory_format=torch.channels_last)
        review.load_state_dict(model.state_dict());review.eval()
        metrics=evaluate(review,data['val'],[.12,.2,.3,.4,.5,.6,.7,.8,.9])
        delta=float((first-review.stem[0][0].weight.detach()).abs().max())
        assert delta>0 and np.isfinite(losses).all()
        row=dict(epoch=epoch,loss=round(float(np.mean(losses)),4),validation_f1=metrics['f1'],threshold=metrics['threshold'],first_conv_change=delta,seconds=round(time.perf_counter()-start,2))
        history.append(row);print(row,flush=True)
        if metrics['f1']>best:
            best=metrics['f1']
            torch.save(dict(model=review.state_dict(),threshold=metrics['threshold'],classes=NAMES,epoch=epoch,initial_epoch=initial_epoch,gpu=gpu,backend=backend),args.out)
    best_state=torch.load(args.out,map_location='cpu',weights_only=True)
    review.load_state_dict(best_state['model']);hold=evaluate(review,data['test'],[best_state['threshold']])
    with (rdir/'gpu_technical.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f,delimiter=';');wr.writerow(['image_id','series_id','truth','predicted','TP','FP','FN']);wr.writerows(hold.pop('records'))
    summary=dict(**hold,backend=backend,gpu=gpu,initial_epoch=initial_epoch,epochs=args.epochs,steps=args.steps,batch=args.batch,best_epoch=best_state['epoch'],validation_f1=best,history=history,split={k:[a[2] for a in v] for k,v in data.items()})
    (rdir/'gpu_metrics.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print('HOLDOUT',hold,flush=True)
if __name__=='__main__':main()

