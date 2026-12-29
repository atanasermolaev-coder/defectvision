"""Evaluate the saved weights on the original held-out capture series."""
import argparse, json
from pathlib import Path
import torch
from yolo import YOLO
from train_yolo import ROOT, load_data, evaluate

def main():
    p=argparse.ArgumentParser()
    p.add_argument('images',type=Path)
    p.add_argument('labels',type=Path)
    a=p.parse_args()
    data=load_data(a.images,a.labels)
    saved=torch.load(ROOT/'weights/gpu.pt',weights_only=True,map_location='cpu')
    model=YOLO().to(memory_format=torch.channels_last)
    model.load_state_dict(saved['model'])
    torch.set_num_threads(2)
    stats=evaluate(model,data['test'],[saved['threshold']])
    stats.pop('records')
    print(json.dumps(stats,indent=2))
if __name__=='__main__':main()

