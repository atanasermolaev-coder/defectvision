from pathlib import Path
from threading import Lock
import cv2
import numpy as np
import torch
from yolo import WIDTH, HEIGHT, YOLO, detections

ROOT=Path(__file__).resolve().parent
CLASSES=['Надрез или разрыв','Вмятина','Сорванная этикетка','Загнутый край крышки']

class Detector:
    def __init__(self,weights=None):
        weights=Path(weights) if weights else ROOT/'weights'/'gpu.pt'
        state=torch.load(weights,map_location='cpu',weights_only=True)
        self.model=YOLO().to(memory_format=torch.channels_last)
        self.model.load_state_dict(state['model'])
        self.device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device).eval()
        torch.set_num_threads(min(2,torch.get_num_threads()))
        self.threshold=float(state['threshold'])
        self.lock=Lock()

    @torch.inference_mode()
    def predict(self,image):
        rgb=cv2.cvtColor(cv2.resize(image,(WIDTH,HEIGHT),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        x=torch.from_numpy(np.ascontiguousarray(rgb.transpose(2,0,1))).float().div_(255).unsqueeze(0)
        with self.lock:
            predictions=detections(self.model(x.to(self.device)),self.threshold)[0]
        scale=np.array([WIDTH,HEIGHT,WIDTH,HEIGHT])
        return [dict(class_id=k,confidence=round(score,4),box=(np.array(box)/scale).tolist()) for k,score,box in predictions]

