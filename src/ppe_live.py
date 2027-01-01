"""Usage: python -m src.ppe_live --model ppe_v2.pt"""
import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter
import cv2
from .camera import VideoCaptureEngine
from .crossing import tracked_report
from .display import read_key, should_exit
from .zones import append_event
from .ppe_rules import associate, AlertGate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',default='ppe_v2.pt')
    args=parser.parse_args()
    if not Path(args.model).is_file():
        raise FileNotFoundError('Place the downloaded PPE weights at '+args.model)
    from ultralytics import YOLO
    model=YOLO(args.model,task='detect')
    names={v.lower():k for k,v in model.names.items()}
    wanted=['person','helmet','no_helmet','vest','no_vest']
    if not set(wanted)<=names.keys():
        raise ValueError('Expected custom VisionOps PPE weights')
    ids=[names[k] for k in wanted]
    folder=Path('outputs')
    folder.mkdir(exist_ok=True)
    log=folder/datetime.now().strftime('ppe_%Y%m%d_%H%M%S_%f.jsonl')
    gate=AlertGate()
    n=alerts=0
    cam=VideoCaptureEngine(0)
    try:
        while True:
            ok,im=cam.read()
            if not ok:
                raise RuntimeError('Camera read failed')
            now=perf_counter()
            n+=1
            result=model.track(im,device='cpu',imgsz=640,rect=False,conf=.10,
                               iou=.7,classes=ids,persist=True,tracker='bytetrack.yaml',
                               verbose=False)[0]
            rows=tracked_report(result,n)['detections']
            states=associate(rows)
            for event in gate.update(states,now):
                append_event(log,n,dict(event,model=Path(args.model).name))
                alerts+=1
            for row in rows:
                pid=row['track_id']
                if row['class_name'].lower()!='person' or pid not in states:
                    continue
                l,t,r,b=map(int,row['xyxy'])
                flags=states[pid]
                review=any(gate.active.get((pid,k),(0,0,False))[2] for k in flags)
                color=(20,50,255) if review else (50,220,240)
                cv2.rectangle(im,(l,t),(r,b),color,2)
                lines=[f"ID {pid}"+(" REVIEW" if review else ""),
                       "Helmet "+flags['helmet'],"Vest "+flags['vest']]
                for i,line in enumerate(lines):
                    xy=(max(0,min(l,im.shape[1]-175)),max(44,min(t+20,im.shape[0]-50))+i*20)
                    cv2.putText(im,line,xy,0,.52,(0,0,0),4)
                    cv2.putText(im,line,xy,0,.52,color,1)
            cv2.putText(im,f"People {len(states)} | Review events {alerts}",(10,23),0,.6,(255,160,50),2)
            cv2.imshow('VisionOps PPE demo - Esc exits',im)
            if should_exit(read_key()):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()


if __name__=='__main__':
    main()
