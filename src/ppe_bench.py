"""CPU prediction comparison. No camera images are written."""
import argparse
import json
import shutil
from datetime import datetime
from math import ceil
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .detection_results import frame_report, iou


def stats(times):
    if not times or min(times) <= 0:
        raise ValueError('Expected positive timings')
    return dict(n=len(times), mean_ms=mean(times), p50_ms=median(times),
                p95_ms=sorted(times)[ceil(.95*len(times))-1], predict_fps=1000/mean(times))


def compare(left, right):
    # Greedy one-to-one pairing by descending overlap within each class.
    edges = sorted(((iou(a['xyxy'],b['xyxy']),i,j)
                    for i,a in enumerate(left) for j,b in enumerate(right)
                    if a['class_id']==b['class_id']), reverse=True)
    used, taken = set(), set()
    delta = 0.
    for overlap,i,j in edges:
        if overlap < .90 or i in used or j in taken:
            continue
        used.add(i)
        taken.add(j)
        delta = max(delta, abs(left[i]['confidence']-right[j]['confidence']))
    return dict(matched=len(used), pt_only=len(left)-len(used),
                onnx_only=len(right)-len(taken), max_conf_delta=delta)


def capture():
    import cv2
    from .camera import VideoCaptureEngine
    cam = VideoCaptureEngine()
    frames = []
    try:
        while len(frames)<32:
            ok, im = cam.read()
            if not ok:
                raise RuntimeError('Camera read failed')
            frames.append(im.copy())
            cv2.putText(im, f'Move slowly {len(frames)}/32', (10,30),0,.7,(0,255,255),2)
            cv2.imshow('VisionOps V9', im)
            if cv2.waitKey(125) & 255 == 27:
                raise SystemExit('Cancelled')
    finally:
        cam.release()
        cv2.destroyAllWindows()
    return frames


def measure(models, frames, ids):
    times = {k:[] for k in models}
    pairs = []
    def predict(k,im):
        return models[k].predict(im,device='cpu',imgsz=640,rect=False,conf=.10,
                                 iou=.7,classes=ids,verbose=False)[0]
    for k in models:
        for im in frames[:3]:
            predict(k,im)
    for round_id,order in enumerate([('pt','onnx'),('onnx','pt')]):
        outputs = {}
        for k in order:
            outputs[k] = []
            for n,im in enumerate(frames):
                start = perf_counter()
                result = predict(k,im)
                times[k].append((perf_counter()-start)*1000)
                outputs[k].append(frame_report(result,n)['detections'])
        for n,(a,b) in enumerate(zip(outputs['pt'], outputs['onnx'],strict=True)):
            pairs.append(dict(frame=n, repeat=round_id, **compare(a,b)))
    report = {k:stats(v) for k,v in times.items()}
    report.update(unique_frames=len(frames),speedup=mean(times['pt'])/mean(times['onnx']),
                  mismatched_pairs=sum(bool(x['pt_only'] or x['onnx_only']) for x in pairs),
                  matched_boxes=sum(x['matched'] for x in pairs),
                  max_conf_delta=max(x['max_conf_delta'] for x in pairs))
    return report,pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=Path('ppe_v3.pt'))
    path = parser.parse_args().model
    if not path.is_file() or path.suffix!='.pt':
        parser.error('Provide an existing PPE .pt checkpoint')
    from ultralytics import YOLO
    folder = Path('outputs')/datetime.now().strftime('ppe_bench_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    local = shutil.copy2(path,folder/path.name)
    pt = YOLO(local,task='detect')
    lookup = {v.lower():k for k,v in pt.names.items()}
    ids = [lookup[k] for k in ('person','helmet','no_helmet','vest','no_vest')]
    exported = YOLO(local,task='detect').export(format='onnx',imgsz=640,device='cpu',
                                               dynamic=False,simplify=False,opset=17)
    ort = YOLO(str(exported),task='detect')
    if ort.names != pt.names:
        raise ValueError('Incompatible class mapping')
    input('Sit in front of the camera, press Enter, then move slowly. ')
    frames = capture()
    print('Camera closed. Measuring CPU performance...')
    report,pairs = measure(dict(pt=pt,onnx=ort),frames,ids)
    report.update(model=path.name, resolution=640, device='cpu', pair_iou=.90)
    target = folder/'benchmark.json'
    target.write_text(json.dumps(dict(report,pairs=pairs),indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))
    print(target)


if __name__=='__main__':
    main()
