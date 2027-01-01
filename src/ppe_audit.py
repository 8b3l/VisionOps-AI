"""Single-person diagnostic, no changes to V10. Run python -m src.ppe_audit."""
import argparse
from datetime import datetime
from itertools import combinations
import json
from pathlib import Path
from threading import Thread

import cv2

from .crossing import tracked_report
from .detection_results import demo_nms, frame_report, iou
from .display import read_key, should_exit
from .perf_lab import Latest
from .ppe_ops import choose_model, class_ids


# Only score settled phases. Leave the background unchanged throughout.
PLAN = [(3, 'MOVE LEFT', None), (8, 'LEFT', 1),
        (11, 'MOVE RIGHT', None), (16, 'RIGHT', 1),
        (20, 'LEAVE VIEW', None), (26, 'EMPTY', 0),
        (29, 'RETURN', None), (34, 'CENTER', 1)]
CONFIG = dict(device='cpu', imgsz=640, rect=False, conf=.10, iou=.70, verbose=False)


def people(rows, tracked=False):
    return [dict(class_id=r['class_id'], confidence=r['confidence'],
                 xyxy=r['xyxy'], track_id=r.get('track_id'))
            for r in rows if r['class_name'].lower() == 'person'
            and (not tracked or r.get('track_id') is not None)]


def capture(model):
    ids = class_ids(model.names)
    samples = []
    slot = Latest()
    worker = Thread(target=slot.run, daemon=True)
    worker.start()
    start = None
    last = -1.
    n = 0
    used = 0
    try:
        while True:
            im, stamp = slot.get()
            n += 1
            if n > 3 and start is None:
                start = stamp
            t = stamp-start if start is not None else 0.
            if t >= PLAN[-1][0]:
                break
            result = model.track(im, persist=True, tracker='bytetrack.yaml',
                                 classes=ids, **CONFIG)[0]
            if n <= 3:
                continue
            end, phase, expected = next(p for p in PLAN if t < p[0])
            tracks = people(tracked_report(result, n)['detections'], tracked=True)
            if expected is not None and t-last >= .25:
                if used + im.nbytes > 320 * 1024**2:
                    raise RuntimeError('Camera resolution too high. Use 640x480 or 1280x720.')
                samples.append((im.copy(),dict(phase=phase, expected=expected,
                    time_s=round(t,3), tracked=tracks, hw=list(im.shape[:2]))))
                used += im.nbytes
                last = t
            active = [r for r in tracks if r['confidence'] >= .50]
            for r in active:
                a,b,c,d = map(int,r['xyxy'])
                cv2.rectangle(im,(a,b),(c,d),(60,220,255),2)
                cv2.putText(im,f"ID {r['track_id']} {r['confidence']:.2f}",
                            (max(0,a),max(60,b+19)),0,.55,(50,235,255),2)
            cv2.rectangle(im,(0,0),(im.shape[1],33),(20,20,20),-1)
            cv2.putText(im,f"{phase}   {end-t:.1f}s    People: {len(active)}",
                        (8,24),0,.65,(255,255,255),2)
            cv2.imshow('VisionOps 10.1 | ESC cancels',im)
            if should_exit(read_key()):
                raise SystemExit('Cancelled. No report saved.')
    finally:
        slot.stop = True
        worker.join(timeout=3)
        cv2.destroyAllWindows()
    return samples


def evaluate(rows, source, threshold=.5, overlap=None):
    out = dict(samples=len(rows), empty_frames=0, false_presence=0, single_frames=0,
               missed=0, extra=0, exact_count=0, overlapping_extra=0)
    for rec in rows:
        boxes = [b for b in rec[source] if b['confidence'] >= threshold]
        if overlap is not None:
            boxes = demo_nms(boxes, overlap)
        n = len(boxes)
        out['exact_count'] += int(n == rec['expected'])
        if rec['expected'] == 0:
            out['empty_frames'] += 1
            out['false_presence'] += int(n > 0)
        else:
            out['single_frames'] += 1
            out['missed'] += int(n == 0)
            out['extra'] += int(n > 1)
            out['overlapping_extra'] += int(any(iou(a['xyxy'], b['xyxy']) > .45
                                              for a,b in combinations(boxes,2)))
    return out


def compare(samples, detector, general=None):
    models = {'ppe':(detector, class_ids(detector.names))}
    if general is not None:
        mapping = {v.lower():k for k,v in general.names.items()}
        if 'person' not in mapping:
            raise ValueError('Expected a general detector with the person class')
        models['coco'] = (general,[mapping['person']])
    rows = []
    for i,(im,row) in enumerate(samples,1):
        for name,(model,ids) in models.items():
            pred = model.predict(im,classes=ids,**CONFIG)[0]
            row[name] = people(frame_report(pred,i)['detections'])
        rows.append(row)
        if i%10==0:
            print('Compared',i,'of',len(samples))
    phases = {label:sum(r['phase']==label for r in rows)
              for _,label,n in PLAN if n is not None}
    summary = {}
    for name in ['tracked', *models]:
        summary[name] = {f'conf_{v:.2f}':evaluate(rows,name,v) for v in (.50,.60,.70,.80)}
        summary[name]['conf_0.50_extra_nms_0.45'] = evaluate(rows,name,.50,.45)
    return dict(version='10.1',phase_samples=phases, all_phases_observed=all(phases.values()),
                settings=CONFIG, counts=summary, samples=rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model')
    parser.add_argument('--general', default='yolo11n.pt')
    args = parser.parse_args()
    path = choose_model(args.model)
    reference = Path(args.general)
    from ultralytics import YOLO
    print('V10 model:',path)
    if not reference.is_file():
        print('No local yolo11n.pt. Continuing without the optional COCO comparison.')
    print('Follow the prompts in the window. ESC cancels.')
    samples = capture(YOLO(str(path),task='detect'))
    print('Camera closed. Comparing the same frames in memory...')
    # Fresh predictor keeps ByteTrack callbacks out of the detection-only pass.
    detector = YOLO(str(path),task='detect')
    general = YOLO(str(reference),task='detect') if reference.is_file() else None
    report = compare(samples, detector, general)
    report.update(model=path.name, general=reference.name if general else None)
    folder = Path('outputs') / datetime.now().strftime('audit101_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    target = folder/'audit.json'
    target.write_text(json.dumps(report,indent=2,allow_nan=False), encoding='utf8')
    print('Scored frames by phase:', report['phase_samples'])
    for name,metrics in report['counts'].items():
        print(name, metrics['conf_0.50'])
    print('Saved',target)


if __name__=='__main__':
    main()
