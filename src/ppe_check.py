"""Short one-person diagnostic using the existing V7 camera and rules."""
import argparse
from datetime import datetime
from pathlib import Path
from time import perf_counter
import cv2
from .camera import VideoCaptureEngine
from .crossing import tracked_report
from .display import read_key, should_exit
from .detection_results import save_report
from .ppe_rules import associate, AlertGate
from .zones import append_event


class Monitor:
    def __init__(self, threshold=.5, cooldown=15):
        self.threshold = threshold
        self.cooldown = cooldown
        self.gate = AlertGate()
        self.sent = {}
        self.suppressed = 0

    def step(self, rows, now):
        # Keep all candidates during association to avoid assigning ambiguous PPE.
        all_states = associate(rows)
        states = {r['track_id']: all_states[r['track_id']] for r in rows
                  if r['class_name'].lower() == 'person'
                  and r.get('track_id') in all_states and r['confidence'] >= self.threshold}
        self.sent = {k:t for k,t in self.sent.items() if now-t < self.cooldown}
        events = []
        for event in self.gate.update(states, now):
            key = event['track_id'], event['part']
            if key in self.sent:
                self.suppressed += 1
                continue
            self.sent[key] = now
            events.append(event)
        return states, events


def phase(t):
    if t < 6:
        return 'ONE', 6
    if t < 11:
        return 'LEAVE', 11
    if t < 19:
        return 'EMPTY', 19
    if t < 24:
        return 'RETURN', 24
    return 'BACK', 30


def summarize(samples, threshold):
    result = {}
    for name in ('ONE', 'EMPTY', 'BACK'):
        frames = [s['people'] for s in samples if s['phase'] == name]
        result[name] = dict(frames=len(frames),
            tracked_frames=sum(any(p['track_id'] is not None for p in f) for f in frames),
            accepted_frames=sum(any(p['accepted'] for p in f) for f in frames),
            ids=sorted({p['track_id'] for f in frames for p in f if p['accepted']}),
            max_score=max((p['confidence'] for f in frames for p in f), default=None))
    return dict(person_threshold=threshold, phases=result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='ppe_v3.pt')
    parser.add_argument('--person', type=float, default=.5)
    args = parser.parse_args()
    if not 0 <= args.person <= 1:
        parser.error('Expected --person between 0 and 1')
    if not Path(args.model).is_file():
        raise FileNotFoundError(args.model)
    from ultralytics import YOLO
    model = YOLO(args.model, task='detect')
    names = {v.lower():k for k,v in model.names.items()}
    ids = [names[x] for x in ('person','helmet','no_helmet','vest','no_vest')]
    monitor = Monitor(args.person)
    folder = Path('outputs') / datetime.now().strftime('check_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    samples = []
    start = None
    count = 0
    cam = VideoCaptureEngine(0)
    try:
        while True:
            ok, im = cam.read()
            if not ok:
                raise RuntimeError('Camera read failed')
            now = perf_counter()
            if start is not None and now-start >= 30:
                break
            result = model.track(im, device='cpu', imgsz=640, rect=False, conf=.10,
                iou=.7, classes=ids, persist=True, tracker='bytetrack.yaml', verbose=False)[0]
            if start is None:  # Ignore warm-up latency.
                start = perf_counter()
                continue
            t = now-start
            name, end = phase(t)
            n = len(samples)+1
            rows = tracked_report(result,n)['detections']
            states, events = monitor.step(rows, now)
            for event in events:
                append_event(folder/'events.jsonl', n, dict(event, phase=name, model=args.model))
                count += 1
            people = []
            for row in rows:
                if row['class_name'].lower() != 'person':
                    continue
                pid = row['track_id']
                accepted = pid in states
                people.append(dict(row, accepted=accepted, ppe=states.get(pid)))
                l,y,r,b = map(int,row['xyxy'])
                color = (50,210,100) if accepted else (150,150,150)
                cv2.rectangle(im,(l,y),(r,b),color,2)
                label = f"ID {pid}  {row['confidence']:.2f}"
                cv2.putText(im,label,(l,max(50,y+18)),0,.55,color,2)
            samples.append(dict(frame=n, time_s=round(t,3), phase=name, people=people))
            cv2.rectangle(im,(0,0),(im.shape[1],30),(20,20,20),-1)
            cv2.putText(im,f'{name} {end-t:.1f}s | accepted {len(states)} | events {count}',
                        (8,21),0,.55,(255,255,255),1)
            cv2.imshow('PPE check - Esc exits', im)
            if should_exit(read_key()):
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()
        if samples:
            report = summarize(samples,args.person)
            report.update(model=args.model, events=count, suppressed=monitor.suppressed)
            print(report)
            print(save_report(dict(report,samples=samples), folder))


if __name__ == '__main__':
    main()
