"""VisionOps V10. Run from project root with python -m src.ppe_ops."""
import argparse
from collections import Counter
from datetime import datetime
from importlib import metadata
import json
from pathlib import Path
from threading import Thread
from time import perf_counter

import cv2
from .crossing import CrossingCounter, tracked_report
from .display import read_key, should_exit
from .perf_lab import Latest
from .ppe_bench import stats
from .ppe_check import Monitor
from .zones import ZoneMonitor, append_event


def choose_model(explicit=None, root=Path('outputs')):
    if explicit:
        path = Path(explicit)
        if not path.is_file() or path.suffix.lower() not in ('.onnx', '.pt'):
            raise FileNotFoundError('Expected a local PPE .onnx or .pt file')
        return path
    for report in sorted(root.glob('ppe_bench_*/benchmark.json'), reverse=True):
        path = report.with_name('ppe_v3.onnx')
        if not path.is_file():
            continue
        try:
            data = json.loads(report.read_text(encoding='utf-8-sig'))
        except (ValueError, OSError):
            continue
        if (isinstance(data, dict) and data.get('model') == 'ppe_v3.pt'
                and data.get('resolution') == 640 and data.get('onnx')):
            return path
    raise FileNotFoundError('No V9 PPE export. Use --model path/to/ppe_v3.onnx or --model ppe_v3.pt')


def class_ids(names):
    by_name = {label.lower(): i for i, label in names.items()}
    wanted = ['person', 'helmet', 'no_helmet', 'vest', 'no_vest']
    if not set(wanted).issubset(by_name):
        raise ValueError('Use a custom PPE checkpoint, not the COCO model.')
    return [by_name[k] for k in wanted]


class Session:
    """One instance per camera session. Time is monotonic in seconds."""
    def __init__(self, width, height):
        self.ppe = Monitor(threshold=.50, cooldown=15)
        self.cross = CrossingCounter(width // 2, margin=round(.025 * width))
        rect = (round(.55*width), round(.20*height), round(.95*width), round(.90*height))
        self.zone = ZoneMonitor(rect, threshold=3., grace=.5, padding=10)
        self.counts = Counter()
        self.flags = Counter()
        self.peak = self.with_person = 0

    def update(self, rows, now):
        flags, reviews = self.ppe.step(rows, now)
        people = {r['track_id']: r for r in rows
                  if r['class_name'].lower() == 'person' and r.get('track_id') in flags}
        centers = {pid: r['center'] for pid, r in people.items()}
        inside, changes = self.zone.update(centers, now)
        moves = self.cross.update({pid: pt[0] for pid, pt in centers.items()})
        events = [dict(e, kind='CROSS') for e in moves] + changes
        events.extend(dict(e, in_zone=e['track_id'] in inside) for e in reviews)
        self.counts.update(e['kind'] for e in events)
        self.with_person += int(bool(people))
        self.peak = max(self.peak, len(people))
        for values in flags.values():
            self.flags.update(f'{part}_{state}' for part, state in values.items())
        return people, flags, inside, events


def prompt(t):
    for end, name in [(6,'LEFT'), (14,'MOVE INTO ZONE + HOLD'), (20,'LEFT'),
                      (26,'LEAVE VIEW'), (35,'RETURN TO ZONE')]:
        if t < end:
            return name
    return 'FREE'


def draw(im, session, state, elapsed, fps):
    people, flags, inside, _ = state
    h, w = im.shape[:2]
    x = session.cross.line
    l, t, r, b = session.zone.rect
    cv2.line(im, (x,0), (x,h-1), (240,210,90), 2)
    cv2.rectangle(im, (l,t), (r,b), (0,180,255), 2)
    def label(value, xy, color=(245,245,245)):
        for ink, weight in [((15,15,15),3), (color,1)]:
            cv2.putText(im, value, xy, 0, .50, ink, weight, cv2.LINE_AA)
    for pid, row in people.items():
        a,y,c,d = map(int, row['xyxy'])
        point = tuple(map(int, row['center']))
        visit = inside.get(pid)
        color = (0,70,255) if visit and visit['alerted'] else (245,220,120)
        cv2.rectangle(im,(a,y),(c,d),color,2)
        cv2.circle(im,point,6,(255,0,255),-1)
        tag = f"ID {pid} {row['confidence']:.2f}"
        if visit:
            tag += f"  ZONE {visit['dwell_s']:.1f}s"
        origin = (max(0,min(a,w-240)), max(75,min(y+18,h-35)))
        label(tag,origin,color)
        label(f"H:{flags[pid]['helmet']} V:{flags[pid]['vest']}",(origin[0],origin[1]+19))
    cv2.rectangle(im,(0,0),(w,49),(30,25,20),-1)
    totals = session.cross.totals
    label(f"{elapsed:04.1f}s  {prompt(elapsed)}    {fps:.1f} FPS   People {len(people)}", (6,19))
    label(f"L2R {totals['L2R']}   R2L {totals['R2L']}   Zone alerts {session.counts['ALERT']}"
          f"   PPE reviews {session.counts['PPE_REVIEW']}", (6,41))


def run(model, path, folder, seconds=35):
    ids = class_ids(model.names)
    slot = Latest()
    worker = Thread(target=slot.run, daemon=True)
    session = None
    times, ages, gaps, history = [], [], [], []
    start = last = None
    status = 'interrupted'
    initial_drops = 0
    warmup = 3
    shape = None
    worker.start()
    try:
        while True:
            im, received = slot.get()
            if start is None and warmup == 0:
                start = perf_counter()
                initial_drops = slot.dropped
                shape = im.shape[:2]
                session = Session(shape[1], shape[0])
            if session is not None and im.shape[:2] != shape:
                raise RuntimeError('Camera resolution changed. Restart the session.')
            before = perf_counter()
            result = model.track(im, device='cpu', imgsz=640, rect=False,
                                 conf=.10, iou=.70, persist=True, classes=ids,
                                 tracker='bytetrack.yaml', verbose=False)[0]
            end_track = perf_counter()
            if warmup:
                warmup -= 1
                continue
            n = len(times)+1
            elapsed = before-start
            if last is not None:
                gaps.append(received-last)
            last = received
            state = session.update(tracked_report(result,n)['detections'],received)
            for event in state[3]:
                record = dict(event, model=path.name, session=folder.name,
                              camera=0, elapsed_s=round(elapsed,3))
                append_event(folder/'events.jsonl',n,record)
                history.append(dict(record, frame_id=n))
            draw(im, session, state, elapsed, (n-1)/elapsed if elapsed>0 else 0)
            plotted = perf_counter()
            times.append(1000*(end_track-before))
            ages.append(1000*(plotted-received))
            cv2.imshow('VisionOps V10 | ESC exits',im)
            key = read_key()
            if should_exit(key):
                status = 'stopped'
                break
            if perf_counter()-start >= seconds:
                status = 'completed'
                break
    finally:
        finish = perf_counter()
        slot.stop = True
        dropped = slot.dropped - initial_drops
        worker.join(timeout=3)
        cv2.destroyAllWindows()
        if times:
            duration = finish-start
            def latency(values):
                return {k:round(v,3) for k,v in stats(values).items() if k!='predict_fps'}
            versions = {}
            for lib in ('torch','ultralytics','onnxruntime','opencv-python','lap'):
                try:
                    versions[lib] = metadata.version(lib)
                except metadata.PackageNotFoundError:
                    pass
            report = dict(version='V10', status=status, session=folder.name, model=path.name,
                          model_directory=path.parent.name, versions=versions, device='cpu',
                          resolution=640, camera_hw=list(shape), warmup_frames=3,
                          seconds=round(duration,3), frames=len(times), live_fps=round(len(times)/duration,3),
                          overwritten_pending=dropped, track_ms=latency(times),
                          read_to_plot_ms=latency(ages), gaps_over_500ms=sum(g>.5 for g in gaps),
                          gaps_over_750ms=sum(g>.75 for g in gaps), peak_people=session.peak,
                          frames_with_person=session.with_person, crossings=session.cross.totals,
                          events_by_kind=dict(session.counts), suppressed=session.ppe.suppressed,
                          ppe_person_frames=dict(session.flags), events=history)
            target = folder/'summary.json'
            target.write_text(json.dumps(report, indent=2), encoding='utf8')
            print('Saved',target,'| Live FPS:',report['live_fps'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='Use a local PPE checkpoint or V9 ONNX export')
    parser.add_argument('--seconds', type=int, default=35)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('Use a positive duration.')
    path = choose_model(args.model)
    print('Using',path,'| Wait for the window. Start on the LEFT side of the image.')
    from ultralytics import YOLO
    model = YOLO(str(path), task='detect')
    folder = Path('outputs') / datetime.now().strftime('ops_%Y%m%d_%H%M%S_%f')
    folder.mkdir(parents=True)
    run(model,path,folder,args.seconds)


if __name__ == '__main__':
    main()
