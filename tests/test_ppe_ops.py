import json
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
import pytest
from src import ppe_ops as ops


NAMES = {0:'helmet', 2:'vest', 5:'Person', 6:'no_helmet', 11:'no_vest'}


def row(x=700, pid=1, label='Person', score=.90):
    y = 300 if label=='Person' else 140
    w,h = (100,200) if label=='Person' else (30,25)
    return dict(track_id=pid, class_name=label, confidence=score,
                xyxy=[x-w,y-h,x+w,y+h], center=[x,y])


def test_ids():
    assert ops.class_ids(NAMES)==[5,0,6,2,11]
    with pytest.raises(ValueError):
        ops.class_ids({0:'person'})


def test_weights(tmp_path):
    old=tmp_path/'perf_01'
    old.mkdir()
    (old/'yolo11n.onnx').touch()
    with pytest.raises(FileNotFoundError):
        ops.choose_model(root=tmp_path)
    for i in range(3):
        d=tmp_path/f'ppe_bench_{i}'
        d.mkdir()
        (d/'ppe_v3.onnx').touch()
        (d/'benchmark.json').write_text(json.dumps(dict(model='ppe_v3.pt',resolution=640,
                                                       onnx={'n':64})) if i<2 else '{')
    assert ops.choose_model(root=tmp_path).parent.name=='ppe_bench_1'


def test_non_person_and_untracked():
    s=ops.Session(1000,600)
    data = [row(pid=None),row(pid=2,score=.49),row(pid=3,label='helmet')]
    assert s.update(data,0)==({}, {}, {}, [])


def test_two_people_directions():
    s=ops.Session(1000,600)
    s.update([row(200),row(700,2)],0)
    *_,events=s.update([row(700),row(200,2)],.25)
    assert s.cross.totals=={'L2R':1,'R2L':1}
    assert len(events)==4
    assert {(e['kind'],e['track_id'],e.get('direction')) for e in events}=={
        ('CROSS',1,'L2R'),('CROSS',2,'R2L'),('ENTER',1,None),('EXIT',2,None)}


def test_independent_alerts():
    s=ops.Session(1000,600)
    for i in range(17):
        s.update([row(),row(pid=8,label='no_helmet')],i*.25)
    assert s.counts=={'ENTER':1,'ALERT':1,'PPE_REVIEW':1}
    assert s.update([],4.25)[3]==[]
    assert s.update([],4.75)[3][0]['kind']=='LOST'


def test_outside_cooldown():
    s=ops.Session(1000,600)
    data=[row(200),row(200,7,'no_helmet')]
    for i in range(5):
        event=s.update(data,i*.5)[3]
    assert not event[0]['in_zone']
    s.update([],2.1)
    for i in range(5):
        s.update(data,2.5+i*.5)
    assert s.ppe.suppressed==1 and s.counts=={'PPE_REVIEW':1}


def test_conflict_and_ambiguity():
    s=ops.Session(1000,600)
    data=[row(),row(700,8,'helmet'),row(700,9,'no_helmet')]
    assert s.update(data,0)[1][1]['helmet']=='conflict'
    assert s.update(data+[row(710,2)],.25)[1][1]['helmet']=='unknown'
    assert not s.ppe.gate.active


def test_long_gap():
    s=ops.Session(1000,600)
    for i in range(5):
        s.update([row(),row(pid=8,label='no_helmet')],i)
    assert not s.counts['PPE_REVIEW'] and not s.counts['ALERT']


def test_mock_camera_summary(monkeypatch,tmp_path):
    slot=Mock(dropped=0)
    slot.get.side_effect=lambda: (np.zeros((480,640,3),np.uint8),ops.perf_counter())
    monkeypatch.setattr(ops,'Latest',lambda:slot)
    monkeypatch.setattr(ops.cv2,'imshow',lambda *a:None)
    monkeypatch.setattr(ops.cv2,'destroyAllWindows',lambda:None)
    monkeypatch.setattr(ops,'read_key',lambda:27)
    model=Mock()
    model.names=NAMES
    model.track.return_value=[SimpleNamespace(orig_shape=(480,640),boxes=None)]
    ops.run(model,tmp_path/'ppe_v3.onnx',tmp_path)
    report=json.loads((tmp_path/'summary.json').read_text())
    assert report['status']=='stopped' and report['frames']==1
    assert model.track.call_count==4 and slot.stop
    assert model.track.call_args.kwargs['classes']==[5,0,6,2,11]
    assert report['events']==[] and report['peak_people']==0


def test_synthetic_session_and_log(monkeypatch,tmp_path):
    # A monotonic camera clock and box tensors without a webcam or Ultralytics.
    clock=[0.]
    def read():
        clock[0]+=.25
        return np.zeros((600,1000,3),np.uint8),clock[0]
    def tensor(vals):
        return SimpleNamespace(cpu=lambda:np.array(vals))
    def predict(*a,**k):
        x=200 if clock[0]<1.5 else 700
        boxes=SimpleNamespace(id=tensor([1,2]),conf=tensor([.9,.8]),cls=tensor([5,6]),
                              xyxy=tensor([row(x)['xyxy'],row(x,2,'no_helmet')['xyxy']]))
        clock[0]+=.005
        return [SimpleNamespace(boxes=boxes,names=NAMES,orig_shape=(600,1000))]
    slot=Mock(dropped=0)
    slot.get.side_effect=read
    monkeypatch.setattr(ops,'Latest',lambda:slot)
    monkeypatch.setattr(ops,'perf_counter',lambda:clock[0])
    monkeypatch.setattr(ops.cv2,'imshow',lambda *a:None)
    monkeypatch.setattr(ops.cv2,'destroyAllWindows',lambda:None)
    monkeypatch.setattr(ops,'read_key',lambda:255)
    model=SimpleNamespace(names=NAMES,track=predict)
    ops.run(model,tmp_path/'ppe_v3.onnx',tmp_path,seconds=5)
    report=json.loads((tmp_path/'summary.json').read_text())
    assert report['status']=='completed'
    assert report['events_by_kind']=={'CROSS':1,'ENTER':1,'PPE_REVIEW':1,'ALERT':1}
    assert report['peak_people']==1
    log=[json.loads(s) for s in (tmp_path/'events.jsonl').read_text().splitlines()]
    assert len(log)==4 and all(e['track_id']==1 for e in log)
    assert report['track_ms']['p95_ms']==5
