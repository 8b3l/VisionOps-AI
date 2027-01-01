from src.ppe_bench import stats, compare, measure
from types import SimpleNamespace
import pytest


def box(k=1,x=0):
    return dict(class_id=k,xyxy=[x,0,x+10,10],confidence=.6)


def test_stats_v9():
    assert stats(list(range(1,21)))['p95_ms']==19
    assert stats([20,20])['predict_fps']==50


def test_zero():
    with pytest.raises(ValueError):
        stats([0])


def test_duplicate():
    assert compare([box(),box()],[box()])['pt_only']==1


def test_wrong_class():
    assert compare([box()],[box(2)])['matched']==0


def test_wrong_location():
    assert compare([box()],[box(x=10)])['onnx_only']==1


def test_order():
    assert compare([box(),box(2)],[box(2),box()])['matched']==2


def test_runs():
    class Fake:
        def predict(self,im,**kw):
            return [SimpleNamespace(orig_shape=(10,10),boxes=None)]
    r,p=measure(dict(pt=Fake(),onnx=Fake()),list(range(4)),[5])
    assert r['pt']['n']==r['onnx']['n']==len(p)==8
    assert r['matched_boxes']==0
