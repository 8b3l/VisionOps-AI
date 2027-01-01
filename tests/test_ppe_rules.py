from src.ppe_rules import AlertGate, associate


def row(name='Person',pid=1,x=0):
    box=[x,0,x+100,200] if name=='Person' else [x+30,10,x+70,30]
    return dict(track_id=pid,class_name=name,xyxy=box,confidence=.9)


def test_missing_evidence():
    assert associate([row()])[1]['helmet']=='unknown'


def test_conflict():
    assert associate([row(),row('helmet'),row('no_helmet')])[1]['helmet']=='conflict'


def test_two_people():
    r=associate([row(),row(pid=2,x=140),row('helmet'),row('no_helmet',x=140)])
    assert r[1]['helmet']=='present' and r[2]['helmet']=='missing'


def test_ambiguous():
    r=associate([row(),row(pid=2,x=10),row('helmet')])
    assert all(v['helmet']=='unknown' for v in r.values())


def test_torso():
    v=dict(row('vest'),xyxy=[5,60,90,120])
    assert associate([row(),v])[1]['vest']=='present'


def test_once():
    g=AlertGate()
    s={1:{'vest':'missing'}}
    assert [len(g.update(s,i/2)) for i in range(7)]==[0,0,0,0,1,0,0]


def test_interrupted():
    g=AlertGate()
    s={1:{'vest':'missing'}}
    for t in (0,.5,1,1.5):
        g.update(s,t)
    g.update({1:{'vest':'unknown'}},1.8)
    assert not g.update(s,2)


def test_gap():
    g=AlertGate()
    s={1:{'vest':'missing'}}
    g.update(s,0)
    assert not g.update(s,3)
