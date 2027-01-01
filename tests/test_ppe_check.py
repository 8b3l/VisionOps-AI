from src.ppe_check import Monitor, phase, summarize


def person(score=.8, pid=1):
    return dict(track_id=pid,class_name='Person',confidence=score,xyxy=[0,0,100,200])


def episode(m, start, pid=1):
    rows = [person(pid=pid),dict(class_name='no_helmet',confidence=.8,xyxy=[20,0,70,40])]
    return [e for i in range(5) for e in m.step(rows,start+i*.5)[1]]


def test_filter():
    assert set(Monitor().step([person(.49),person(.5,2),person(.9,None)],0)[0]) == {2}


def test_repetition():
    m = Monitor()
    assert len(episode(m,0)) == 1
    m.step([],2.1)
    assert not episode(m,3)
    assert m.suppressed == 1
    assert len(episode(m,15)) == 1


def test_other_track():
    m = Monitor()
    assert episode(m,0) and episode(m,3,2)


def test_schedule():
    assert [phase(t)[0] for t in (0,6,11,19,24)] == ['ONE','LEAVE','EMPTY','RETURN','BACK']


def test_empty():
    p = summarize([dict(phase='EMPTY',people=[dict(person(.31),accepted=False)])],.5)['phases']
    assert p['EMPTY']['tracked_frames'] == 1 and not p['EMPTY']['accepted_frames']
    assert p['BACK']['max_score'] is None
