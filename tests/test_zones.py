import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from src.zones import ZoneMonitor, append_event


class TestZone(unittest.TestCase):
    def setUp(self):
        self.zone = ZoneMonitor((100, 100, 200, 200))
        self.here = {1: (150, 150)}

    def kinds(self, t, points=None):
        _, events = self.zone.update(self.here if points is None else points, t)
        return [e["kind"] for e in events]

    def test_outside(self):
        self.assertEqual(self.kinds(0, {3: (99, 150)}), [])

    def test_no_id(self):
        self.assertEqual(self.kinds(0, {None: (150, 150)}), [])

    def test_enter(self):
        self.assertEqual(self.kinds(0), ["ENTER"])

    def test_threshold_once(self):
        history = [self.kinds(i/2) for i in range(15)]
        self.assertEqual(history, [["ENTER"]] + [[]]*5 + [["ALERT"]] + [[]]*8)

    def test_exit_early(self):
        self.kinds(0)
        self.assertEqual(self.kinds(.3, {1:(230, 120)}), ["EXIT"])

    def test_jitter(self):
        self.kinds(0)
        self.assertEqual(self.kinds(.1, {1:(95, 120)}), [])

    def test_short_gap(self):
        self.kinds(0)
        self.assertEqual(self.zone.update({}, .2), ({}, []))
        self.assertEqual(self.kinds(.5), [])

    def test_lost(self):
        self.kinds(0)
        self.assertEqual(self.kinds(.6, {}), ["LOST"])
        self.assertEqual(self.kinds(.7), ["ENTER"])

    def test_two_people(self):
        both = {1:(120,120), 16:(180,180)}
        for i in range(6):
            self.kinds(i/2, self.here if i < 2 else both)
        state, events = self.zone.update(both, 3)
        self.assertEqual([e["track_id"] for e in events], [1])
        self.assertEqual(state[16]["dwell_s"], 2)

    def test_reentry(self):
        for start in (0, 4):
            for i in range(6):
                self.kinds(start+i/2)
            self.assertEqual(self.kinds(start+3), ["ALERT"])
            self.kinds(start+3.25, {1:(10,10)})

    def test_jsonl(self):
        with TemporaryDirectory() as d:
            p = Path(d)/"test.jsonl"
            for i in range(2):
                append_event(p, i, {"kind":"ENTER", "track_id":i})
            self.assertEqual([json.loads(s)["frame_id"] for s in p.read_text().splitlines()], [0,1])
