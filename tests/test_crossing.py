import unittest
from types import SimpleNamespace
from src.crossing import CrossingCounter, tracked_report


class TestCrossing(unittest.TestCase):
    def setUp(self):
        self.c = CrossingCounter(320)

    def run_path(self, xs):
        return [event["direction"] for x in xs for event in self.c.update({7: x})]

    def test_first_seen(self):
        self.assertEqual(self.run_path([320, 340, 400]), [])

    def test_roundtrip(self):
        self.assertEqual(self.run_path([250, 320, 360, 400, 240]), ["L2R", "R2L"])

    def test_jitter(self):
        self.assertEqual(self.run_path([250, 304, 330, 315, 336, 270]), [])

    def test_new_id(self):
        self.c.update({7: 250})
        self.assertFalse(self.c.update({8: 450}))

    def test_two_people(self):
        self.c.update({1: 210, 2: 410})
        self.c.update({1: 410, 2: 210})
        self.assertEqual(self.c.totals, {"L2R": 1, "R2L": 1})

    def test_short_gap(self):
        self.c.update({7: 250})
        for _ in range(5):
            self.c.update({})
        self.assertEqual(self.run_path([400]), ["L2R"])

    def test_long_gap(self):
        self.c.update({7: 250})
        for _ in range(6):
            self.c.update({})
        self.assertFalse(self.run_path([400]))

    def test_reset(self):
        self.run_path([200, 400])
        self.c.reset()
        self.assertFalse(self.run_path([200]))
        self.assertEqual(sum(self.c.totals.values()), 0)

    def test_missing_id(self):
        self.c.update({None: 220})
        self.assertFalse(self.c.update({None: 420}))
        self.assertFalse(self.c.memory)

    def test_adapter(self):
        def tensor(values):
            return SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: values))
        boxes = SimpleNamespace(xyxy=tensor([[100, 20, 300, 80]]), conf=tensor([.8]),
                                cls=tensor([0]), id=tensor([7.0]))
        result = SimpleNamespace(boxes=boxes, names={0: "person"}, orig_shape=(480, 640))
        row = tracked_report(result, 1)["detections"][0]
        self.assertEqual(row["center"], [200, 50])
        self.assertEqual(row["track_id"], 7)
        boxes.id = None
        self.assertIsNone(tracked_report(result, 2)["detections"][0]["track_id"])
