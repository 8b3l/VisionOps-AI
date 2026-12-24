import json
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from src.detection_results import iou, demo_nms, frame_report, save_report

A = [0, 0, 100, 100]
B = [20, 0, 120, 100]


class Tensor(list):
    def cpu(self):
        return self

    def tolist(self):
        return list(self)


def fake_result():
    boxes = SimpleNamespace(xyxy=Tensor([A, B]), conf=Tensor([.92, .81]),
                            cls=Tensor([0., 0.]))
    return SimpleNamespace(boxes=boxes, orig_shape=(480, 640), names={0: "person"})


class TestResults(unittest.TestCase):
    def test_overlap(self):
        self.assertAlmostEqual(iou(A, B), 2/3)

    def test_touching(self):
        self.assertEqual(iou(A, [100, 0, 150, 100]), 0)

    def test_zero_area(self):
        self.assertEqual(iou([0]*4, [0]*4), 0)

    def test_summary(self):
        r = frame_report(fake_result(), 7)
        self.assertEqual((r["width"], r["height"], r["count"]), (640, 480, 2))
        self.assertEqual(r["counts"], {"person": 2})

    def test_empty(self):
        result = fake_result()
        result.boxes = SimpleNamespace(xyxy=Tensor(), conf=Tensor(), cls=Tensor())
        self.assertEqual(frame_report(result, 1)["detections"], [])

    def test_best_wins(self):
        a, b = frame_report(fake_result(), 1)["detections"]
        self.assertEqual(demo_nms([b, a]), [a])
        self.assertEqual(demo_nms([a, b], .70), [a, b])

    def test_different_classes(self):
        a, b = frame_report(fake_result(), 1)["detections"]
        b.update(class_id=39, class_name="bottle")
        self.assertEqual(demo_nms([a, b]), [a, b])

    def test_json(self):
        with TemporaryDirectory() as folder:
            report = frame_report(fake_result(), 1)
            self.assertEqual(json.loads(save_report(report, folder).read_text()), report)
