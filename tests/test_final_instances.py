import unittest
import numpy as np
from pycocotools import mask as mu
from airs_sam3.instance_io import final_instances
from scripts.eval_instances import prepare_predictions, evaluate


class FinalInstanceTests(unittest.TestCase):
    def setUp(self):
        pan = np.zeros((8, 9, 3), np.uint8)
        pan[:, :, 0] = 3
        pan[2:5, 3:6] = [11, 1, 7]
        self.pan = pan
        self.records = [dict(decision='assigned', instance_id=263, category_id=11, rank_score=.72)]
        self.pred = final_instances(pan, self.records, 7)
        self.gt = dict(images=[dict(id=7, file_name='sample.jpg', width=9, height=8)], categories=[dict(id=11, name='boat'), dict(id=14, name='buoy')], annotations=[dict(id=1, image_id=7, category_id=11, segmentation=self.pred[0]['segmentation'], area=9, bbox=[3, 2, 3, 3], iscrowd=0)])

    def test_geometry_score(self):
        self.assertEqual(self.pred[0]['score'], .72)
        np.testing.assert_array_equal(mu.decode(self.pred[0]['segmentation']), self.pan[:, :, 0] == 11)

    def test_manifest_mapping(self):
        image = dict(self.gt['images'][0], id=1)
        manifest = dict(format='airs_instances_v1', images=[image], annotations=[dict(self.pred[0], image_id=1)])
        self.assertEqual(prepare_predictions(self.gt, manifest), self.pred)
        manifest['images'] = []
        with self.assertRaises(ValueError):
            prepare_predictions(self.gt, manifest)

    def test_protocols(self):
        self.assertAlmostEqual(evaluate(self.gt, self.pred)['AP'], 100)
        wrong = [dict(self.pred[0], category_id=14)]
        self.assertEqual(evaluate(self.gt, wrong)['AP'], 0)
        self.assertAlmostEqual(evaluate(self.gt, wrong, True)['AP'], 100)
        self.assertEqual(evaluate(self.gt, [])['AP'], 0)

    def test_no_score_filter_or_bbox_area(self):
        low = [dict(self.pred[0], score=.00001, bbox=[0, 0, 9, 8], area=72)]
        prepared = prepare_predictions(self.gt, low)
        self.assertNotIn('bbox', prepared[0])
        self.assertAlmostEqual(evaluate(self.gt, prepared)['AP'], 100)

    def test_invalid_records_and_scores(self):
        with self.assertRaises(ValueError):
            final_instances(self.pan, [], 7)
        with self.assertRaises(ValueError):
            final_instances(self.pan, self.records * 2, 7)
        with self.assertRaises(ValueError):
            prepare_predictions(self.gt, [dict(self.pred[0], score=float('nan'))])


if __name__ == '__main__':
    unittest.main()
