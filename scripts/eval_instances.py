"""Evaluate scored final masks against verified, complete official LaRS Val GT."""
import argparse
import copy
import contextlib
import hashlib
import io
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def prepare_predictions(gt, predictions):
    images = {im['id']: im for im in gt['images']}
    categories = {c['id'] for c in gt['categories']}
    mapping = None
    if isinstance(predictions, dict):
        if predictions.get('format') != 'airs_instances_v1':
            raise ValueError('Unsupported prediction manifest')
        by_name = {im['file_name']: im for im in images.values()}
        provided = predictions['images']
        if len(provided) != len(by_name) or {im['file_name'] for im in provided} != set(by_name):
            raise ValueError('Prediction manifest must cover the complete GT image set')
        mapping = {}
        for im in provided:
            reference = by_name[im['file_name']]
            if im['id'] in mapping or any(im[k] != reference[k] for k in ('width', 'height')):
                raise ValueError('Duplicate image ID or incorrect original dimensions')
            mapping[im['id']] = reference['id']
        predictions = predictions['annotations']
    from pycocotools import mask as mu
    result = []
    for pred in predictions:
        image_id = mapping[pred['image_id']] if mapping is not None else pred['image_id']
        if image_id not in images or pred['category_id'] not in categories:
            raise ValueError('Unknown image/category ID')
        score = float(pred['score'])
        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError('Invalid confidence score')
        im = images[image_id]
        rle = pred['segmentation']
        if not isinstance(rle, dict) or rle.get('size') != [im['height'], im['width']]:
            raise ValueError('Expected original-size RLE')
        if not isinstance(rle.get('counts'), str) or mu.decode(rle).shape != (im['height'], im['width']):
            raise ValueError('Invalid compressed RLE')
        # loadRes must derive segmentation area/bbox from the mask, not a box export.
        result.append(dict(image_id=image_id, category_id=pred['category_id'], score=score, segmentation=rle))
    return result


def evaluate(gt, predictions, agnostic=False):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    dataset, predictions = copy.deepcopy(gt), copy.deepcopy(predictions)
    if agnostic:
        dataset['categories'] = [{'id': 1, 'name': 'obstacle'}]
        for annotation in dataset['annotations'] + predictions:
            annotation['category_id'] = 1
    with contextlib.redirect_stdout(io.StringIO()):
        reference = COCO()
        reference.dataset = dataset
        reference.createIndex()
        if predictions:
            detected = reference.loadRes(predictions)
        else:
            detected = COCO()
            detected.dataset = dict(images=dataset['images'], categories=dataset['categories'], annotations=[])
            detected.createIndex()
        evaluator = COCOeval(reference, detected, 'segm')
        evaluator.params.imgIds = sorted(reference.imgs)
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return dict(zip(('AP', 'AP50', 'AP75', 'AR100'), [float(evaluator.stats[i] * 100) for i in (0, 1, 2, 8)]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gt', type=Path, required=True)
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--lars-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--protocol', choices=('aware', 'agnostic', 'both'), default='both')
    a = p.parse_args()
    from scripts.verify_lars_instance_gt import verify
    verified = verify(a.lars_root, a.gt, expected_images=198, expected_instances=1107)
    gt = json.loads(a.gt.read_text(encoding='utf-8'))
    predictions = prepare_predictions(gt, json.loads(a.predictions.read_text(encoding='utf-8')))
    result = {'unit': 'percent', 'GT': verified, 'predictions_sha256': hashlib.sha256(a.predictions.read_bytes()).hexdigest(), 'prediction_count': len(predictions)}
    for name in ('aware', 'agnostic'):
        if a.protocol in (name, 'both'):
            result[name] = evaluate(gt, predictions, name == 'agnostic')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps({k: result[k] for k in ('aware', 'agnostic') if k in result}))


if __name__ == '__main__':
    main()
