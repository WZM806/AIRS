"""Export final instance geometry and the scores retained by panoptic fusion."""
import numpy as np
from PIL import Image
from pycocotools import mask as mu

THING_IDS = {11, 12, 13, 14, 15, 16, 17, 19}


def final_instances(panoptic, records, image_id):
    ids = panoptic[..., 1].astype(np.int64) * 256 + panoptic[..., 2]
    assigned = {int(r['instance_id']): r for r in records if r['decision'] == 'assigned'}
    if len(assigned) != sum(r['decision'] == 'assigned' for r in records):
        raise ValueError('Duplicate assigned instance IDs')
    if set(np.unique(ids).tolist()) - {0} != set(assigned):
        raise ValueError('Fusion records and PNG instance IDs differ')
    result = []
    for instance_id, record in sorted(assigned.items()):
        mask = ids == instance_id
        category = int(record['category_id'])
        if category not in THING_IDS or not np.all(panoptic[..., 0][mask] == category):
            raise ValueError('Instance category mismatch')
        rle = mu.encode(np.asfortranarray(mask.astype(np.uint8)))
        rle['counts'] = rle['counts'].decode('ascii')
        result.append({'image_id': image_id, 'category_id': category,
                       'score': float(record['rank_score']), 'segmentation': rle})
    return result


def save_overlay(image, panoptic, path):
    colors = np.zeros_like(panoptic)
    for category, color in [(1, (247,195,37)), (3, (41,167,224)), (5, (90,75,164))]:
        colors[panoptic[..., 0] == category] = color
    ids = panoptic[..., 1].astype(np.int64) * 256 + panoptic[..., 2]
    for instance_id in np.unique(ids):
        if instance_id:
            colors[ids == instance_id] = [55 + (int(instance_id) * k) % 200 for k in (67, 103, 149)]
    overlay = np.rint(np.asarray(image) * .55 + colors * .45).astype(np.uint8)
    Image.fromarray(overlay).save(path)
