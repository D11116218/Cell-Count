"""
合併重疊物件的工具函數 (V2 Style)
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_bbox_iou(bbox1: List[float], bbox2: List[float]) -> float:
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    union = w1 * h1 + w2 * h2 - intersection
    if union == 0:
        return 0.0
    return float(intersection / union)


def get_mask_center(mask: np.ndarray) -> Tuple[float, float]:
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return (0.0, 0.0)
    cy = coords[:, 0].mean()
    cx = coords[:, 1].mean()
    return (float(cx), float(cy))


def get_bbox_center(bbox: List[float]) -> Tuple[float, float]:
    x, y, w, h = bbox
    return (x + w / 2, y + h / 2)


def is_same_object(det1: Dict, det2: Dict, iou_threshold: float = 0.4, 
                   dist_threshold: float = 30, use_mask: bool = True) -> bool:
    if use_mask and 'mask' in det1 and 'mask' in det2:
        iou = compute_mask_iou(det1['mask'], det2['mask'])
    else:
        iou = compute_bbox_iou(det1['bbox'], det2['bbox'])
    
    if 'center' in det1 and 'center' in det2:
        center1, center2 = det1['center'], det2['center']
    elif 'mask' in det1 and 'mask' in det2:
        center1, center2 = get_mask_center(det1['mask']), get_mask_center(det2['mask'])
    else:
        center1, center2 = get_bbox_center(det1['bbox']), get_bbox_center(det2['bbox'])
    
    distance = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    return (iou > iou_threshold) and (distance < dist_threshold)


def merge_detections_greedy(detections: List[Dict], iou_threshold: float = 0.5, 
                             dist_threshold: float = 30, use_mask: bool = True, debug: bool = False) -> List[Dict]:
    if not detections: return []
    sorted_dets = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
    merged, used = [], set()
    for i, det1 in enumerate(sorted_dets):
        if i in used: continue
        group = [det1]
        for j, det2 in enumerate(sorted_dets[i+1:], start=i+1):
            if j not in used and is_same_object(det1, det2, iou_threshold, dist_threshold, use_mask):
                group.append(det2)
                used.add(j)
        best = det1.copy()
        best['source_tiles'] = [d['tile_id'] for d in group if 'tile_id' in d]
        merged.append(best)
        used.add(i)
    return merged


def merge_detections_nms(detections: List[Dict], iou_threshold: float = 0.5, use_mask: bool = True, debug: bool = False) -> List[Dict]:
    if not detections: return []
    sorted_dets = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
    keep = []
    while sorted_dets:
        best = sorted_dets.pop(0)
        keep.append(best)
        sorted_dets = [d for d in sorted_dets if (compute_mask_iou(best['mask'], d['mask']) if use_mask and 'mask' in best and 'mask' in d else compute_bbox_iou(best['bbox'], d['bbox'])) <= iou_threshold]
    return keep


def assign_global_ids(detections: List[Dict], start_id: int = 0) -> List[Dict]:
    for i, det in enumerate(detections):
        det['id'] = start_id + i
    return detections


def generate_overlap_regions(n_cols: int, n_rows: int, tile_size: int, stride: int, crop_offset: Tuple[int, int]) -> List[Dict]:
    regions = []
    overlap_width = tile_size - stride
    crop_x, crop_y = crop_offset
    for row in range(n_rows):
        for col in range(n_cols - 1):
            regions.append({'type': 'horizontal', 'tiles': [row * n_cols + col, row * n_cols + col + 1], 
                          'region': (crop_x + (col + 1) * stride, crop_y + row * stride, overlap_width, tile_size)})
    for row in range(n_rows - 1):
        for col in range(n_cols):
            regions.append({'type': 'vertical', 'tiles': [row * n_cols + col, (row + 1) * n_cols + col], 
                          'region': (crop_x + col * stride, crop_y + (row + 1) * stride, tile_size, overlap_width)})
    return regions


def get_objects_in_region(detections: List[Dict], region: Tuple[int, int, int, int]) -> List[Dict]:
    x, y, w, h = region
    result = []
    for det in detections:
        cx, cy = det.get('center', get_bbox_center(det['bbox']))
        if x <= cx < x + w and y <= cy < y + h:
            result.append(det)
    return result


def compute_mask_iou_in_region(det1: Dict, det2: Dict, region: Tuple[int, int, int, int]) -> float:
    mask1, mask2 = det1['mask'], det2['mask']
    off1, off2 = det1.get('tile_offset', (0, 0)), det2.get('tile_offset', (0, 0))
    rx, ry, rw, rh = region
    
    m1_y1, m1_y2 = max(0, ry - off1[1]), min(mask1.shape[0], ry + rh - off1[1])
    m1_x1, m1_x2 = max(0, rx - off1[0]), min(mask1.shape[1], rx + rw - off1[0])
    m2_y1, m2_y2 = max(0, ry - off2[1]), min(mask2.shape[0], ry + rh - off2[1])
    m2_x1, m2_x2 = max(0, rx - off2[0]), min(mask2.shape[1], rx + rw - off2[0])
    
    if m1_y2 <= m1_y1 or m1_x2 <= m1_x1 or m2_y2 <= m2_y1 or m2_x1 >= m2_x2: return 0.0
    
    # Simple relative intersection check
    roi1, roi2 = mask1[m1_y1:m1_y2, m1_x1:m1_x2], mask2[m2_y1:m2_y2, m2_x1:m2_x2]
    # Align ROIs (assuming they are in the same global region)
    h_min, w_min = min(roi1.shape[0], roi2.shape[0]), min(roi1.shape[1], roi2.shape[1])
    intersection = np.logical_and(roi1[:h_min, :w_min], roi2[:h_min, :w_min]).sum()
    union = np.logical_or(roi1[:h_min, :w_min], roi2[:h_min, :w_min]).sum()
    return float(intersection / union) if union > 0 else 0.0


def is_same_object_in_overlap(det1: Dict, det2: Dict, overlap_region: Tuple[int, int, int, int], 
                              iou_threshold: float = 0.5, dist_threshold: float = 30) -> bool:
    c1, c2 = det1.get('center', get_bbox_center(det1['bbox'])), det2.get('center', get_bbox_center(det2['bbox']))
    if np.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2) > dist_threshold: return False
    return (compute_mask_iou_in_region(det1, det2, overlap_region) if 'mask' in det1 and 'mask' in det2 
            else compute_bbox_iou(det1['bbox'], det2['bbox'])) > iou_threshold


def merge_detections_by_overlap(all_detections, n_cols, n_rows, tile_size, stride, crop_offset, 
                               iou_threshold=0.5, dist_threshold=30, debug=False):
    if not all_detections: return []
    by_tile = {}
    for det in all_detections:
        tid = det.get('tile_id', 0)
        by_tile.setdefault(tid, []).append(det)
    
    overlap_regions = generate_overlap_regions(n_cols, n_rows, tile_size, stride, crop_offset)
    duplicates = set()
    for overlap in overlap_regions:
        t1_objs = get_objects_in_region(by_tile.get(overlap['tiles'][0], []), overlap['region'])
        t2_objs = get_objects_in_region(by_tile.get(overlap['tiles'][1], []), overlap['region'])
        for o1 in t1_objs:
            for o2 in t2_objs:
                if is_same_object_in_overlap(o1, o2, overlap['region'], iou_threshold, dist_threshold):
                    duplicates.add(id(o2) if o1['confidence'] >= o2['confidence'] else id(o1))
    return [det for det in all_detections if id(det) not in duplicates]