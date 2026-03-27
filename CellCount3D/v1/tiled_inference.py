"""
Tiled Inference 模組 (V2 Style)
用於處理大圖的切割推理和結果合併
"""

import gc
import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
from tqdm import tqdm

from merge_utils import (
    merge_detections_greedy,
    merge_detections_nms,
    merge_detections_by_overlap,
    assign_global_ids
)

class TiledInference:
    """
    Tiled Inference 處理器
    將大圖切割成小 tiles，分別推理後合併結果
    """
    
    def __init__(self, 
                 model,
                 tile_size: int = 640,
                 overlap: int = 100,
                 conf_threshold: float = 0.2):
        self.model = model
        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = tile_size - overlap
        self.conf_threshold = conf_threshold
        
        print(f"Tiled Inference 初始化:")
        print(f"  Tile 大小: {tile_size}×{tile_size}")
        print(f"  Overlap: {overlap} pixels")
    
    def crop_image(self, 
                    image: np.ndarray,
                    crop_region: Tuple[int, int, int, int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        x, y, w, h = crop_region
        if len(image.shape) == 2:
            cropped = image[y:y+h, x:x+w]
        else:
            cropped = image[y:y+h, x:x+w, :]
        return cropped, (x, y)
    
    def generate_tiles(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int], int]]:
        h, w = image.shape[:2]
        tiles = []
        tile_id = 0
        n_rows = (h - self.tile_size) // self.stride + 1
        n_cols = (w - self.tile_size) // self.stride + 1
        
        for row in range(n_rows):
            y = row * self.stride
            for col in range(n_cols):
                x = col * self.stride
                tile = image[y:y+self.tile_size, x:x+self.tile_size]
                if tile.shape[0] != self.tile_size or tile.shape[1] != self.tile_size:
                    continue
                tiles.append((tile, (x, y), tile_id))
                tile_id += 1
        return tiles
    
    def convert_to_global_coords(self,
                                 detection: Dict,
                                 tile_offset: Tuple[int, int],
                                 crop_offset: Tuple[int, int],
                                 tile_id: int) -> Dict:
        tile_x, tile_y = tile_offset
        crop_x, crop_y = crop_offset
        global_det = detection.copy()
        
        if 'bbox' in detection:
            bbox = detection['bbox']
            global_det['bbox'] = [
                bbox[0] + tile_x + crop_x,
                bbox[1] + tile_y + crop_y,
                bbox[2],
                bbox[3]
            ]
        
        if 'center' in detection:
            cx, cy = detection['center']
            global_det['center'] = (cx + tile_x + crop_x, cy + tile_y + crop_y)
        elif 'bbox' in detection:
            bbox = detection['bbox']
            cx = bbox[0] + bbox[2] / 2
            cy = bbox[1] + bbox[3] / 2
            global_det['center'] = (cx + tile_x + crop_x, cy + tile_y + crop_y)
        
        if 'mask' in detection:
            global_det['mask'] = detection['mask']
            global_det['tile_offset'] = (tile_x + crop_x, tile_y + crop_y)
        
        global_det['tile_id'] = tile_id
        return global_det
    
    def process_single_image(self,
                            image_path: str,
                            crop_region: Tuple[int, int, int, int],
                            merge_method: str = 'greedy',
                            merge_iou_threshold: float = 0.5,
                            merge_dist_threshold: float = 30,
                            debug: bool = False) -> List[Dict]:
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(f"無法讀取圖片: {image_path}")
        image_np = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        cropped, crop_offset = self.crop_image(image_np, crop_region)
        tiles = self.generate_tiles(cropped)
        
        all_detections = []
        tile_imgs    = [tile_img    for tile_img, _, _    in tiles]
        tile_offsets = [tile_offset for _, tile_offset, _ in tiles]
        tile_ids     = [tile_id     for _, _, tile_id     in tiles]

        batch_results = self.model.predict(tile_imgs, threshold=self.conf_threshold)
        del tile_imgs
        tiles = None

        if not isinstance(batch_results, list):
            batch_results = [batch_results]

        for detections, tile_offset, tile_id in zip(batch_results, tile_offsets, tile_ids):
            if detections is None or len(detections) == 0:
                continue
            for i in range(len(detections)):
                bbox_xyxy = detections.xyxy[i]
                mask = np.array(detections.mask[i])
                det = {
                    'bbox': [
                        float(bbox_xyxy[0]),
                        float(bbox_xyxy[1]),
                        float(bbox_xyxy[2] - bbox_xyxy[0]),
                        float(bbox_xyxy[3] - bbox_xyxy[1])
                    ],
                    'mask':       mask,
                    'confidence': float(detections.confidence[i]),
                    'class_id':   int(detections.class_id[i]),
                    'tile_id':    tile_id
                }
                ys, xs = np.nonzero(mask)
                if len(ys) > 0:
                    det['center'] = (float(xs.mean()), float(ys.mean()))
                    det['area']   = float(len(ys))
                else:
                    bbox = det['bbox']
                    det['center'] = (float(bbox[0] + bbox[2] / 2), float(bbox[1] + bbox[3] / 2))
                    det['area']   = float(bbox[2] * bbox[3])

                global_det = self.convert_to_global_coords(det, tile_offset, crop_offset, tile_id)
                all_detections.append(global_det)

        cropped_h, cropped_w = cropped.shape[:2]
        del batch_results, image_np, image_bgr, cropped
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        if merge_method == 'overlap':
            n_cols = (cropped_w - self.tile_size) // self.stride + 1
            n_rows = (cropped_h - self.tile_size) // self.stride + 1
            merged = merge_detections_by_overlap(all_detections, n_cols=n_cols, n_rows=n_rows, 
                                               tile_size=self.tile_size, stride=self.stride, 
                                               crop_offset=crop_offset, iou_threshold=merge_iou_threshold, 
                                               dist_threshold=merge_dist_threshold, debug=debug)
        elif merge_method == 'greedy':
            merged = merge_detections_greedy(all_detections, iou_threshold=merge_iou_threshold, 
                                           dist_threshold=merge_dist_threshold, use_mask=True, debug=debug)
        elif merge_method == 'nms':
            merged = merge_detections_nms(all_detections, iou_threshold=merge_iou_threshold, 
                                        use_mask=True, debug=debug)
        else:
            merged = all_detections
        
        merged = assign_global_ids(merged, start_id=0)

        for det in merged:
            mask = det.get('mask')
            if mask is None:
                det['polygon'] = []
                continue
            off_x, off_y = 0, 0
            if 'tile_offset' in det:
                off_x, off_y = int(det['tile_offset'][0]), int(det['tile_offset'][1])
            mask_u8 = mask.astype(np.uint8) if mask.dtype != np.uint8 else mask
            contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest = max(contours, key=cv2.contourArea)
                pts = largest.reshape(-1, 2)
                pts[:, 0] += off_x
                pts[:, 1] += off_y
                det['polygon'] = pts.tolist()
            else:
                bx, by, bw, bh = [int(v) for v in det['bbox']]
                det['polygon'] = [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]]
            del det['mask']

        return merged
    
    def save_detections(self, detections: List[Dict], output_file: str, image_path: str, 
                       crop_region: Tuple[int, int, int, int], save_masks: bool = False):
        data = {
            'image_path': str(image_path),
            'crop_region': crop_region,
            'num_detections': len(detections),
            'detections': []
        }
        for det in detections:
            det_data = {
                'id': det['id'], 'bbox': det['bbox'], 'center': det['center'],
                'area': det.get('area', 0), 'confidence': det['confidence'], 'class_id': det['class_id']
            }
            if save_masks and 'mask' in det:
                coords = np.argwhere(det['mask'])
                det_data['mask_coords'] = coords.tolist()
            if 'source_tiles' in det:
                det_data['source_tiles'] = det['source_tiles']
            data['detections'].append(det_data)
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)