"""
Tiled Inference 模組
用於處理大圖的切割推理和結果合併

修改記錄:
- 2025-01-30: 修復 center 欄位缺失問題
  - 當 mask 為空時,從 bbox 計算 center,確保每個 detection 都有 center
  - convert_to_global_coords 加入 fallback 邏輯,如果沒有 center 就從 bbox 計算
  - 加入 warning 訊息方便追蹤異常情況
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
    create_global_mask,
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
        """
        初始化 Tiled Inference
        
        Args:
            model: RF-DETR 模型實例
            tile_size: Tile 大小
            overlap: Overlap 大小
            conf_threshold: 信心度閾值
        """
        self.model = model
        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = tile_size - overlap
        self.conf_threshold = conf_threshold
        
        print(f"Tiled Inference 初始化:")
        print(f"  Tile 大小: {tile_size}×{tile_size}")
        print(f"  Overlap: {overlap} pixels")
        print(f"  Stride: {self.stride} pixels")
    
    def crop_image(self, 
                   image: np.ndarray,
                   crop_region: Tuple[int, int, int, int]) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        裁剪圖片到指定區域
        
        Args:
            image: 原始圖片 [H, W] or [H, W, C]
            crop_region: (x, y, w, h) 裁剪區域
            
        Returns:
            cropped_image: 裁剪後的圖片
            offset: (x, y) 裁剪區域的左上角座標
        """
        x, y, w, h = crop_region
        
        if len(image.shape) == 2:
            cropped = image[y:y+h, x:x+w]
        else:
            cropped = image[y:y+h, x:x+w, :]
        
        return cropped, (x, y)
    
    def generate_tiles(self, image: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int], int]]:
        """
        生成 tiles
        
        Args:
            image: 圖片 [H, W, C]
            
        Returns:
            List of (tile_image, (x_offset, y_offset), tile_id)
        """
        h, w = image.shape[:2]
        tiles = []
        tile_id = 0
        
        # 計算 tile 數量
        n_rows = (h - self.tile_size) // self.stride + 1
        n_cols = (w - self.tile_size) // self.stride + 1
        
        print(f"\n生成 tiles:")
        print(f"  圖片大小: {w}×{h}")
        print(f"  Tile 數量: {n_cols}×{n_rows} = {n_cols * n_rows}")
        
        for row in range(n_rows):
            y = row * self.stride
            
            for col in range(n_cols):
                x = col * self.stride
                
                # 提取 tile
                tile = image[y:y+self.tile_size, x:x+self.tile_size]
                
                # 檢查 tile 大小是否正確
                if tile.shape[0] != self.tile_size or tile.shape[1] != self.tile_size:
                    print(f"  警告: Tile {tile_id} 大小不正確 {tile.shape}, 跳過")
                    continue
                
                tiles.append((tile, (x, y), tile_id))
                tile_id += 1
        
        return tiles
    
    def convert_to_global_coords(self,
                                 detection: Dict,
                                 tile_offset: Tuple[int, int],
                                 crop_offset: Tuple[int, int],
                                 tile_id: int) -> Dict:
        """
        將 tile 內的檢測結果轉換為全局座標
        
        重要：不創建全局 mask，只記錄 tile mask 和 offset
        這樣可以大幅節省記憶體
        
        Args:
            detection: Tile 內的檢測結果
            tile_offset: Tile 在裁剪圖中的偏移 (x, y)
            crop_offset: 裁剪區域在原圖中的偏移 (x, y)
            tile_id: Tile ID
            
        Returns:
            全局座標系的檢測結果
        """
        tile_x, tile_y = tile_offset
        crop_x, crop_y = crop_offset
        
        # 複製檢測結果
        global_det = detection.copy()
        
        # 轉換 bbox（全局座標）
        if 'bbox' in detection:
            bbox = detection['bbox']
            global_det['bbox'] = [
                bbox[0] + tile_x + crop_x,
                bbox[1] + tile_y + crop_y,
                bbox[2],
                bbox[3]
            ]
        
        # 轉換 center（全局座標）
        # 確保一定有 center,沒有的話從 bbox 計算
        if 'center' in detection:
            cx, cy = detection['center']
            global_det['center'] = (
                cx + tile_x + crop_x,
                cy + tile_y + crop_y
            )
        elif 'bbox' in detection:
            # 如果沒有 center,從 bbox 計算
            bbox = detection['bbox']
            cx = bbox[0] + bbox[2] / 2
            cy = bbox[1] + bbox[3] / 2
            global_det['center'] = (
                cx + tile_x + crop_x,
                cy + tile_y + crop_y
            )
            print(f"Warning: Detection missing center in convert_to_global_coords, calculated from bbox")
        
        # mask 已裁切到 bbox 大小，tile_offset 記錄的是 bbox 左上角的全圖座標
        # 讓讀取端可以用 bbox 全圖座標直接還原 mask 位置，不需要額外 offset
        if 'mask' in detection:
            global_det['mask'] = detection['mask']  # bbox 大小的裁切 mask
            # tile_offset 不再需要另存，bbox 全圖座標已足夠定位
            # 保留 tile_offset 供 merge_utils 使用（overlap 合併時需要）
            global_det['tile_offset'] = (tile_x + crop_x, tile_y + crop_y)
        
        # 記錄 tile_id
        global_det['tile_id'] = tile_id
        
        return global_det
    
    def process_single_image(self,
                            image_path: str,
                            crop_region: Tuple[int, int, int, int],
                            merge_method: str = 'greedy',
                            merge_iou_threshold: float = 0.5,
                            merge_dist_threshold: float = 30,
                            debug: bool = False) -> List[Dict]:
        """
        處理單張圖片
        
        Args:
            image_path: 圖片路徑
            crop_region: (x, y, w, h) 裁剪區域
            merge_method: 合併方法 ('greedy' or 'nms')
            merge_iou_threshold: IoU 閾值
            merge_dist_threshold: 距離閾值
            debug: 是否輸出除錯資訊
            
        Returns:
            合併後的檢測結果列表
        """
        # 1. 載入圖片
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            raise FileNotFoundError(f"無法讀取圖片: {image_path}")
        image_np = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        if debug:
            print(f"\n處理圖片: {image_path}")
            print(f"  原始大小: {image_np.shape[1]}×{image_np.shape[0]}")
        
        # 2. 裁剪
        cropped, crop_offset = self.crop_image(image_np, crop_region)
        
        if debug:
            print(f"  裁剪後大小: {cropped.shape[1]}×{cropped.shape[0]}")
            print(f"  裁剪偏移: {crop_offset}")
        
        # 3. 生成 tiles
        tiles = self.generate_tiles(cropped)
        
        # 4. Batch 推理（一次送全部 tiles，避免逐張推論的 GPU 閒置）
        all_detections = []

        tile_imgs    = [tile_img    for tile_img, _, _    in tiles]
        tile_offsets = [tile_offset for _, tile_offset, _ in tiles]
        tile_ids     = [tile_id     for _, _, tile_id     in tiles]

        # model.predict 接受 List[ndarray]，回傳 List[Detections]
        batch_results = self.model.predict(tile_imgs, threshold=self.conf_threshold)

        # tile_imgs 已送入模型，立即釋放避免 GPU/CPU 記憶體累積
        del tile_imgs
        tiles = None

        # 若只有一張 tile，API 可能回傳單一 Detections 而非 list，統一包成 list
        if not isinstance(batch_results, list):
            batch_results = [batch_results]

        for detections, tile_offset, tile_id in zip(batch_results, tile_offsets, tile_ids):
            if detections is None or len(detections) == 0:
                continue

            for i in range(len(detections)):
                bbox_xyxy = detections.xyxy[i]

                # mask 從 GPU tensor 轉為 CPU numpy
                # merge 階段需要 tile 大小的 mask 計算 IoU，裁切在 merge 後進行
                mask = np.array(detections.mask[i])   # 640×640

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

                # 計算 center 與 area（在 tile 大小的 mask 上，座標是 tile 內的）
                ys, xs = np.nonzero(mask)
                if len(ys) > 0:
                    det['center'] = (float(xs.mean()), float(ys.mean()))
                    det['area']   = float(len(ys))
                else:
                    bbox = det['bbox']
                    cx = bbox[0] + bbox[2] / 2
                    cy = bbox[1] + bbox[3] / 2
                    det['center'] = (float(cx), float(cy))
                    det['area']   = float(bbox[2] * bbox[3])
                    print(f"Warning: Empty mask for detection in tile {tile_id}, "
                          f"using bbox center: ({cx:.1f}, {cy:.1f})")

                global_det = self.convert_to_global_coords(
                    det, tile_offset, crop_offset, tile_id
                )
                all_detections.append(global_det)

        # batch_results 處理完畢後釋放，避免持有 GPU tensor 參照
        del batch_results
        # 大圖釋放前先記錄 shape（merge 步驟還需要）
        cropped_h, cropped_w = cropped.shape[:2]
        del image_np, image_bgr, cropped

        # 清理 GPU 快取，讓顯存回到可用狀態
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
        if debug:
            print(f"\n推理完成:")
            print(f"  總檢測數: {len(all_detections)}")
        
        # 5. 合併重疊物件（使用高效的 overlap-based 方法）
        if merge_method == 'overlap':
            # 計算 tiles 配置
            n_cols = (cropped_w - self.tile_size) // self.stride + 1
            n_rows = (cropped_h - self.tile_size) // self.stride + 1
            
            merged = merge_detections_by_overlap(
                all_detections,
                n_cols=n_cols,
                n_rows=n_rows,
                tile_size=self.tile_size,
                stride=self.stride,
                crop_offset=crop_offset,
                iou_threshold=merge_iou_threshold,
                dist_threshold=merge_dist_threshold,
                debug=debug
            )
        elif merge_method == 'greedy':
            merged = merge_detections_greedy(
                all_detections,
                iou_threshold=merge_iou_threshold,
                dist_threshold=merge_dist_threshold,
                use_mask=True,
                debug=debug
            )
        elif merge_method == 'nms':
            merged = merge_detections_nms(
                all_detections,
                iou_threshold=merge_iou_threshold,
                use_mask=True,
                debug=debug
            )
        else:
            raise ValueError(f"Unknown merge method: {merge_method}")
        
        # 6. 分配全局 ID
        merged = assign_global_ids(merged, start_id=0)

        # 7. Merge 完成後：tile mask → polygon（全圖座標），丟棄 pixel mask
        #
        # merge 階段已用 tile mask 計算 IoU，任務完成。
        # 之後追蹤、可視化、儲存都改用 polygon（輪廓座標），
        for det in merged:
            mask = det.get('mask')
            if mask is None:
                det['polygon'] = []
                continue

            # tile_offset：tile 左上角在全圖的座標
            off_x, off_y = 0, 0
            if 'tile_offset' in det:
                off_x, off_y = int(det['tile_offset'][0]), int(det['tile_offset'][1])

            # 確保 mask 是 uint8（findContours 需要）
            mask_u8 = mask.astype(np.uint8) if mask.dtype != np.uint8 else mask

            contours, _ = cv2.findContours(
                mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            if contours:
                # 取面積最大的輪廓（避免雜訊小輪廓）
                largest = max(contours, key=cv2.contourArea)
                # reshape: (N,1,2) → (N,2)，加上 tile_offset 轉成全圖座標
                pts = largest.reshape(-1, 2)
                pts[:, 0] += off_x
                pts[:, 1] += off_y
                det['polygon'] = pts.tolist()   # [[x0,y0],[x1,y1],...]，全圖座標
            else:
                # findContours 找不到輪廓（極少數情況），用 bbox 近似
                bx, by, bw, bh = [int(v) for v in det['bbox']]
                det['polygon'] = [
                    [bx, by], [bx + bw, by],
                    [bx + bw, by + bh], [bx, by + bh]
                ]

            del det['mask']

        return merged
    
    def save_detections(self,
                       detections: List[Dict],
                       output_file: str,
                       image_path: str,
                       crop_region: Tuple[int, int, int, int],
                       save_masks: bool = False):
        """
        儲存檢測結果為 JSON
        
        Args:
            detections: 檢測結果列表
            output_file: 輸出檔案路徑
            image_path: 原始圖片路徑
            crop_region: 裁剪區域
            save_masks: 是否儲存 mask（會很大）
        """
        # 準備資料
        data = {
            'image_path': str(image_path),
            'crop_region': crop_region,
            'num_detections': len(detections),
            'detections': []
        }
        
        for det in detections:
            det_data = {
                'id': det['id'],
                'bbox': det['bbox'],
                'center': det['center'],
                'area': det.get('area', 0),
                'confidence': det['confidence'],
                'class_id': det['class_id']
            }
            
            # 可選：儲存 mask（會讓檔案變很大）
            if save_masks and 'mask' in det:
                # 壓縮 mask：只儲存座標
                mask = det['mask']
                coords = np.argwhere(mask)
                det_data['mask_coords'] = coords.tolist()
            
            # 記錄來源 tiles（用於除錯）
            if 'source_tiles' in det:
                det_data['source_tiles'] = det['source_tiles']
            
            data['detections'].append(det_data)
        
        # 儲存
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 檢測結果已儲存: {output_file}")
        print(f"  檢測數量: {len(detections)}")
        
        import os
        if os.path.exists(output_file):
            size_mb = os.path.getsize(output_file) / 1024 / 1024
            print(f"  檔案大小: {size_mb:.2f} MB")


def process_image_with_tiled_inference(image_path: str,
                                      model,
                                      output_dir: str,
                                      crop_region: Tuple[int, int, int, int] = (160, 164, 2260, 1720),
                                      tile_size: int = 640,
                                      overlap: int = 100,
                                      conf_threshold: float = 0.2,
                                      merge_method: str = 'overlap',
                                      merge_iou_threshold: float = 0.5,
                                      merge_dist_threshold: float = 30,
                                      save_masks: bool = False,
                                      debug: bool = False) -> List[Dict]:
    """
    使用 tiled inference 處理單張圖片（便捷函數）
    
    Args:
        image_path: 圖片路徑
        model: RF-DETR 模型
        output_dir: 輸出目錄
        crop_region: 裁剪區域 (x, y, w, h)
        tile_size: Tile 大小
        overlap: Overlap 大小
        conf_threshold: 信心度閾值
        merge_method: 合併方法
        merge_iou_threshold: IoU 閾值
        merge_dist_threshold: 距離閾值
        save_masks: 是否儲存 mask
        debug: 是否除錯模式
        
    Returns:
        檢測結果列表
    """
    # 創建輸出目錄
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)
    
    # 初始化 tiled inference
    tiled_inf = TiledInference(
        model=model,
        tile_size=tile_size,
        overlap=overlap,
        conf_threshold=conf_threshold
    )
    
    # 處理圖片
    detections = tiled_inf.process_single_image(
        image_path=image_path,
        crop_region=crop_region,
        merge_method=merge_method,
        merge_iou_threshold=merge_iou_threshold,
        merge_dist_threshold=merge_dist_threshold,
        debug=debug
    )
    
    # 儲存結果
    image_name = Path(image_path).stem
    output_file = output_path / f'{image_name}_detections.json'
    
    tiled_inf.save_detections(
        detections=detections,
        output_file=str(output_file),
        image_path=image_path,
        crop_region=crop_region,
        save_masks=save_masks
    )
    
    return detections


if __name__ == "__main__":
    print("Tiled Inference 模組")
    print("請使用 cell_tracker_tiled.py 進行完整的追蹤流程")