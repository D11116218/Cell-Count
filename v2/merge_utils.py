"""
合併重疊物件的工具函數
用於處理 tiled inference 後的重疊檢測

修改記錄:
- 2025-01-30: 加入防禦性檢查,處理缺少 'center' 欄位的檢測結果
  - get_objects_in_region: 當檢測缺少 center 時,嘗試從 bbox 或 mask 計算
  - is_same_object_in_overlap: 加入 center 欄位存在性檢查
  這些修改可以防止當某些圖片的檢測結果不完整時程式崩潰
"""

import numpy as np
from typing import List, Dict, Tuple, Optional


def compute_mask_iou(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """
    計算兩個 mask 的 IoU
    
    Args:
        mask1, mask2: Binary masks [H, W]
        
    Returns:
        IoU score (0-1)
    """
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    
    if union == 0:
        return 0.0
    
    return float(intersection / union)


def compute_bbox_iou(bbox1: List[float], bbox2: List[float]) -> float:
    """
    計算兩個 bbox 的 IoU
    
    Args:
        bbox1, bbox2: [x, y, w, h]
        
    Returns:
        IoU score (0-1)
    """
    x1, y1, w1, h1 = bbox1
    x2, y2, w2, h2 = bbox2
    
    # 計算交集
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
    """
    計算 mask 的質心
    
    Args:
        mask: Binary mask [H, W]
        
    Returns:
        (cx, cy) 座標
    """
    coords = np.argwhere(mask)
    
    if len(coords) == 0:
        return (0.0, 0.0)
    
    cy = coords[:, 0].mean()
    cx = coords[:, 1].mean()
    
    return (float(cx), float(cy))


def get_bbox_center(bbox: List[float]) -> Tuple[float, float]:
    """
    計算 bbox 的中心點
    
    Args:
        bbox: [x, y, w, h]
        
    Returns:
        (cx, cy) 座標
    """
    x, y, w, h = bbox
    return (x + w / 2, y + h / 2)


def is_same_object(det1: Dict, det2: Dict,
                   iou_threshold: float = 0.4,
                   dist_threshold: float = 30,
                   use_mask: bool = True) -> bool:
    """
    判斷兩個檢測是否為同一個物件
    
    使用 Mask IoU + 中心點距離的混合策略
    
    Args:
        det1, det2: 檢測結果字典，包含 'mask', 'bbox', 'center' 等
        iou_threshold: IoU 閾值
        dist_threshold: 中心點距離閾值（pixels）
        use_mask: 是否使用 mask IoU（否則用 bbox IoU）
        
    Returns:
        True 如果是同一個物件
    """
    # 1. 計算 IoU
    if use_mask and 'mask' in det1 and 'mask' in det2:
        iou = compute_mask_iou(det1['mask'], det2['mask'])
    else:
        iou = compute_bbox_iou(det1['bbox'], det2['bbox'])
    
    # 2. 計算中心點距離
    if 'center' in det1 and 'center' in det2:
        center1 = det1['center']
        center2 = det2['center']
    elif 'mask' in det1 and 'mask' in det2:
        center1 = get_mask_center(det1['mask'])
        center2 = get_mask_center(det2['mask'])
    else:
        center1 = get_bbox_center(det1['bbox'])
        center2 = get_bbox_center(det2['bbox'])
    
    distance = np.sqrt((center1[0] - center2[0])**2 + (center1[1] - center2[1])**2)
    
    # 3. 綜合判定（兩個條件都要滿足）
    return (iou > iou_threshold) and (distance < dist_threshold)


def merge_detections_greedy(detections: List[Dict],
                            iou_threshold: float = 0.5,
                            dist_threshold: float = 30,
                            use_mask: bool = True,
                            debug: bool = False) -> List[Dict]:
    """
    貪婪算法合併重疊的檢測結果
    
    策略：按信心度排序，高分優先，合併所有重疊的低分檢測
    
    Args:
        detections: 檢測結果列表
        iou_threshold: IoU 閾值
        dist_threshold: 中心點距離閾值
        use_mask: 是否使用 mask IoU
        debug: 是否輸出除錯資訊
        
    Returns:
        合併後的檢測結果列表
    """
    if len(detections) == 0:
        return []
    
    # 按信心度排序（從高到低）
    sorted_dets = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
    
    merged = []
    used = set()
    merge_count = 0
    
    for i, det1 in enumerate(sorted_dets):
        if i in used:
            continue
        
        # 找所有與 det1 重疊的物件
        group = [det1]
        group_indices = [i]
        
        for j, det2 in enumerate(sorted_dets[i+1:], start=i+1):
            if j in used:
                continue
            
            if is_same_object(det1, det2, iou_threshold, dist_threshold, use_mask):
                group.append(det2)
                group_indices.append(j)
                used.add(j)
        
        # 如果有合併，記錄來源
        if len(group) > 1:
            merge_count += len(group) - 1
            if debug:
                print(f"  合併 {len(group)} 個重疊物件: {group_indices}")
        
        # 選擇信心度最高的（已經是 det1）
        best = det1.copy()
        
        # 記錄來源 tiles（用於除錯）
        if 'source_tiles' not in best:
            best['source_tiles'] = []
        for det in group:
            if 'tile_id' in det:
                best['source_tiles'].append(det['tile_id'])
        
        merged.append(best)
        used.add(i)
    
    if debug:
        print(f"\n合併統計:")
        print(f"  原始檢測數: {len(detections)}")
        print(f"  合併後檢測數: {len(merged)}")
        print(f"  移除重複數: {merge_count}")
    
    return merged


def merge_detections_nms(detections: List[Dict],
                         iou_threshold: float = 0.5,
                         use_mask: bool = True,
                         debug: bool = False) -> List[Dict]:
    """
    使用 NMS (Non-Maximum Suppression) 合併重疊檢測
    
    這是一個簡化版本，只使用 IoU，不考慮距離
    
    Args:
        detections: 檢測結果列表
        iou_threshold: IoU 閾值
        use_mask: 是否使用 mask IoU
        debug: 是否輸出除錯資訊
        
    Returns:
        合併後的檢測結果列表
    """
    if len(detections) == 0:
        return []
    
    # 按信心度排序
    sorted_dets = sorted(detections, key=lambda x: x.get('confidence', 0), reverse=True)
    
    keep = []
    
    while sorted_dets:
        # 取信心度最高的
        best = sorted_dets.pop(0)
        keep.append(best)
        
        # 移除與 best IoU > threshold 的檢測
        remaining = []
        for det in sorted_dets:
            if use_mask and 'mask' in best and 'mask' in det:
                iou = compute_mask_iou(best['mask'], det['mask'])
            else:
                iou = compute_bbox_iou(best['bbox'], det['bbox'])
            
            if iou <= iou_threshold:
                remaining.append(det)
        
        sorted_dets = remaining
    
    if debug:
        print(f"\nNMS 統計:")
        print(f"  原始檢測數: {len(detections)}")
        print(f"  NMS 後檢測數: {len(keep)}")
        print(f"  移除重複數: {len(detections) - len(keep)}")
    
    return keep


def filter_mask_by_bbox(mask: np.ndarray, bbox: List[float]) -> np.ndarray:
    """
    過濾 bbox 外的 mask 雜訊
    
    Args:
        mask: 完整的 mask [H, W]
        bbox: [x, y, w, h]
        
    Returns:
        過濾後的 mask
    """
    x, y, w, h = bbox
    x1, y1 = int(x), int(y)
    x2, y2 = int(x + w), int(y + h)
    
    # 創建新 mask，只保留 bbox 內的部分
    filtered_mask = np.zeros_like(mask)
    filtered_mask[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    
    return filtered_mask


def assign_global_ids(detections: List[Dict], start_id: int = 0) -> List[Dict]:
    """
    為檢測結果分配全局 ID
    
    Args:
        detections: 檢測結果列表
        start_id: 起始 ID
        
    Returns:
        帶有全局 ID 的檢測結果
    """
    for i, det in enumerate(detections):
        det['id'] = start_id + i
    
    return detections


def generate_overlap_regions(n_cols: int = 4, 
                            n_rows: int = 3,
                            tile_size: int = 640,
                            stride: int = 540,
                            crop_offset: Tuple[int, int] = (160, 164)) -> List[Dict]:
    """
    自動生成所有 overlap 區域
    
    Args:
        n_cols: 列數（水平方向）
        n_rows: 行數（垂直方向）
        tile_size: Tile 大小
        stride: Stride（tile_size - overlap）
        crop_offset: 裁剪區域的偏移量
        
    Returns:
        Overlap 區域列表
    """
    regions = []
    overlap_width = tile_size - stride
    crop_x, crop_y = crop_offset
    
    # 水平 overlap（右邊界）
    for row in range(n_rows):
        for col in range(n_cols - 1):
            tile1 = row * n_cols + col
            tile2 = tile1 + 1
            
            # 全局座標
            x = crop_x + (col + 1) * stride
            y = crop_y + row * stride
            
            regions.append({
                'type': 'horizontal',
                'tiles': [tile1, tile2],
                'region': (x, y, overlap_width, tile_size)
            })
    
    # 垂直 overlap（下邊界）
    for row in range(n_rows - 1):
        for col in range(n_cols):
            tile1 = row * n_cols + col
            tile2 = tile1 + n_cols
            
            # 全局座標
            x = crop_x + col * stride
            y = crop_y + (row + 1) * stride
            
            regions.append({
                'type': 'vertical',
                'tiles': [tile1, tile2],
                'region': (x, y, tile_size, overlap_width)
            })
    
    return regions


def get_objects_in_region(detections: List[Dict], 
                          region: Tuple[int, int, int, int]) -> List[Dict]:
    """
    獲取在指定區域內的物件（基於中心點）
    
    Args:
        detections: 檢測結果列表
        region: (x, y, w, h) 區域範圍
        
    Returns:
        在區域內的物件列表
    """
    x, y, w, h = region
    result = []
    
    for det in detections:
        # 防禦性檢查 - 確保必要欄位存在
        if 'center' not in det:
            # 嘗試從其他資訊計算 center
            if 'bbox' in det:
                bbox_x, bbox_y, bbox_w, bbox_h = det['bbox']
                cx = bbox_x + bbox_w / 2
                cy = bbox_y + bbox_h / 2
                det['center'] = [cx, cy]
                print(f"Warning: Detection missing 'center' field, calculated from bbox: ({cx:.1f}, {cy:.1f})")
            elif 'mask' in det:
                cx, cy = get_mask_center(det['mask'])
                det['center'] = [cx, cy]
                print(f"Warning: Detection missing 'center' field, calculated from mask: ({cx:.1f}, {cy:.1f})")
            else:
                print(f"Error: Detection missing 'center', 'bbox', and 'mask' fields. Available keys: {list(det.keys())}")
                continue  # 跳過這個無效的檢測
        
        cx, cy = det['center']
        
        # 中心點在區域內
        if x <= cx < x + w and y <= cy < y + h:
            result.append(det)
    
    return result


def compute_mask_iou_in_region(det1: Dict,
                               det2: Dict,
                               region: Tuple[int, int, int, int]) -> float:
    """
    計算兩個檢測在指定區域內的 Mask IoU
    
    處理 tile mask（不是全局 mask）
    
    Args:
        det1, det2: 檢測結果，包含 'mask' (tile mask) 和 'tile_offset'
        region: (x, y, w, h) 全局座標的區域範圍
        
    Returns:
        IoU score (0-1)
    """
    # 獲取 tile mask 和 offset
    mask1 = det1['mask']
    mask2 = det2['mask']
    offset1 = det1.get('tile_offset', (0, 0))
    offset2 = det2.get('tile_offset', (0, 0))
    
    rx, ry, rw, rh = region
    
    # 計算 mask1 在 region 中的有效範圍
    # mask1 的全局座標: [offset1[1]:offset1[1]+mask1.shape[0], offset1[0]:offset1[0]+mask1.shape[1]]
    # region 的全局座標: [ry:ry+rh, rx:rx+rw]
    
    # mask1 在 region 中的交集
    mask1_y1 = max(0, ry - offset1[1])
    mask1_y2 = min(mask1.shape[0], ry + rh - offset1[1])
    mask1_x1 = max(0, rx - offset1[0])
    mask1_x2 = min(mask1.shape[1], rx + rw - offset1[0])
    
    # mask2 在 region 中的交集
    mask2_y1 = max(0, ry - offset2[1])
    mask2_y2 = min(mask2.shape[0], ry + rh - offset2[1])
    mask2_x1 = max(0, rx - offset2[0])
    mask2_x2 = min(mask2.shape[1], rx + rw - offset2[0])
    
    # 檢查是否有有效範圍
    if mask1_y2 <= mask1_y1 or mask1_x2 <= mask1_x1:
        return 0.0
    if mask2_y2 <= mask2_y1 or mask2_x2 <= mask2_x1:
        return 0.0
    
    # 提取 region 內的 mask
    mask1_roi = mask1[mask1_y1:mask1_y2, mask1_x1:mask1_x2]
    mask2_roi = mask2[mask2_y1:mask2_y2, mask2_x1:mask2_x2]
    
    # 計算兩個 ROI 的交集區域（在全局座標系中）
    roi1_y1 = offset1[1] + mask1_y1
    roi1_y2 = offset1[1] + mask1_y2
    roi1_x1 = offset1[0] + mask1_x1
    roi1_x2 = offset1[0] + mask1_x2
    
    roi2_y1 = offset2[1] + mask2_y1
    roi2_y2 = offset2[1] + mask2_y2
    roi2_x1 = offset2[0] + mask2_x1
    roi2_x2 = offset2[0] + mask2_x2
    
    # 計算交集的全局座標
    inter_y1 = max(roi1_y1, roi2_y1)
    inter_y2 = min(roi1_y2, roi2_y2)
    inter_x1 = max(roi1_x1, roi2_x1)
    inter_x2 = min(roi1_x2, roi2_x2)
    
    if inter_y2 <= inter_y1 or inter_x2 <= inter_x1:
        return 0.0
    
    # 轉換為 mask1_roi 和 mask2_roi 的局部座標
    m1_y1 = inter_y1 - roi1_y1
    m1_y2 = inter_y2 - roi1_y1
    m1_x1 = inter_x1 - roi1_x1
    m1_x2 = inter_x2 - roi1_x1
    
    m2_y1 = inter_y1 - roi2_y1
    m2_y2 = inter_y2 - roi2_y1
    m2_x1 = inter_x1 - roi2_x1
    m2_x2 = inter_x2 - roi2_x1
    
    # 提取交集區域的 mask
    mask1_inter = mask1_roi[m1_y1:m1_y2, m1_x1:m1_x2]
    mask2_inter = mask2_roi[m2_y1:m2_y2, m2_x1:m2_x2]
    
    # 計算 IoU
    intersection = np.logical_and(mask1_inter, mask2_inter).sum()
    union = np.logical_or(mask1_inter, mask2_inter).sum()
    
    if union == 0:
        return 0.0
    
    return float(intersection / union)


def is_same_object_in_overlap(det1: Dict,
                              det2: Dict,
                              overlap_region: Tuple[int, int, int, int],
                              iou_threshold: float = 0.5,
                              dist_threshold: float = 30) -> bool:
    """
    判斷兩個物件是否為同一個（在 overlap 區域內）
    
    Args:
        det1, det2: 檢測結果（包含 tile mask 和 tile_offset）
        overlap_region: Overlap 區域 (x, y, w, h)
        iou_threshold: IoU 閾值
        dist_threshold: 中心點距離閾值
        
    Returns:
        True 如果是同一個物件
    """
    # 1. 快速檢查：中心點距離
    # 確保 center 欄位存在
    if 'center' not in det1:
        if 'bbox' in det1:
            det1['center'] = get_bbox_center(det1['bbox'])
        elif 'mask' in det1:
            det1['center'] = get_mask_center(det1['mask'])
        else:
            return False  # 無法計算 center,無法比較
    
    if 'center' not in det2:
        if 'bbox' in det2:
            det2['center'] = get_bbox_center(det2['bbox'])
        elif 'mask' in det2:
            det2['center'] = get_mask_center(det2['mask'])
        else:
            return False  # 無法計算 center,無法比較
    
    cx1, cy1 = det1['center']
    cx2, cy2 = det2['center']
    dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
    
    if dist > dist_threshold:
        return False
    
    # 2. 計算 overlap 區域內的 mask IoU
    if 'mask' in det1 and 'mask' in det2:
        iou = compute_mask_iou_in_region(det1, det2, overlap_region)
    else:
        # Fallback: 使用 bbox IoU
        iou = compute_bbox_iou(det1['bbox'], det2['bbox'])
    
    return iou > iou_threshold


def merge_detections_by_overlap(all_detections: List[Dict],
                                n_cols: int = 4,
                                n_rows: int = 3,
                                tile_size: int = 640,
                                stride: int = 540,
                                crop_offset: Tuple[int, int] = (160, 164),
                                iou_threshold: float = 0.5,
                                dist_threshold: float = 30,
                                debug: bool = False) -> List[Dict]:
    """
    高效合併：只比較 overlap 區域的物件
    
    這是正確且高效的做法！
    
    Args:
        all_detections: 所有檢測結果
        n_cols, n_rows: Tile 的列數和行數
        tile_size: Tile 大小
        stride: Stride
        crop_offset: 裁剪偏移
        iou_threshold: IoU 閾值
        dist_threshold: 距離閾值
        debug: 是否輸出除錯資訊
        
    Returns:
        合併後的檢測結果
    """
    if len(all_detections) == 0:
        return []
    
    if debug:
        print(f"\n開始高效合併（Overlap-based）...")
        print(f"  總檢測數: {len(all_detections)}")
    
    # 1. 按 tile_id 分組
    by_tile = {}
    for det in all_detections:
        tile_id = det.get('tile_id', 0)
        if tile_id not in by_tile:
            by_tile[tile_id] = []
        by_tile[tile_id].append(det)
    
    if debug:
        print(f"  Tiles 數量: {len(by_tile)}")
        for tid, dets in sorted(by_tile.items()):
            print(f"    Tile {tid}: {len(dets)} 個物件")
    
    # 2. 生成所有 overlap 區域
    overlap_regions = generate_overlap_regions(
        n_cols=n_cols,
        n_rows=n_rows,
        tile_size=tile_size,
        stride=stride,
        crop_offset=crop_offset
    )
    
    if debug:
        print(f"  Overlap 區域數量: {len(overlap_regions)}")
    
    # 3. 對每個 overlap 區域尋找重複物件
    duplicates = set()  # 使用物件的 id() 作為唯一標識
    keep_map = {}  # 記錄每個重複物件應該保留哪一個
    
    comparison_count = 0
    merge_count = 0
    
    for overlap_idx, overlap in enumerate(overlap_regions):
        tile1_id, tile2_id = overlap['tiles']
        region = overlap['region']
        overlap_type = overlap['type']
        
        # 獲取兩個 tiles 在 overlap 區域的物件
        tile1_objs = get_objects_in_region(by_tile.get(tile1_id, []), region)
        tile2_objs = get_objects_in_region(by_tile.get(tile2_id, []), region)
        
        if debug and (len(tile1_objs) > 0 or len(tile2_objs) > 0):
            print(f"\n  Overlap {overlap_idx} ({overlap_type}): "
                  f"Tiles [{tile1_id}, {tile2_id}]")
            print(f"    區域: {region}")
            print(f"    Tile {tile1_id} 物件數: {len(tile1_objs)}")
            print(f"    Tile {tile2_id} 物件數: {len(tile2_objs)}")
        
        # 只比較這個 overlap 區域的物件
        for obj1 in tile1_objs:
            for obj2 in tile2_objs:
                comparison_count += 1
                
                if is_same_object_in_overlap(obj1, obj2, region, 
                                            iou_threshold, dist_threshold):
                    # 保留信心度高的
                    if obj1['confidence'] >= obj2['confidence']:
                        duplicates.add(id(obj2))
                        keep_map[id(obj2)] = obj1
                    else:
                        duplicates.add(id(obj1))
                        keep_map[id(obj1)] = obj2
                    
                    merge_count += 1
                    
                    if debug:
                        kept = obj1 if obj1['confidence'] >= obj2['confidence'] else obj2
                        removed = obj2 if obj1['confidence'] >= obj2['confidence'] else obj1
                        print(f"      ✓ 合併: 保留 conf={kept['confidence']:.3f}, "
                              f"移除 conf={removed['confidence']:.3f}")
    
    # 4. 移除重複物件
    final = []
    for det in all_detections:
        if id(det) not in duplicates:
            final.append(det)
    
    if debug:
        print(f"\n合併統計:")
        print(f"  原始檢測數: {len(all_detections)}")
        print(f"  比較次數: {comparison_count}")
        print(f"  合併物件對數: {merge_count}")
        print(f"  移除重複數: {len(duplicates)}")
        print(f"  最終檢測數: {len(final)}")
        print(f"  減少比例: {len(duplicates) / len(all_detections) * 100:.1f}%")
    
    return final


def create_global_mask(tile_mask: np.ndarray,
                      tile_offset: Tuple[int, int],
                      global_shape: Tuple[int, int]) -> np.ndarray:
    """
    將 tile 的 mask 放到全局座標系
    
    Args:
        tile_mask: Tile 內的 mask [tile_h, tile_w]
        tile_offset: Tile 在全局的偏移 (x, y)
        global_shape: 全局圖片的大小 (H, W)
        
    Returns:
        全局座標系的 mask [global_H, global_W]
    """
    x_offset, y_offset = tile_offset
    tile_h, tile_w = tile_mask.shape
    global_h, global_w = global_shape
    
    # 創建全局 mask
    global_mask = np.zeros((global_h, global_w), dtype=tile_mask.dtype)
    
    # 計算有效範圍（避免越界）
    y1 = max(0, y_offset)
    y2 = min(global_h, y_offset + tile_h)
    x1 = max(0, x_offset)
    x2 = min(global_w, x_offset + tile_w)
    
    # 計算對應的 tile 範圍
    tile_y1 = y1 - y_offset
    tile_y2 = tile_y1 + (y2 - y1)
    tile_x1 = x1 - x_offset
    tile_x2 = tile_x1 + (x2 - x1)
    
    # 複製 mask
    global_mask[y1:y2, x1:x2] = tile_mask[tile_y1:tile_y2, tile_x1:tile_x2]
    
    return global_mask


if __name__ == "__main__":
    # 簡單測試
    print("Testing merge_utils...")
    
    # 測試 IoU 計算
    mask1 = np.zeros((100, 100), dtype=bool)
    mask1[20:50, 20:50] = True
    
    mask2 = np.zeros((100, 100), dtype=bool)
    mask2[30:60, 30:60] = True
    
    iou = compute_mask_iou(mask1, mask2)
    print(f"Mask IoU: {iou:.3f}")
    
    # 測試 bbox IoU
    bbox1 = [20, 20, 30, 30]
    bbox2 = [30, 30, 30, 30]
    bbox_iou = compute_bbox_iou(bbox1, bbox2)
    print(f"BBox IoU: {bbox_iou:.3f}")
    
    # 測試 overlap 區域生成
    print(f"\n測試 overlap 區域生成:")
    regions = generate_overlap_regions(n_cols=4, n_rows=3, tile_size=640, stride=540)
    print(f"  生成 {len(regions)} 個 overlap 區域")
    print(f"  水平 overlap: {sum(1 for r in regions if r['type'] == 'horizontal')}")
    print(f"  垂直 overlap: {sum(1 for r in regions if r['type'] == 'vertical')}")
    
    print("\n✓ merge_utils 測試完成")