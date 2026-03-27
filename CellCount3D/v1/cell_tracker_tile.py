import cv2
import numpy as np
import json
import os
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import random
from tqdm import tqdm
from PIL import Image
from rfdetr import RFDETRSegPreview
from pycocotools import mask as mask_utils


def calculate_laplacian_variance(image_patch):
    """計算 Laplacian Variance"""
    if image_patch.size == 0:
        return 0.0
    
    if len(image_patch.shape) == 3:
        gray = cv2.cvtColor(image_patch, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_patch
    
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    return float(variance)


def calculate_tenengrad(image_patch):
    """計算 Tenengrad Score"""
    if image_patch.size == 0:
        return 0.0
    
    if len(image_patch.shape) == 3:
        gray = cv2.cvtColor(image_patch, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_patch
    
    # Sobel 梯度
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    
    # 梯度幅值
    gradient_magnitude = np.sqrt(gx**2 + gy**2)
    
    # Tenengrad: 平方和的平均值
    tenengrad = np.mean(gradient_magnitude**2)
    return float(tenengrad)


def calculate_focus_scores(image_patch):
    """
    計算兩種對焦分數
    
    Args:
        image_patch: 圖片區域 numpy array
    
    Returns:
        dict: {'laplacian': float, 'tenengrad': float}
    """
    if image_patch.size == 0:
        return {'laplacian': 0.0, 'tenengrad': 0.0}
    
    laplacian_score = calculate_laplacian_variance(image_patch)
    tenengrad_score = calculate_tenengrad(image_patch)
    
    return {
        'laplacian': laplacian_score,
        'tenengrad': tenengrad_score
    }


def mask_to_rle(mask):
    """
    將 binary mask 轉換為 COCO RLE (Run-Length Encoding) 格式
    使用 pycocotools 的壓縮 bytes 字串格式
    
    Args:
        mask: [H, W] binary numpy array
        
    Returns:
        dict: {
            'size': [H, W],
            'counts': str (compressed bytes string, base64-like)
        }
    """
    if mask is None:
        return None
    
    # 確保是 2D mask
    if mask.ndim != 2:
        mask = np.squeeze(mask)
        if mask.ndim != 2:
            return None
    
    # 確保是 uint8 類型（pycocotools 要求）
    mask = mask.astype(np.uint8)
    
    # 使用 pycocotools 編碼（Fortran order）
    # pycocotools 使用 column-major (Fortran) order
    rle = mask_utils.encode(np.asfortranarray(mask))
    
    # rle['counts'] 是 bytes，需要轉換為 str 以便 JSON 序列化
    rle['counts'] = rle['counts'].decode('utf-8')
    
    return rle


def rle_to_mask(rle):
    """
    將 COCO RLE 格式還原為 binary mask
    
    Args:
        rle: dict with 'size' and 'counts' (COCO format)
        
    Returns:
        numpy array: [H, W] binary mask
    """
    if rle is None:
        return None
    
    # 將 str 轉回 bytes（如果需要）
    if isinstance(rle['counts'], str):
        rle_copy = {
            'size': rle['size'],
            'counts': rle['counts'].encode('utf-8')
        }
    else:
        rle_copy = rle
    
    # 使用 pycocotools 解碼
    mask = mask_utils.decode(rle_copy)
    
    return mask


def filter_mask_by_bbox(mask, bbox, padding=0):
    """
    過濾 bbox 外的 mask 雜訊（只保留 bbox 內的 mask）
    
    Args:
        mask: [H, W] binary numpy array
        bbox: [x, y, w, h] 格式的 bounding box
        padding: bbox 的 padding（可選，用於稍微擴大範圍）
        
    Returns:
        numpy array: 過濾後的 [H, W] binary mask
    """
    if mask is None or bbox is None:
        return mask
    
    # 確保是 2D mask
    if mask.ndim != 2:
        mask = np.squeeze(mask)
        if mask.ndim != 2:
            return mask
    
    h, w = mask.shape
    x, y, box_w, box_h = bbox
    
    # 轉換為整數並加入 padding
    x1 = max(0, int(x) - padding)
    y1 = max(0, int(y) - padding)
    x2 = min(w, int(x + box_w) + padding)
    y2 = min(h, int(y + box_h) + padding)
    
    # 建立過濾後的 mask
    filtered_mask = np.zeros_like(mask)
    filtered_mask[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
    
    return filtered_mask


class CellTracker:
    """基於 Mask 的細胞追蹤器（整合 RF-DETR Instance Segmentation）"""
    
    # 類常數：軌跡顏色 palette
    TRACK_COLORS = [
        [1.0, 0.0, 0.0, 1.0],  # 紅
        [0.0, 1.0, 0.0, 1.0],  # 綠
        [0.0, 0.0, 1.0, 1.0],  # 藍
        [1.0, 1.0, 0.0, 1.0],  # 黃
        [1.0, 0.0, 1.0, 1.0],  # 品紅
        [0.0, 1.0, 1.0, 1.0],  # 青
        [1.0, 0.5, 0.0, 1.0],  # 橙
        [0.5, 0.0, 1.0, 1.0],  # 紫
        [0.0, 0.5, 1.0, 1.0],  # 天藍
        [1.0, 0.0, 0.5, 1.0],  # 粉紅
    ]
    
    def __init__(self, image_dir, model_path, conf_threshold=0.2):
        """
        初始化追蹤器
        
        Args:
            image_dir: 圖片資料夾路徑（有序列性的圖片）
            model_path: RF-DETR 模型權重路徑
            conf_threshold: 信心度閾值
        """
        self.image_dir = Path(image_dir)
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        
        # 載入圖片列表
        self.image_files = self._load_image_files()
        print(f"找到 {len(self.image_files)} 張圖片")
        
        # 載入模型
        print(f"載入模型: {model_path}")
        self.model = RFDETRSegPreview(pretrain_weights=str(model_path))
        self.model.optimize_for_inference()
        print("模型載入完成並已優化")
        
        # 追蹤相關
        self.tracks = []
        self.matching_records = []
        self.images = []  # 儲存已載入的圖片（用於 flow 計算和可視化）
        
    def _load_image_files(self):
        """載入並排序圖片檔案"""
        image_files = sorted(
            list(self.image_dir.glob("*.png")) + 
            list(self.image_dir.glob("*.jpg")) + 
            list(self.image_dir.glob("*.jpeg"))
        )
        
        if not image_files:
            raise ValueError(f"在 {self.image_dir} 中找不到圖片")
        
        return image_files
    
    def _extract_mask_properties(self, mask, debug=False):
        """
        從 binary mask 提取屬性
        
        Args:
            mask: [H, W] binary numpy array
            
        Returns:
            dict: {
                'center': (cx, cy),
                'area': float,
                'size': (equiv_diameter, equiv_diameter),
                'mask': mask
            }
        """
        # 驗證 mask 格式
        if mask.ndim != 2:
            if debug:
                print(f"警告: mask 維度異常 {mask.shape}, 嘗試 squeeze")
            mask = np.squeeze(mask)
            if mask.ndim != 2:
                print(f"錯誤: 無法將 mask 轉為 2D, shape={mask.shape}")
                return None
        
        # 找到 mask 的像素座標
        coords = np.argwhere(mask)
        
        if len(coords) == 0:
            return None
        
        # 計算質心
        cy = coords[:, 0].mean()
        cx = coords[:, 1].mean()
        
        # 計算面積
        area = len(coords)
        
        # 計算等效直徑（假設為圓形）
        equiv_diameter = 2 * np.sqrt(area / np.pi)
        
        # 注意：bbox 將在 detect_objects_in_frame 中使用模型提供的值
        return {
            'center': (float(cx), float(cy)),
            'area': float(area),
            'size': (float(equiv_diameter), float(equiv_diameter)),
            'mask': mask
        }
    
    def compute_mask_iou(self, mask1, mask2):
        """計算兩個 mask 的 IoU"""
        intersection = np.logical_and(mask1, mask2).sum()
        union = np.logical_or(mask1, mask2).sum()
        
        if union == 0:
            return 0.0
        
        return float(intersection / union)
    
    def detect_objects_in_frame(self, frame_id, debug_output=False):
        """
        使用 RF-DETR 檢測一幀中的物件
        
        Args:
            frame_id: 幀編號
            debug_output: 是否輸出除錯資訊
            
        Returns:
            list of dict: 每個檢測包含 center, area, size, mask, bbox
        """
        img_file = self.image_files[frame_id]
        
        # 使用 PIL 讀取（與 rfdetr_seg.py 一致）
        image = Image.open(str(img_file))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 同時轉為 grayscale 用於 flow 計算
        img_gray = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            img_gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        self.images.append(img_gray)
        
        # 模型推論
        detections = self.model.predict(image, threshold=self.conf_threshold)
        
        if detections is None or len(detections) == 0:
            return []
        
        # 除錯輸出
        if debug_output:
            print(f"\n=== Frame {frame_id} 檢測結果 ===")
            print(f"檢測到 {len(detections)} 個物件")
            print(f"Mask shape: {detections.mask.shape}")
            print(f"Confidence: {detections.confidence[:5]}...")
        
        # 轉換為我們的格式
        detected_objects = []
        for i in range(len(detections)):
            mask = detections.mask[i]  # [H, W] binary array
            
            # 取得 bbox
            model_bbox = detections.xyxy[i]  # [x1, y1, x2, y2]
            bbox_xywh = [
                float(model_bbox[0]),
                float(model_bbox[1]),
                float(model_bbox[2] - model_bbox[0]),
                float(model_bbox[3] - model_bbox[1])
            ]
            
            # 【重要】過濾 bbox 外的 mask 雜訊
            mask = filter_mask_by_bbox(mask, bbox_xywh, padding=0)
            
            # 驗證 mask
            if debug_output and i < 3:
                print(f"\n物件 {i}:")
                print(f"  Mask shape: {mask.shape}")
                print(f"  Mask dtype: {mask.dtype}")
                print(f"  True pixels (過濾後): {mask.sum()}")
                print(f"  Confidence: {detections.confidence[i]:.3f}")
            
            properties = self._extract_mask_properties(mask, debug=debug_output and i < 3)
            
            if properties is not None:
                # 使用已計算的 bbox
                properties['bbox'] = bbox_xywh
                
                # 加入額外資訊
                properties['confidence'] = float(detections.confidence[i])
                properties['class_id'] = int(detections.class_id[i])
                properties['detection_idx'] = i
                
                # 計算對焦分數（使用 bbox 裁切圖片）
                img_array = np.array(image)  # 將 PIL Image 轉為 numpy array
                x, y, w, h = bbox_xywh
                x1, y1 = int(x), int(y)
                x2, y2 = int(x + w), int(y + h)
                
                # 確保不超出圖片範圍
                img_h, img_w = img_array.shape[:2]
                x1 = max(0, min(x1, img_w))
                y1 = max(0, min(y1, img_h))
                x2 = max(0, min(x2, img_w))
                y2 = max(0, min(y2, img_h))
                
                # 裁切物件區域
                object_patch = img_array[y1:y2, x1:x2]
                
                # 計算對焦分數
                focus_scores = calculate_focus_scores(object_patch)
                properties['focus_laplacian'] = focus_scores['laplacian']
                properties['focus_tenengrad'] = focus_scores['tenengrad']
                
                if debug_output and i < 3:
                    print(f"  Center: ({properties['center'][0]:.1f}, {properties['center'][1]:.1f})")
                    print(f"  Area: {properties['area']:.0f} pixels")
                    print(f"  BBox (from model): {properties['bbox']}")
                    print(f"  Focus - Laplacian: {properties['focus_laplacian']:.2f}, Tenengrad: {properties['focus_tenengrad']:.2f}")
                
                detected_objects.append(properties)
        
        return detected_objects
    
    class Track:
        """單個軌跡（基於 Mask）"""
        def __init__(self, track_id, frame_id, detection):
            self.track_id = track_id
            self.trajectory = [(frame_id, detection)]
            self.last_frame = frame_id
            self.missing_count = 0
            self.terminated = False
            self.color = None
            
        def add_detection(self, frame_id, detection):
            """添加檢測"""
            self.trajectory.append((frame_id, detection))
            self.last_frame = frame_id
            self.missing_count = 0
        
        def add_missing(self, frame_id):
            """記錄遺失"""
            self.trajectory.append((frame_id, None))
            self.last_frame = frame_id
            self.missing_count += 1
        
        def get_avg_velocity(self, n=3):
            """計算平均速度"""
            real_dets = [(f, d) for f, d in self.trajectory if d is not None]
            
            if len(real_dets) < 2:
                return (0, 0)
            
            recent = real_dets[-min(n+1, len(real_dets)):]
            
            velocities = []
            for i in range(1, len(recent)):
                (f1, d1), (f2, d2) = recent[i-1], recent[i]
                dt = f2 - f1
                if dt > 0:
                    vx = (d2['center'][0] - d1['center'][0]) / dt
                    vy = (d2['center'][1] - d1['center'][1]) / dt
                    velocities.append((vx, vy))
            
            if not velocities:
                return (0, 0)
            
            avg_vx = sum(v[0] for v in velocities) / len(velocities)
            avg_vy = sum(v[1] for v in velocities) / len(velocities)
            return (avg_vx, avg_vy)
        
        def get_avg_size(self):
            """計算平均大小"""
            real_dets = [d for _, d in self.trajectory if d is not None]
            
            if not real_dets:
                return (0, 0)
            
            avg_w = sum(d['size'][0] for d in real_dets) / len(real_dets)
            avg_h = sum(d['size'][1] for d in real_dets) / len(real_dets)
            return (avg_w, avg_h)
        
        def predict_position(self, target_frame):
            """預測位置"""
            real_dets = [(f, d) for f, d in self.trajectory if d is not None]
            
            if not real_dets:
                return None
            
            last_frame, last_det = real_dets[-1]
            dt = target_frame - last_frame
            
            avg_vx, avg_vy = self.get_avg_velocity()
            
            pred_x = last_det['center'][0] + avg_vx * dt
            pred_y = last_det['center'][1] + avg_vy * dt
            
            return (pred_x, pred_y)
        
        def get_last_detection(self):
            """獲取最後一個真實檢測"""
            for frame, det in reversed(self.trajectory):
                if det is not None:
                    return det
            return None
    
    def compute_matching_score(self, track, detection, frame_id, flow=None):
        """
        計算匹配分數
        
        Returns:
            total_score: 總分
            score_breakdown: 各項得分明細
        """
        score_breakdown = {
            'track_id': track.track_id,
            'detection_center': detection['center'],
            'frame_id': frame_id
        }
        
        total_score = 0
        
        # === 1. 位置分數（40%）===
        pred_pos = track.predict_position(frame_id)
        det_pos = detection['center']
        
        if pred_pos is None:
            score_breakdown['position_score'] = -100
            score_breakdown['position_distance'] = float('inf')
            return -100, score_breakdown
        
        dist = np.sqrt((pred_pos[0] - det_pos[0])**2 + (pred_pos[1] - det_pos[1])**2)
        score_breakdown['position_distance'] = float(dist)
        
        if dist < 20:
            position_score = 40
        elif dist < 40:
            position_score = 30
        elif dist < 60:
            position_score = 20
        else:
            position_score = -20
        
        score_breakdown['position_score'] = position_score
        total_score += position_score
        
        # === 2. 速度一致性（30%）===
        track_velocity = track.get_avg_velocity()
        last_det = track.get_last_detection()
        
        real_detections = [d for _, d in track.trajectory if d is not None]
        
        if len(real_detections) < 2:
            score_breakdown['velocity_score'] = 0
            score_breakdown['velocity_diff'] = None
            score_breakdown['velocity_note'] = 'new_track_skip'
        elif last_det:
            last_frame = track.last_frame
            dt = frame_id - last_frame
            
            if dt > 0:
                observed_vx = (det_pos[0] - last_det['center'][0]) / dt
                observed_vy = (det_pos[1] - last_det['center'][1]) / dt
                
                v_diff = np.sqrt((observed_vx - track_velocity[0])**2 + 
                               (observed_vy - track_velocity[1])**2)
                
                score_breakdown['velocity_diff'] = float(v_diff)
                score_breakdown['track_velocity'] = [float(track_velocity[0]), float(track_velocity[1])]
                score_breakdown['observed_velocity'] = [float(observed_vx), float(observed_vy)]
                
                if v_diff < 5:
                    velocity_score = 30
                elif v_diff < 10:
                    velocity_score = 25
                elif v_diff < 15:
                    velocity_score = 10
                else:
                    velocity_score = -10
                
                score_breakdown['velocity_score'] = velocity_score
                total_score += velocity_score
            else:
                score_breakdown['velocity_score'] = 0
        else:
            score_breakdown['velocity_score'] = 0
        
        # === 3. Flow 一致性（20%）===
        if flow is not None and last_det:
            last_center = last_det['center']
            
            global_fx = float(np.mean(flow[:, :, 0]))
            global_fy = float(np.mean(flow[:, :, 1]))
            
            expected_pos = (last_center[0] + global_fx, last_center[1] + global_fy)
            
            flow_dist = np.sqrt((expected_pos[0] - det_pos[0])**2 + 
                              (expected_pos[1] - det_pos[1])**2)
            
            score_breakdown['flow_distance'] = float(flow_dist)
            score_breakdown['flow_vector'] = [global_fx, global_fy]
            score_breakdown['flow_type'] = 'global_average'
            
            if flow_dist < 15:
                flow_score = 20
            elif flow_dist < 30:
                flow_score = 10
            else:
                flow_score = -10
            
            score_breakdown['flow_score'] = flow_score
            total_score += flow_score
        else:
            score_breakdown['flow_score'] = 0
        
        # === 4. 大小一致性（10%）===
        avg_size = track.get_avg_size()
        det_size = detection['size']
        
        size_diff = abs(avg_size[0] - det_size[0]) + abs(avg_size[1] - det_size[1])
        score_breakdown['size_diff'] = float(size_diff)
        score_breakdown['avg_size'] = [float(avg_size[0]), float(avg_size[1])]
        score_breakdown['det_size'] = [float(det_size[0]), float(det_size[1])]
        
        if size_diff < 5:
            size_score = 10
        elif size_diff < 10:
            size_score = 5
        else:
            size_score = -5
        
        score_breakdown['size_score'] = size_score
        total_score += size_score
        
        score_breakdown['total_score'] = total_score
        
        return total_score, score_breakdown
    
    def track_all_frames(self, 
                        matching_threshold=20,
                        max_missing_frames=5,
                        search_radius=60,
                        debug_frames=None):
        """
        對所有幀執行追蹤
        
        Parameters:
            matching_threshold: 匹配分數閾值
            max_missing_frames: 最大遺失幀數
            search_radius: 搜尋半徑
            debug_frames: 需要除錯輸出的幀列表
        """
        next_track_id = 0
        
        print("\n" + "="*60)
        print("開始追蹤...")
        print("="*60)
        print(f"參數設定：")
        print(f"  匹配閾值: {matching_threshold}")
        print(f"  最大遺失幀數: {max_missing_frames}")
        print(f"  搜尋半徑: {search_radius}")
        print(f"  信心度閾值: {self.conf_threshold}")
        if debug_frames:
            print(f"  除錯幀: {debug_frames}")
        print()
        
        for frame_id in tqdm(range(len(self.image_files)), desc="追蹤進度"):
            debug_this_frame = debug_frames is not None and frame_id in debug_frames
            
            # 檢測當前幀
            current_dets = self.detect_objects_in_frame(frame_id, debug_output=debug_this_frame)
            
            # 第一幀：初始化所有軌跡
            if frame_id == 0:
                # 記錄第一幀的資訊
                frame_matching_records = {
                    'frame_id': frame_id + 1,
                    'num_detections': len(current_dets),
                    'num_active_tracks': 0,  # 第一幀還沒有活躍軌跡
                    'candidates': [],
                    'note': 'first_frame_initialization'
                }
                self.matching_records.append(frame_matching_records)
                
                # 初始化軌跡
                for det in current_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
                print(f"\nFrame {frame_id}: 初始化 {len(current_dets)} 條軌跡")
                continue
            
            # 計算光流
            prev_img = self.images[frame_id - 1]
            curr_img = self.images[frame_id]
            
            flow = cv2.calcOpticalFlowFarneback(
                prev_img, curr_img, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            # 獲取活躍軌跡
            active_tracks = [t for t in self.tracks if not t.terminated]
            
            if not active_tracks:
                # 記錄沒有活躍軌跡的 frame
                frame_matching_records = {
                    'frame_id': frame_id + 1,
                    'num_detections': len(current_dets),
                    'num_active_tracks': 0,
                    'candidates': [],
                    'note': 'no_active_tracks_creating_new'
                }
                self.matching_records.append(frame_matching_records)
                
                # 創建新軌跡
                for det in current_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
                continue
            
            # === 匹配階段（即使沒有偵測也要記錄）===
            frame_matching_records = {
                'frame_id': frame_id + 1,
                'num_detections': len(current_dets),
                'num_active_tracks': len(active_tracks),
                'candidates': []
            }
            
            if not current_dets:
                # 沒有偵測結果，所有軌跡標記為 missing
                for track in active_tracks:
                    frame_matching_records['candidates'].append({
                        'track_id': track.track_id,
                        'predicted_position': None,
                        'candidates': [],
                        'note': 'no_detections_in_frame'
                    })
                    track.add_missing(frame_id)
                    if track.missing_count > max_missing_frames:
                        track.terminated = True
                
                # 記錄這個沒有偵測的 frame
                self.matching_records.append(frame_matching_records)
                continue
            
            # 為每個軌跡找候選
            for track in active_tracks:
                pred_pos = track.predict_position(frame_id)
                
                if pred_pos is None:
                    frame_matching_records['candidates'].append({
                        'track_id': track.track_id,
                        'predicted_position': None,
                        'candidates': [],
                        'note': 'cannot_predict_position'
                    })
                    continue
                
                candidates = []
                for det_idx, det in enumerate(current_dets):
                    det_pos = det['center']
                    dist = np.sqrt((pred_pos[0] - det_pos[0])**2 + 
                                 (pred_pos[1] - det_pos[1])**2)
                    
                    if dist < search_radius:
                        score, breakdown = self.compute_matching_score(
                            track, det, frame_id, flow
                        )
                        
                        candidates.append({
                            'detection_idx': det_idx,
                            'score': score,
                            'breakdown': breakdown
                        })
                
                frame_matching_records['candidates'].append({
                    'track_id': track.track_id,
                    'predicted_position': [float(pred_pos[0]), float(pred_pos[1])],
                    'candidates': candidates
                })
            
            self.matching_records.append(frame_matching_records)
            
            # === 匈牙利匹配 ===
            num_tracks = len(active_tracks)
            num_dets = len(current_dets)
            
            cost_matrix = np.full((num_tracks, num_dets), 1000.0)
            
            for i, track in enumerate(active_tracks):
                for j, det in enumerate(current_dets):
                    score, _ = self.compute_matching_score(track, det, frame_id, flow)
                    cost_matrix[i, j] = -score
            
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            
            matched_tracks = set()
            matched_dets = set()
            
            for i, j in zip(row_ind, col_ind):
                if -cost_matrix[i, j] > matching_threshold:
                    active_tracks[i].add_detection(frame_id, current_dets[j])
                    matched_tracks.add(i)
                    matched_dets.add(j)
            
            # 未匹配的軌跡記錄遺失
            for i, track in enumerate(active_tracks):
                if i not in matched_tracks:
                    track.add_missing(frame_id)
                    if track.missing_count > max_missing_frames:
                        track.terminated = True
            
            # 未匹配的檢測創建新軌跡
            for j, det in enumerate(current_dets):
                if j not in matched_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
            
            if frame_id % 10 == 0 or debug_this_frame:
                print(f"\nFrame {frame_id}: "
                      f"檢測={len(current_dets)}, "
                      f"活躍軌跡={num_tracks}, "
                      f"匹配={len(matched_tracks)}, "
                      f"新軌跡={len(current_dets) - len(matched_dets)}, "
                      f"遺失={num_tracks - len(matched_tracks)}")
        
        print(f"\n追蹤完成！總軌跡數: {len(self.tracks)}")
        
        # 輸出統計
        print("\n" + "="*60)
        print("檢測統計摘要")
        print("="*60)
        
        total_detections = 0
        frames_with_zero_detections = []
        
        for record in self.matching_records:
            frame_id = record['frame_id']
            num_dets = record['num_detections']
            total_detections += num_dets
            
            if num_dets == 0:
                frames_with_zero_detections.append(frame_id)
        
        print(f"總幀數: {len(self.matching_records)}")
        print(f"總檢測數: {total_detections}")
        print(f"平均每幀檢測: {total_detections / len(self.matching_records):.1f}")
        
        if frames_with_zero_detections:
            print(f"\n⚠️ 沒有檢測的幀數: {len(frames_with_zero_detections)}")
            if len(frames_with_zero_detections) <= 20:
                print(f"   幀編號: {frames_with_zero_detections}")
            else:
                print(f"   前 20 個: {frames_with_zero_detections[:20]}")
        
        print("="*60)
    
    def assign_colors(self):
        """為每條軌跡分配隨機顏色"""
        random.seed(42)
        
        for track in self.tracks:
            hue = random.randint(0, 179)
            color = cv2.cvtColor(
                np.uint8([[[hue, 255, 255]]]), 
                cv2.COLOR_HSV2BGR
            )[0][0]
            track.color = tuple(int(c) for c in color)
    
    def save_trajectory_visualization(self, output_dir='./trajectory_frames', padding=50):
        """儲存軌跡可視化圖片"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"\n生成軌跡可視化...")
        
        # 分配顏色
        self.assign_colors()
        
        for frame_id in tqdm(range(len(self.images)), desc="生成視覺化"):
            img = self.images[frame_id].copy()
            h, w = img.shape[:2]
            
            # 創建帶 padding 的畫布
            padded_h = h + padding * 2
            padded_w = w + padding * 2
            padded_img = np.zeros((padded_h, padded_w, 3), dtype=np.uint8)
            padded_img.fill(50)
            
            # 將灰度圖轉為彩色並放入 padding 區域
            img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            padded_img[padding:padding+h, padding:padding+w] = img_color
            
            # 創建半透明覆蓋層
            overlay = padded_img.copy()
            
            # 繪製所有軌跡
            for track in self.tracks:
                if len(track.trajectory) == 0:
                    continue
                
                # 檢查物件是否在當前幀存在
                current_frame_exists = False
                for traj_frame, det in track.trajectory:
                    if traj_frame == frame_id and det is not None:
                        current_frame_exists = True
                        break
                
                # 物件不在當前幀 → 跳過
                if not current_frame_exists:
                    continue
                
                color = track.color
                
                # 繪製軌跡點和連線（歷史部分）
                for i in range(len(track.trajectory)):
                    traj_frame, det = track.trajectory[i]
                    
                    if traj_frame > frame_id or det is None:
                        continue
                    
                    cx, cy = det['center']
                    px = int(cx) + padding
                    py = int(cy) + padding
                    
                    # 繪製軌跡點
                    cv2.circle(overlay, (px, py), 3, color, -1)
                    
                    # 繪製連線
                    if i > 0:
                        prev_frame, prev_det = track.trajectory[i-1]
                        if prev_det is not None and prev_frame <= frame_id:
                            prev_cx, prev_cy = prev_det['center']
                            prev_px = int(prev_cx) + padding
                            prev_py = int(prev_cy) + padding
                            cv2.line(overlay, (prev_px, prev_py), (px, py), color, 2)
                
                # 繪製當前幀的物件
                for traj_frame, det in track.trajectory:
                    if traj_frame == frame_id and det is not None:
                        cx, cy = det['center']
                        px = int(cx) + padding
                        py = int(cy) + padding
                        
                        # 繪製 bbox
                        bbox = det['bbox']
                        x, y, w, h = bbox
                        x1 = int(x) + padding
                        y1 = int(y) + padding
                        x2 = int(x + w) + padding
                        y2 = int(y + h) + padding
                        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                        
                        # 繪製中心點
                        cv2.circle(overlay, (px, py), 5, color, -1)
                        cv2.circle(overlay, (px, py), 6, (255, 255, 255), 1)
                        
                        # 繪製 ID
                        cv2.putText(overlay, f"{track.track_id}", 
                                  (px + 10, py - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # 混合
            alpha = 0.7
            result = cv2.addWeighted(overlay, alpha, padded_img, 1 - alpha, 0)
            
            # 儲存
            output_file = output_path / f'frame_{frame_id:04d}.png'
            cv2.imwrite(str(output_file), result)
        
        print(f"✓ 軌跡可視化已儲存: {output_path}")
    
    def save_matching_records(self, output_file='./matching_records.json'):
        """儲存匹配記錄（包含詳細的分數計算）"""
        print(f"\n儲存匹配記錄...")
        
        def convert_to_serializable(obj):
            """遞迴轉換對象為 JSON 可序列化類型"""
            if isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {key: convert_to_serializable(value) for key, value in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(convert_to_serializable(item) for item in obj)
            else:
                return obj
        
        serializable_records = convert_to_serializable(self.matching_records)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_records, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 匹配記錄已儲存: {output_file}")
        
        # 生成可讀摘要
        summary_file = str(output_file).replace('.json', '_summary.txt')
        
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("匹配記錄摘要\n")
            f.write("=" * 80 + "\n\n")
            
            for frame_record in self.matching_records:
                frame_id = frame_record['frame_id']
                f.write(f"\n{'='*80}\n")
                f.write(f"Frame {frame_id}\n")
                f.write(f"{'='*80}\n")
                
                for track_record in frame_record['candidates']:
                    track_id = track_record['track_id']
                    pred_pos = track_record['predicted_position']
                    
                    # 處理 predicted_position 為 None 的情況
                    if pred_pos is None:
                        f.write(f"\n--- Track {track_id} (預測位置: N/A) ---\n")
                    else:
                        f.write(f"\n--- Track {track_id} (預測位置: {pred_pos[0]:.1f}, {pred_pos[1]:.1f}) ---\n")
                    
                    if not track_record['candidates']:
                        f.write("  沒有候選\n")
                        continue
                    
                    sorted_candidates = sorted(track_record['candidates'], 
                                             key=lambda x: x['score'], 
                                             reverse=True)
                    
                    for rank, candidate in enumerate(sorted_candidates, 1):
                        f.write(f"\n  候選 #{rank} (總分: {candidate['score']:.1f}):\n")
                        
                        breakdown = candidate['breakdown']
                        det_center = breakdown['detection_center']
                        
                        f.write(f"    檢測位置: ({det_center[0]:.1f}, {det_center[1]:.1f})\n")
                        f.write(f"    位置分數: {breakdown.get('position_score', 0):>6.1f}  "
                               f"(距離: {breakdown.get('position_distance', 0):.1f} px)\n")
                        
                        # 速度分數（velocity_diff 可能是 None）
                        velocity_diff = breakdown.get('velocity_diff')
                        velocity_diff_str = f"{velocity_diff:.1f}" if velocity_diff is not None else "N/A"
                        f.write(f"    速度分數: {breakdown.get('velocity_score', 0):>6.1f}  "
                               f"(差異: {velocity_diff_str})\n")
                        
                        # Flow 分數（flow_distance 可能是 None）
                        flow_distance = breakdown.get('flow_distance')
                        flow_distance_str = f"{flow_distance:.1f} px" if flow_distance is not None else "N/A"
                        f.write(f"    Flow分數: {breakdown.get('flow_score', 0):>6.1f}  "
                               f"(距離: {flow_distance_str})\n")
                        
                        f.write(f"    大小分數: {breakdown.get('size_score', 0):>6.1f}  "
                               f"(差異: {breakdown.get('size_diff', 0):.1f})\n")
        
        print(f"✓ 可讀摘要已儲存: {summary_file}")
    
    def save_trajectory_data(self, output_file='./trajectory_data.json'):
        """儲存完整的軌跡數據（供 3D 可視化使用，包含 RLE 編碼的 mask）"""
        print(f"\n儲存軌跡數據...")
        
        trajectory_data = {
            'metadata': {
                'total_frames': len(self.image_files),
                'total_tracks': len(self.tracks),
                'image_dir': str(self.image_dir),
                'model_path': str(self.model_path),
                'conf_threshold': self.conf_threshold,
                'focus_thresholds': {
                    'laplacian': 10.0,
                    'tenengrad': 8000.0
                },
                'image_files': [str(f) for f in self.image_files]
            },
            'tracks': []
        }
        
        # 統計 mask 儲存情況
        total_detections = 0
        masks_saved = 0
        
        for track in tqdm(self.tracks, desc="處理軌跡"):
            track_data = {
                'track_id': track.track_id,
                'frames': []
            }
            
            for frame_id, det in track.trajectory:
                frame_entry = {
                    'frame_id': frame_id,
                    'has_detection': det is not None
                }
                
                if det is not None:
                    total_detections += 1
                    
                    # 基本資訊
                    frame_entry.update({
                        'center': det['center'],
                        'area': det['area'],
                        'size': det['size'],
                        'bbox': det['bbox'],
                        'confidence': det.get('confidence', 0.0),
                        'class_id': det.get('class_id', 0),
                        'focus_laplacian': det.get('focus_laplacian', 0.0),
                        'focus_tenengrad': det.get('focus_tenengrad', 0.0)
                    })
                    
                    # 加入 RLE 編碼的 mask
                    if 'mask' in det and det['mask'] is not None:
                        mask_rle = mask_to_rle(det['mask'])
                        if mask_rle is not None:
                            frame_entry['mask_rle'] = mask_rle
                            masks_saved += 1
                
                track_data['frames'].append(frame_entry)
            
            trajectory_data['tracks'].append(track_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(trajectory_data, f, indent=2, ensure_ascii=False)
        
        file_size_mb = os.path.getsize(output_file) / 1024 / 1024
        
        print(f"✓ 軌跡數據已儲存: {output_file}")
        print(f"  檔案大小: {file_size_mb:.2f} MB")
        print(f"  總偵測數: {total_detections}")
        print(f"  已儲存 mask: {masks_saved} ({masks_saved/total_detections*100:.1f}%)")
        
        # 估算壓縮率
        if masks_saved > 0:
            avg_mask_size = (file_size_mb * 1024 * 1024 - 1000) / masks_saved  # 粗估，扣除 metadata
            print(f"  平均每個 mask: {avg_mask_size:.0f} bytes (RLE 編碼)")

        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(trajectory_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 軌跡數據已儲存: {output_file}")
        print(f"  檔案大小: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='細胞追蹤系統（RF-DETR）')
    parser.add_argument('--image_dir', type=str, required=True,
                       help='圖片資料夾路徑')
    parser.add_argument('--model_path', type=str, required=True,
                       help='RF-DETR 模型權重路徑')
    parser.add_argument('--output_dir', type=str, default='./tracking_output',
                       help='輸出資料夾')
    parser.add_argument('--conf_threshold', type=float, default=0.2,
                       help='信心度閾值')
    parser.add_argument('--matching_threshold', type=float, default=20,
                       help='匹配分數閾值')
    parser.add_argument('--max_missing_frames', type=int, default=5,
                       help='最大遺失幀數')
    parser.add_argument('--search_radius', type=float, default=60,
                       help='搜尋半徑')
    parser.add_argument('--padding', type=int, default=0,
                       help='視覺化圖片的 padding')
    parser.add_argument('--debug_frames', type=str, default=None,
                       help='需要除錯的幀編號，用逗號分隔，例如 "0,1,2"')
    parser.add_argument('--skip_2d_viz', action='store_true',
                       help='跳過 2D 軌跡可視化（加快處理速度）')
    
    args = parser.parse_args()
    
    # 解析除錯幀
    debug_frames = None
    if args.debug_frames:
        debug_frames = [int(x.strip()) for x in args.debug_frames.split(',')]
    
    # 創建輸出目錄
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*60)
    print("細胞追蹤系統")
    print("="*60)
    
    # 初始化追蹤器
    tracker = CellTracker(
        image_dir=args.image_dir,
        model_path=args.model_path,
        conf_threshold=args.conf_threshold
    )
    
    # 執行追蹤
    tracker.track_all_frames(
        matching_threshold=args.matching_threshold,
        max_missing_frames=args.max_missing_frames,
        search_radius=args.search_radius,
        debug_frames=debug_frames
    )
    
    # 2D 可視化（可選）
    if not args.skip_2d_viz:
        frames_dir = output_dir / 'trajectory_frames_pycoco'
        tracker.save_trajectory_visualization(
            output_dir=frames_dir,
            padding=args.padding
        )
    else:
        print("\n⏩ 跳過 2D 可視化")
    
    # 儲存結果
    tracker.save_matching_records(output_dir / 'matching_records.json')
    tracker.save_trajectory_data(output_dir / 'trajectory_data.json')
    
    print("\n" + "="*60)
    print("✓ 追蹤完成！")
    print("="*60)
    print(f"輸出目錄: {output_dir}")
    print(f"軌跡數據: {output_dir / 'trajectory_data.json'}")
    print(f"\n下一步: 使用 cell_visualizer_3d.py 進行 3D 可視化")
    print(f"  python cell_visualizer_3d.py --trajectory {output_dir / 'trajectory_data.json'}")
    print("="*60)


if __name__ == "__main__":
    main()

# 使用範例:
# python cell_tracker_tile.py --image_dir "C:\Users\shirley.xie\tools\segmentation\test_dataset" --model_path segmentation_model.pth --output_dir ./tracking_output 