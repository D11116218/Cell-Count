"""
細胞追蹤系統  - 全局分數排序的貪心匹配算法

核心改進：
1. 全局分數排序：所有 (track, detection, score) 配對按分數降序排序
2. 貪心匹配：從最高分開始依次匹配，確保最佳配對優先
3. 多重閾值：總分、距離分數、外觀分數都必須通過閾值
4. 搜尋半徑限制：只考慮在搜尋半徑內的候選

匹配流程：
1. 光流預測：計算全圖光流，為每個 track 預測下一位置
2. 候選過濾：距離 + 分數 + 單項閾值多重過濾
3. 全局排序：所有有效配對按分數排序
4. 貪心匹配：最高分優先，已匹配的跳過
"""


import cv2
import numpy as np
import json
import os
from pathlib import Path
import random
from tqdm import tqdm
from PIL import Image
from rfdetr import RFDETRSegPreview
from pycocotools import mask as mask_utils

# PyTorch 相關
import torch
import torchvision.transforms as transforms


def mask_to_rle(mask):
    """將 binary mask 轉換為 RLE 格式"""
    try:
        if mask is None or mask.size == 0:
            return None
        
        mask_fortran = np.asfortranarray(mask.astype(np.uint8))
        rle = mask_utils.encode(mask_fortran)
        
        # 將 bytes 轉為 str
        if isinstance(rle['counts'], bytes):
            rle['counts'] = rle['counts'].decode('utf-8')
        
        return rle
    except Exception as e:
        print(f"警告: mask 轉 RLE 失敗: {e}")
        return None


def calculate_focus_scores(image_patch):
    """計算對焦分數"""
    if len(image_patch.shape) == 3:
        gray = cv2.cvtColor(image_patch, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_patch
    
    # Laplacian
    try:
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        focus_laplacian = float(laplacian.var())
    except:
        focus_laplacian = 0.0
    
    # Tenengrad
    try:
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(gx**2 + gy**2)
        focus_tenengrad = float(np.sum(gradient_magnitude**2))
    except:
        focus_tenengrad = 0.0
    
    return {
        'laplacian': focus_laplacian,
        'tenengrad': focus_tenengrad
    }


class EmbeddingExtractor:
    """使用 Fine-tuned 模型提取細胞特徵"""
    
    def __init__(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"初始化 EmbeddingExtractor，使用設備: {device}")
        self.device = device
        
        # 嘗試載入 fine-tuned 模型
        try:
            from fine_tune.finetuned_embedding import create_finetuned_extractor
            self.extractor = create_finetuned_extractor(
                model_path='embedding_model_256.pth',
                embedding_dim=256,
                device=device
            )
            print("✓ 使用 Fine-tuned EfficientNet 模型")
            self.is_finetuned = True
        except Exception as e:
            print(f"警告: 無法載入 fine-tuned 模型: {e}")
            print("  使用原始 ImageNet 模型")
            import torchvision.models as models
            model = models.efficientnet_b0(weights='IMAGENET1K_V1')
            self.model = torch.nn.Sequential(*list(model.children())[:-1])
            self.model = self.model.to(device)
            self.model.eval()
            self.is_finetuned = False
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        print("EmbeddingExtractor 初始化完成！")
    
    def extract_batch_embeddings(self, image: np.ndarray, detections: list) -> list:
        """批次提取 embeddings"""
        if len(detections) == 0:
            return []
        
        if self.is_finetuned:
            # 使用 fine-tuned extractor
            return self.extractor.extract_batch_embeddings(image, detections)
        
        # 使用原始模型
        batch_images = []
        
        for det in detections:
            mask = det['mask']
            bbox = det['bbox']
            
            x, y, w, h = [int(v) for v in bbox]
            h_img, w_img = image.shape[:2]
            
            # 確保 bbox 在圖片範圍內
            x1 = max(0, x)
            y1 = max(0, y)
            x2 = min(w_img, x + w)
            y2 = min(h_img, y + h)
            
            # 檢查有效性
            if x2 <= x1 or y2 <= y1:
                # 無效 bbox，使用空白圖片
                roi_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
                roi_pil = Image.fromarray(roi_rgb)
                input_tensor = self.transform(roi_pil)
                batch_images.append(input_tensor)
                continue
            
            # 提取 ROI - 只用 bbox，不應用 mask（與訓練時一致）
            roi = image[y1:y2, x1:x2]
            
            # 轉 RGB（不使用 mask）
            if len(roi.shape) == 2:
                roi_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
            else:
                roi_rgb = roi
            
            roi_pil = Image.fromarray(roi_rgb)
            input_tensor = self.transform(roi_pil)
            batch_images.append(input_tensor)
        
        batch_tensor = torch.stack(batch_images).to(self.device)
        
        with torch.no_grad():
            embeddings = self.model(batch_tensor)
        
        embeddings = embeddings.squeeze().cpu().numpy()
        
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)
        
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        
        return [emb for emb in embeddings]


class CellTrackerJV:
    """基於 Jonker-Volgenant 算法的細胞追蹤器（小圖專用）"""
    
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
            image_dir: 圖片資料夾路徑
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
        print(f"載入 RF-DETR 模型: {model_path}")
        self.model = RFDETRSegPreview(pretrain_weights=str(model_path))
        self.model.optimize_for_inference()
        print("RF-DETR 模型載入完成並已優化")
        
        # 初始化 Embedding Extractor
        print("\n初始化 Embedding Extractor...")
        self.embedding_extractor = EmbeddingExtractor()
        
        # 追蹤相關
        self.tracks = []
        self.matching_records = []
        self.images = []
        
        # 匹配詳細記錄（用於可視化）
        self.frame_matching_details = {}  # {frame_id: {track_id: matching_info}}
        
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
    
    def _extract_mask_properties(self, mask, bbox):
        """從 binary mask 提取屬性（使用 bbox 中心）"""
        if mask.ndim != 2:
            mask = np.squeeze(mask)
            if mask.ndim != 2:
                return None
        
        coords = np.argwhere(mask)
        
        if len(coords) == 0:
            return None
        
        # 計算面積
        area = len(coords)
        
        # 使用 bbox 幾何中心
        x, y, w, h = bbox
        cx = x + w / 2.0
        cy = y + h / 2.0
        
        return {
            'bbox': bbox,
            'center': (float(cx), float(cy)),
            'area': float(area),
            'size': (float(w), float(h)),
            'mask': mask
        }
    
    def detect_objects_in_frame(self, frame_id, debug_output=False):
        """使用 RF-DETR 檢測一幀中的物件，並批次計算 embeddings"""
        img_file = self.image_files[frame_id]
        
        # 使用 PIL 讀取
        image = Image.open(str(img_file))
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # 同時轉為 grayscale
        img_gray = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            img_gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        self.images.append(img_gray)
        
        # 模型推論
        detections = self.model.predict(image, threshold=self.conf_threshold)
        
        if detections is None or len(detections) == 0:
            return []
        
        if debug_output:
            print(f"\n=== Frame {frame_id} 檢測結果 ===")
            print(f"檢測到 {len(detections)} 個物件")
        
        # 轉換為我們的格式
        detected_objects = []
        for i in range(len(detections)):
            mask = detections.mask[i]
            
            model_bbox = detections.xyxy[i]
            bbox_xywh = [
                float(model_bbox[0]),
                float(model_bbox[1]),
                float(model_bbox[2] - model_bbox[0]),
                float(model_bbox[3] - model_bbox[1])
            ]
            
            properties = self._extract_mask_properties(mask, bbox_xywh)
            
            if properties is not None:
                properties['confidence'] = float(detections.confidence[i])
                properties['class_id'] = int(detections.class_id[i])
                properties['detection_idx'] = i
                
                # 計算對焦分數
                img_array = np.array(image)
                x, y, w, h = bbox_xywh
                x1, y1 = int(x), int(y)
                x2, y2 = int(x + w), int(y + h)
                
                img_h, img_w = img_array.shape[:2]
                x1 = max(0, min(x1, img_w))
                y1 = max(0, min(y1, img_h))
                x2 = max(0, min(x2, img_w))
                y2 = max(0, min(y2, img_h))
                
                object_patch = img_array[y1:y2, x1:x2]
                
                focus_scores = calculate_focus_scores(object_patch)
                properties['focus_laplacian'] = focus_scores['laplacian']
                properties['focus_tenengrad'] = focus_scores['tenengrad']
                
                detected_objects.append(properties)
        
        # 批次計算所有 detection 的 embeddings
        if len(detected_objects) > 0:
            embeddings = self.embedding_extractor.extract_batch_embeddings(
                img_gray, detected_objects
            )
            
            for det, emb in zip(detected_objects, embeddings):
                det['embedding'] = emb
        
        return detected_objects
    
    class Track:
        """單個軌跡"""
        def __init__(self, track_id, frame_id, detection):
            self.track_id = track_id
            self.trajectory = [(frame_id, detection)]
            self.last_frame = frame_id
            self.missing_count = 0
            self.terminated = False
            self.color = None
            
        def add_detection(self, frame_id, detection):
            self.trajectory.append((frame_id, detection))
            self.last_frame = frame_id
            self.missing_count = 0
        
        def add_missing(self, frame_id):
            self.trajectory.append((frame_id, None))
            self.last_frame = frame_id
            self.missing_count += 1
        
        def get_movement_average(self):
            """計算移動平均距離"""
            real_dets = [(f, d) for f, d in self.trajectory if d is not None]
            
            if len(real_dets) < 2:
                return None
            
            distances = []
            for i in range(1, len(real_dets)):
                (f1, d1), (f2, d2) = real_dets[i-1], real_dets[i]
                dist = np.sqrt(
                    (d2['center'][0] - d1['center'][0])**2 + 
                    (d2['center'][1] - d1['center'][1])**2
                )
                distances.append(dist)
            
            if not distances:
                return None
            
            return np.mean(distances)
        
        def predict_next_position(self, local_flow, stationary_threshold=10):
            """預測下一個位置（使用局部光流）"""
            real_dets = [(f, d) for f, d in self.trajectory if d is not None]
            
            if not real_dets:
                return None
            
            last_frame, last_det = real_dets[-1]
            last_pos = last_det['center']
            
            avg_movement = self.get_movement_average()
            
            # 如果移動平均為 None（<2個點）或 > stationary_threshold
            if avg_movement is None or avg_movement > stationary_threshold:
                # 預測位置 = 當前位置 + 局部光流
                pred_x = last_pos[0] + local_flow[0]
                pred_y = last_pos[1] + local_flow[1]
                return [pred_x, pred_y]
            else:
                # 預測位置 = 當前位置（靜止）
                return list(last_pos)
        
        def get_last_real_detection(self):
            """獲取最後一個真實檢測"""
            for frame, det in reversed(self.trajectory):
                if det is not None:
                    return det
            return None
    
    def extract_bbox_flow_mean(self, full_flow, bbox):
        """從全圖光流中提取 bbox 區域的平均光流"""
        x, y, w, h = [int(v) for v in bbox]
        h_img, w_img = full_flow.shape[:2]
        
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(w_img, x + w)
        y2 = min(h_img, y + h)
        
        if x2 <= x1 or y2 <= y1:
            return [0.0, 0.0]
        
        bbox_flow = full_flow[y1:y2, x1:x2]
        
        mean_flow_x = float(np.mean(bbox_flow[:, :, 0]))
        mean_flow_y = float(np.mean(bbox_flow[:, :, 1]))
        
        return [mean_flow_x, mean_flow_y]
    
    def compute_matching_score(self, track, detection, predicted_pos):
        """
        計算匹配分數
        
        Args:
            track: Track 對象
            detection: 檢測字典
            predicted_pos: 預測位置 [x, y]
            
        Returns:
            total_score: 總分（0-100）
            score_breakdown: 分數詳細信息字典
        """
        score_breakdown = {
            'track_id': track.track_id,
            'detection_center': detection['center']
        }
        
        last_det = track.get_last_real_detection()
        if last_det is None:
            score_breakdown['total_score'] = 0
            return 0, score_breakdown
        
        # === 1. 距離分數（權重 40%）===
        distance_to_pred = np.sqrt(
            (detection['center'][0] - predicted_pos[0])**2 + 
            (detection['center'][1] - predicted_pos[1])**2
        )
        
        # 距離分數：平方衰減
        max_distance = 80
        power = 1.5
        x = min(distance_to_pred / max_distance, 1.0)
        distance_score = 100 * (1 - x)**power
        
        score_breakdown['distance_score'] = distance_score
        score_breakdown['distance_px'] = float(distance_to_pred)
        
        # === 2. 外觀分數（權重 60%）===
        # Embedding 相似度（80%）
        if 'embedding' in last_det and 'embedding' in detection:
            emb_sim = np.dot(last_det['embedding'], detection['embedding'])
            emb_sim = (emb_sim + 1) / 2 * 100
        else:
            emb_sim = 50
        
        # Area 相似度（20%）
        last_area = last_det.get('area', 0)
        det_area = detection.get('area', 0)
        if last_area > 0 and det_area > 0:
            area_ratio = min(det_area, last_area) / max(det_area, last_area)
            area_sim = area_ratio * 100
        else:
            area_sim = 0
        
        appearance_score = 0.8 * emb_sim + 0.2 * area_sim
        
        score_breakdown['appearance_score'] = appearance_score
        score_breakdown['embedding_similarity'] = emb_sim
        score_breakdown['area_similarity'] = area_sim
        
        # === 3. 總分 ===
        total_score = 0.4 * distance_score + 0.6 * appearance_score
        score_breakdown['total_score'] = total_score
        
        return total_score, score_breakdown
    
    
    def track_all_frames(self, 
                        match_score_threshold=50,
                        min_distance_score=45,
                        min_appearance_score=50,
                        max_missing_frames=5,
                        search_radius=80,
                        stationary_threshold=10,
                        debug_frames=None,
                        focus_filter_method=None,
                        focus_threshold=None):
        """
        對所有幀執行追蹤（使用貪心匹配算法）
        
        Args:
            match_score_threshold: 總分最低閾值（預設 50）
            min_distance_score: 距離分數最低閾值（預設 45）
            min_appearance_score: 外觀分數最低閾值（預設 50）
            max_missing_frames: 最大遺失幀數
            search_radius: 搜尋半徑
            stationary_threshold: 靜止閾值
            debug_frames: 要顯示調試資訊的幀
            focus_filter_method: 對焦過濾方法
            focus_threshold: 對焦過濾閾值
        """
        next_track_id = 0
        
        print("\n" + "="*60)
        print("開始追蹤（貪心匹配算法 - Detection 優先）...")
        print("="*60)
        print(f"參數設定：")
        print(f"  總分閾值: {match_score_threshold}")
        print(f"  距離分數閾值: {min_distance_score}")
        print(f"  外觀分數閾值: {min_appearance_score}")
        print(f"  最大遺失幀數: {max_missing_frames}")
        print(f"  搜尋半徑: {search_radius} pixel")
        print(f"  靜止閾值: {stationary_threshold} pixel")
        print(f"  信心度閾值: {self.conf_threshold}")
        if focus_filter_method:
            print(f"  對焦過濾: {focus_filter_method} >= {focus_threshold}")
        if debug_frames:
            print(f"  除錯幀: {debug_frames}")
        print()
        
        for frame_id in tqdm(range(len(self.image_files)), desc="追蹤進度"):
            debug_this_frame = debug_frames is not None and frame_id in debug_frames
            
            # 檢測當前幀（包含批次計算 embeddings）
            current_dets = self.detect_objects_in_frame(frame_id, debug_output=debug_this_frame)
            
            # 對焦過濾
            if focus_filter_method and focus_threshold is not None:
                original_count = len(current_dets)
                filtered_dets = []
                
                for det in current_dets:
                    focus_score = det.get(focus_filter_method, 0.0)
                    if focus_score >= focus_threshold:
                        filtered_dets.append(det)
                
                if debug_this_frame or (original_count - len(filtered_dets)) > 0:
                    filtered_count = original_count - len(filtered_dets)
                    if filtered_count > 0:
                        print(f"Frame {frame_id}: 過濾掉 {filtered_count} 個對焦分數低的 detection")
                
                current_dets = filtered_dets
            
            if debug_this_frame:
                print(f"\nFrame {frame_id}: 檢測到 {len(current_dets)} 個物件")
            
            # 第一幀：初始化所有軌跡
            if frame_id == 0:
                for det in current_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
                
                if debug_this_frame:
                    print(f"初始化 {len(current_dets)} 條軌跡")
                continue
            
            # === 關鍵優化：只計算一次全圖光流 ===
            prev_img = self.images[frame_id - 1]
            curr_img = self.images[frame_id]
            
            full_flow = cv2.calcOpticalFlowFarneback(
                prev_img, curr_img, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            # 獲取活躍軌跡
            active_tracks = [t for t in self.tracks if not t.terminated]
            
            if not active_tracks:
                for det in current_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
                continue
            
            if not current_dets:
                for track in active_tracks:
                    track.add_missing(frame_id)
                    if track.missing_count > max_missing_frames:
                        track.terminated = True
                continue
            
            # === 單階段 Hungarian 匹配（與 realtime 版本一致）===
            
            if debug_this_frame:
                print(f"  活躍軌跡: {len(active_tracks)}")
                print(f"  檢測數: {len(current_dets)}")
            
            # 構建成本矩陣
            n_tracks = len(active_tracks)
            n_dets = len(current_dets)
            # 使用極大值作為預設成本，確保超出 search_radius 的配對不會被匹配
            cost_matrix = np.full((n_tracks, n_dets), 1e9, dtype=np.float64)
            
            # 計算所有軌跡對所有檢測的成本 + 記錄候選資訊
            if frame_id not in self.frame_matching_details:
                self.frame_matching_details[frame_id] = {}
            
            track_idx = 0  # 手動管理索引
            for track in active_tracks:
                last_det = track.get_last_real_detection()
                if last_det is None:
                    track_idx += 1  # 即使跳過也要累加索引
                    continue
                
                local_flow = self.extract_bbox_flow_mean(full_flow, last_det['bbox'])
                pred_pos = track.predict_next_position(local_flow, stationary_threshold)
                
                if pred_pos is None:
                    track_idx += 1  # 即使跳過也要累加索引
                    continue
                
                # 獲取最後一幀的 frame_id
                last_frame_id = None
                for f_id, det in reversed(track.trajectory):
                    if det is not None:
                        last_frame_id = f_id
                        break
                
                # 收集候選資訊
                candidates = []
                
                for det_idx, det in enumerate(current_dets):
                    # 計算與上一次位置的距離
                    dx = det['center'][0] - last_det['center'][0]
                    dy = det['center'][1] - last_det['center'][1]
                    distance = np.sqrt(dx**2 + dy**2)
                    
                    # 搜尋半徑過濾
                    if distance > search_radius:
                        continue
                    
                    # 計算匹配分數
                    score, breakdown = self.compute_matching_score(
                        track, det, pred_pos
                    )
                    
                    # 多重閾值檢查：總分 + 距離分數 + 外觀分數
                    distance_score = breakdown['distance_score']
                    appearance_score = breakdown['appearance_score']
                    
                    if (score >= match_score_threshold and 
                        distance_score >= min_distance_score and 
                        appearance_score >= min_appearance_score):
                        
                        cost_matrix[track_idx, det_idx] = 100 - score
                        
                        candidates.append({
                            'detection_idx': det.get('detection_idx', det_idx),
                            'list_idx': det_idx,
                            'position': list(det['center']),
                            'distance_score': distance_score,
                            'appearance_score': appearance_score,
                            'total_score': score,
                            'distance_px': breakdown['distance_px'],
                            'embedding_similarity': breakdown['embedding_similarity'],
                            'area_similarity': breakdown['area_similarity']
                        })
                    else:
                        cost_matrix[track_idx, det_idx] = 1e9
                
                # 記錄匹配資訊
                self.frame_matching_details[frame_id][track.track_id] = {
                    'frame_id': frame_id,
                    'track_id': track.track_id,
                    'last_frame_id': last_frame_id,
                    'last_position': list(last_det['center']),
                    'predicted_position': list(pred_pos),
                    'movement_average_distance': track.get_movement_average(),
                    'local_flow': list(local_flow),
                    'search_radius': search_radius,
                    'candidates': candidates,
                    'matched_idx': None,
                    'match_score': None
                }
                
                track_idx += 1
            
            # === 全局分數排序的貪心匹配算法 ===
            
            if debug_this_frame:
                print(f"\n=== 全局分數排序的貪心匹配算法 ===")
                print(f"閾值設定: 總分>={match_score_threshold}, 距離>={min_distance_score}, 外觀>={min_appearance_score}")
            
            matched_tracks = set()
            matched_dets = set()
            
            # 收集所有候選配對 (track_idx, det_idx, score, cost)
            all_candidates = []
            
            for track_idx in range(len(active_tracks)):
                for det_idx in range(len(current_dets)):
                    cost = cost_matrix[track_idx, det_idx]
                    
                    # 跳過無效配對
                    if cost >= 1e8:
                        continue
                    
                    score = 100 - cost
                    
                    # 已經通過了所有閾值檢查
                    all_candidates.append((track_idx, det_idx, score, cost))
            
            # 按分數降序排序（最高分優先）
            all_candidates.sort(key=lambda x: x[2], reverse=True)
            
            if debug_this_frame:
                print(f"找到 {len(all_candidates)} 個有效配對")
                print(f"\n前 30 個最高分配對：")
                for i, (track_idx, det_idx, score, _) in enumerate(all_candidates[:30]):
                    track_id = active_tracks[track_idx].track_id
                    det_original_id = current_dets[det_idx].get('detection_idx', det_idx)
                    print(f"  [{i+1}] Track {track_id} ↔ Det {det_idx} (detection_idx={det_original_id}), Score={score:.1f}")
            
            # 貪心匹配：按分數從高到低依次匹配
            match_count = 0
            for track_idx, det_idx, score, cost in all_candidates:
                # 如果 track 或 detection 已被匹配，跳過
                if track_idx in matched_tracks or det_idx in matched_dets:
                    continue
                
                # 匹配成功
                track = active_tracks[track_idx]
                det = current_dets[det_idx]
                
                track.add_detection(frame_id, det)
                matched_tracks.add(track_idx)
                matched_dets.add(det_idx)
                match_count += 1
                
                # 更新匹配記錄
                if track.track_id in self.frame_matching_details[frame_id]:
                    matched_det_obj = current_dets[det_idx]
                    self.frame_matching_details[frame_id][track.track_id]['matched_idx'] = matched_det_obj.get('detection_idx', det_idx)
                    self.frame_matching_details[frame_id][track.track_id]['matched_list_idx'] = det_idx
                    self.frame_matching_details[frame_id][track.track_id]['match_score'] = score
                
                if debug_this_frame and match_count <= 30:
                    det_original_id = current_dets[det_idx].get('detection_idx', det_idx)
                    print(f"  ✓ [{match_count}] Track {track.track_id} ← Det {det_idx} (detection_idx={det_original_id}), Score={score:.1f}")
            
            if debug_this_frame:
                print(f"\n  總匹配數: {len(matched_tracks)}/{len(active_tracks)}")
            
            # 步驟 4: 處理未匹配的軌跡
            for i, track in enumerate(active_tracks):
                if i not in matched_tracks:
                    track.add_missing(frame_id)
                    if track.missing_count > max_missing_frames:
                        track.terminated = True
            
            # 步驟 5: 未匹配檢測創建新軌跡
            for det_idx, det in enumerate(current_dets):
                if det_idx not in matched_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
            
            if frame_id % 10 == 0 or debug_this_frame:
                print(f"\nFrame {frame_id}: "
                      f"檢測={len(current_dets)}, "
                      f"活躍軌跡={len(active_tracks)}, "
                      f"總匹配={len(matched_tracks)}, "
                      f"新軌跡={len(current_dets) - len(matched_dets)}, "
                      f"遺失={len(active_tracks) - len(matched_tracks)}")
        
        print(f"\n追蹤完成！總軌跡數: {len(self.tracks)}")
    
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
        output_path.mkdir(exist_ok=True, parents=True)
        
        print(f"\n生成軌跡可視化...")
        
        self.assign_colors()
        
        for frame_id in tqdm(range(len(self.images)), desc="生成視覺化"):
            img = self.images[frame_id].copy()
            h, w = img.shape[:2]
            
            padded_h = h + padding * 2
            padded_w = w + padding * 2
            padded_img = np.zeros((padded_h, padded_w, 3), dtype=np.uint8)
            padded_img.fill(50)
            
            img_color = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            padded_img[padding:padding+h, padding:padding+w] = img_color
            
            overlay = padded_img.copy()
            
            # 繪製所有軌跡
            for track in self.tracks:
                if len(track.trajectory) == 0:
                    continue
                
                current_frame_exists = False
                for traj_frame, det in track.trajectory:
                    if traj_frame == frame_id and det is not None:
                        current_frame_exists = True
                        break
                
                if not current_frame_exists:
                    continue
                
                color = track.color
                
                # 繪製軌跡點和連線
                for i in range(len(track.trajectory)):
                    traj_frame, det = track.trajectory[i]
                    
                    if traj_frame > frame_id or det is None:
                        continue
                    
                    cx, cy = det['center']
                    px = int(cx) + padding
                    py = int(cy) + padding
                    
                    cv2.circle(overlay, (px, py), 3, color, -1)
                    
                    if i > 0:
                        prev_frame, prev_det = track.trajectory[i-1]
                        if prev_det is not None and prev_frame <= frame_id:
                            prev_cx, prev_cy = prev_det['center']
                            prev_px = int(prev_cx) + padding
                            prev_py = int(prev_cy) + padding
                            cv2.line(overlay, (prev_px, prev_py), (px, py), color, 2)
                
                # 繪製當前幀的 mask 和標籤
                for traj_frame, det in track.trajectory:
                    if traj_frame == frame_id and det is not None:
                        mask = det['mask']
                        mask_colored = np.zeros((h, w, 3), dtype=np.uint8)
                        mask_colored[mask > 0] = color
                        overlay[padding:padding+h, padding:padding+w][mask > 0] = \
                            cv2.addWeighted(
                                overlay[padding:padding+h, padding:padding+w][mask > 0],
                                0.7,
                                mask_colored[mask > 0],
                                0.3,
                                0
                            )
                        
                        cx, cy = det['center']
                        px = int(cx) + padding
                        py = int(cy) + padding
                        cv2.putText(overlay, f"T{track.track_id}", 
                                  (px - 15, py - 10),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
            result = cv2.addWeighted(padded_img, 0.7, overlay, 0.3, 0)
            
            cv2.putText(result, f"Frame {frame_id}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            
            output_file = output_path / f"frame_{frame_id:04d}.png"
            cv2.imwrite(str(output_file), result)
        
        print(f"✓ 可視化完成，儲存於: {output_path}")
    

    def save_matching_records(self, output_file='./matching_records.json'):
        """儲存匹配記錄到 JSON（用於可視化）"""
        print(f"\n儲存匹配記錄...")
        
        # 轉換為可序列化的格式
        serializable_records = {}
        
        for frame_id, tracks_data in self.frame_matching_details.items():
            serializable_records[str(frame_id)] = {}
            
            for track_id, matching_info in tracks_data.items():
                candidates_data = []
                for cand in matching_info['candidates']:
                    candidates_data.append({
                        'detection_idx': int(cand['detection_idx']),
                        'position': [float(x) for x in cand['position']],
                        'distance_score': float(cand['distance_score']),
                        'appearance_score': float(cand['appearance_score']),
                        'total_score': float(cand['total_score']),
                        'distance_px': float(cand['distance_px']),
                        'embedding_similarity': float(cand['embedding_similarity']),
                        'area_similarity': float(cand['area_similarity'])
                    })
                
                serializable_records[str(frame_id)][str(track_id)] = {
                    'frame_id': int(frame_id),
                    'track_id': int(track_id),
                    'last_frame_id': int(matching_info['last_frame_id']) if matching_info['last_frame_id'] else None,
                    'last_position': [float(x) for x in matching_info['last_position']],
                    'predicted_position': [float(x) for x in matching_info['predicted_position']],
                    'movement_average_distance': float(matching_info['movement_average_distance']) if matching_info.get('movement_average_distance') else None,
                    'local_flow': [float(x) for x in matching_info['local_flow']],
                    'search_radius': float(matching_info['search_radius']),
                    'candidates': candidates_data,
                    'matched_idx': int(matching_info['matched_idx']) if matching_info.get('matched_idx') is not None else None,
                    'match_score': float(matching_info['match_score']) if matching_info.get('match_score') else None
                }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_records, f, indent=2, ensure_ascii=False)
        
        file_size_mb = os.path.getsize(output_file) / 1024 / 1024
        print(f"✓ 匹配記錄已儲存: {output_file}")
        print(f"  檔案大小: {file_size_mb:.2f} MB")
        print(f"  記錄的幀數: {len(serializable_records)}")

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
                'matching_algorithm': 'Hungarian (scipy)',
                'image_files': [str(f) for f in self.image_files]
            },
            'tracks': []
        }
        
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


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='細胞追蹤系統 （全局分數排序的貪心匹配算法）'
    )
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./tracking_output_v3')
    parser.add_argument('--conf_threshold', type=float, default=0.4)
    parser.add_argument('--match_score_threshold', type=float, default=62,
                       help='總分最低閾值（預設 62）')
    parser.add_argument('--min_distance_score', type=float, default=45,
                       help='距離分數最低閾值（預設 45）')
    parser.add_argument('--min_appearance_score', type=float, default=50,
                       help='外觀分數最低閾值（預設 50）')
    parser.add_argument('--max_missing_frames', type=int, default=3)
    parser.add_argument('--search_radius', type=float, default=80)
    parser.add_argument('--stationary_threshold', type=float, default=4)
    parser.add_argument('--padding', type=int, default=0)
    parser.add_argument('--debug_frames', type=str, default=None)
    parser.add_argument('--skip_2d_viz', action='store_true')
    parser.add_argument('--focus_filter_method', type=str, default=None,
                       choices=['focus_laplacian', 'focus_tenengrad'])
    parser.add_argument('--focus_threshold', type=float, default=None)
    
    args = parser.parse_args()
    
    # 驗證對焦過濾參數
    if (args.focus_filter_method is not None) != (args.focus_threshold is not None):
        parser.error("--focus_filter_method 和 --focus_threshold 必須同時指定或都不指定")
    
    # 解析除錯幀
    debug_frames = None
    if args.debug_frames:
        debug_frames = [int(x.strip()) for x in args.debug_frames.split(',')]
    
    # 創建輸出目錄
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*60)
    print("細胞追蹤系統 （全局分數排序的貪心匹配算法）")
    print("="*60)
    
    # 顯示對焦過濾設定
    if args.focus_filter_method:
        print(f"\n⚙️  對焦過濾設定:")
        print(f"   方法: {args.focus_filter_method}")
        print(f"   閾值: {args.focus_threshold}")
    
    # 初始化追蹤器
    tracker = CellTrackerJV(
        image_dir=args.image_dir,
        model_path=args.model_path,
        conf_threshold=args.conf_threshold
    )
    
    # 執行追蹤
    tracker.track_all_frames(
        match_score_threshold=args.match_score_threshold,
        min_distance_score=args.min_distance_score,
        min_appearance_score=args.min_appearance_score,
        max_missing_frames=args.max_missing_frames,
        search_radius=args.search_radius,
        stationary_threshold=args.stationary_threshold,
        debug_frames=debug_frames,
        focus_filter_method=args.focus_filter_method,
        focus_threshold=args.focus_threshold
    )
    
    # 2D 可視化（可選）
    if not args.skip_2d_viz:
        frames_dir = output_dir / 'trajectory_frames'
        tracker.save_trajectory_visualization(
            output_dir=frames_dir,
            padding=args.padding
        )
    else:
        print("\n⏩ 跳過 2D 可視化")
    
    # 儲存結果
    tracker.save_trajectory_data(output_dir / 'trajectory_data.json')
    
    # 儲存匹配記錄（用於可視化）
    tracker.save_matching_records(output_dir / 'matching_records.json')
    
    print("\n" + "="*60)
    print("✓ 追蹤完成！")
    print("="*60)
    print(f"輸出目錄: {output_dir}")
    print(f"軌跡數據: {output_dir / 'trajectory_data.json'}")
    print("="*60)


if __name__ == "__main__":
    main()
    
# python cell_tracker_similarity_crop_v2.py --image_dir "cropped_images_A00000CET22025BRM2025BRC00TJ2025BU1002014" --model_path segmentation_model.pth  --output_dir ./tracking_output