"""
細胞追蹤系統  - 大圖版本（全局分數排序的貪心匹配算法）

核心特性：
1. Tiled Inference：大圖切小圖進行檢測
2. 智能去重：overlap 區域的重複檢測自動合併
3. 全局分數排序：所有 (track, detection, score) 配對按分數降序排序
4. 貪心匹配：從最高分開始依次匹配，確保最佳配對優先
5. 多重閾值：總分、距離分數、外觀分數都必須通過閾值
6. Embedding 特徵：使用 Fine-tuned EfficientNet 提取細胞特徵

處理流程：
1. 大圖切割：將大圖切成多個 tile
2. 並行檢測：每個 tile 獨立進行物件檢測
3. 結果合併：將各 tile 的檢測結果映射回大圖座標
4. 去重處理：overlap 區域的重複檢測進行合併
5. 光流預測：計算全圖光流，為每個 track 預測下一位置
6. 特徵提取：為每個檢測提取 embedding 特徵
7. 候選過濾：距離 + 分數 + 單項閾值多重過濾
8. 全局排序：所有有效配對按分數排序
9. 貪心匹配：最高分優先，已匹配的跳過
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
import time

# PyTorch 相關
import torch
import torchvision.transforms as transforms

# Tiled Inference
from tiled_inference import TiledInference


def mask_to_rle(mask):
    """將 binary mask 轉為 RLE 格式"""
    if isinstance(mask, np.ndarray):
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        
        mask = np.asfortranarray(mask.astype(np.uint8))
        rle = mask_utils.encode(mask)
        
        if isinstance(rle['counts'], bytes):
            rle['counts'] = rle['counts'].decode('utf-8')
        
        return rle
    return None


def calculate_focus_scores(image_patch):
    """計算對焦分數"""
    if len(image_patch.shape) == 3:
        gray = cv2.cvtColor(image_patch, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_patch
    
    gray_f = gray.astype(np.float64)
    h, w = gray_f.shape

    # Laplacian
    try:
        laplacian = cv2.Laplacian(gray_f, cv2.CV_64F)
        focus_laplacian = float(laplacian.var())
    except:
        focus_laplacian = 0.0
    
    # Tenengrad
    try:
        gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(gx**2 + gy**2)
        focus_tenengrad = float(np.sum(gradient_magnitude**2))
    except:
        focus_tenengrad = 0.0

    # Center-Surround Contrast
    # 正值 = 中心亮於周圍 → 前焦特徵
    # 負值 = 中心暗於周圍 → 後焦特徵
    try:
        cy, cx = h // 2, w // 2
        # 中心半徑：至少 2px，最多 patch 短邊的 1/4
        r = max(2, min(h, w) // 4)

        # 中心區域均值
        y0, y1 = max(0, cy - r), min(h, cy + r)
        x0, x1 = max(0, cx - r), min(w, cx + r)
        center_mean = float(gray_f[y0:y1, x0:x1].mean())

        # Surround：整個 patch 均值扣除中心貢獻
        total_mean = float(gray_f.mean())
        total_px   = h * w
        center_px  = (y1 - y0) * (x1 - x0)
        surround_px = total_px - center_px
        if surround_px > 0:
            surround_mean = (total_mean * total_px - center_mean * center_px) / surround_px
        else:
            surround_mean = total_mean

        focus_center_surround = center_mean - surround_mean
    except:
        focus_center_surround = 0.0

    return {
        'laplacian':        focus_laplacian,
        'tenengrad':        focus_tenengrad,
        'center_surround':  focus_center_surround,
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
    
    def extract_batch_embeddings(self, image: np.ndarray, detections: list,
                                 mini_batch_size: int = 2056) -> list:
        """
        批次提取 embeddings

        Args:
            image: 當前幀圖片（numpy array）
            detections: 當幀所有 detection 列表
            mini_batch_size: 每次送入模型的 detection 數量（預設 64）
        """
        if len(detections) == 0:
            return []

        if self.is_finetuned:
            # fine-tuned extractor 也分 mini-batch 呼叫
            all_embeddings = []
            for i in range(0, len(detections), mini_batch_size):
                mini_batch = detections[i:i + mini_batch_size]
                embs = self.extractor.extract_batch_embeddings(image, mini_batch)
                all_embeddings.extend(embs)
                # 每個 mini-batch 後清理 GPU 快取
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            return all_embeddings

        # 使用原始模型（mini-batch 處理）
        all_embeddings = []

        for batch_start in range(0, len(detections), mini_batch_size):
            mini_dets = detections[batch_start:batch_start + mini_batch_size]
            batch_images = []

            for det in mini_dets:
                bbox = det['bbox']
                x, y, w, h = [int(v) for v in bbox]
                h_img, w_img = image.shape[:2]

                x1 = max(0, x)
                y1 = max(0, y)
                x2 = min(w_img, x + w)
                y2 = min(h_img, y + h)

                if x2 <= x1 or y2 <= y1:
                    roi_rgb = np.zeros((224, 224, 3), dtype=np.uint8)
                else:
                    roi = image[y1:y2, x1:x2]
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

            all_embeddings.extend(embeddings)

            # mini-batch 處理完立即釋放 GPU 記憶體
            del batch_tensor, embeddings
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return all_embeddings


class CellTrackerTiled:
    """細胞追蹤器 （整合 Tiled Inference + 全局分數排序貪心匹配）"""
    
    def __init__(self,
                 image_dir,
                 model_path,
                 conf_threshold=0.2,
                 crop_region=(160, 164, 2260, 1720),
                 tile_size=640,
                 overlap=100):
        """
        初始化追蹤器
        
        Args:
            image_dir: 圖片資料夾路徑
            model_path: RF-DETR 模型權重路徑
            conf_threshold: 信心度閾值
            crop_region: (x, y, w, h) 裁剪區域
            tile_size: Tile 大小
            overlap: Overlap 大小
        """
        self.image_dir = Path(image_dir)
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.crop_region = crop_region
        self.tile_size = tile_size
        self.overlap = overlap
        
        # 載入圖片列表
        self.image_files = self._load_image_files()
        print(f"找到 {len(self.image_files)} 張圖片")
        
        # 載入模型
        print(f"載入 RF-DETR 模型: {model_path}")
        self.model = RFDETRSegPreview(pretrain_weights=str(model_path))
        self.model.optimize_for_inference(batch_size=12)
        print("RF-DETR 模型載入完成並已優化")
        print(self.model.model_config.device)
        print("Current device index:", torch.cuda.current_device())
        print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))
        
        # 初始化 Tiled Inference
        self.tiled_inference = TiledInference(
            model=self.model,
            tile_size=tile_size,
            overlap=overlap,
            conf_threshold=conf_threshold
        )
        
        # 初始化 Embedding Extractor
        print("\n初始化 Embedding Extractor...")
        self.embedding_extractor = EmbeddingExtractor()
        
        # 追蹤相關
        self.tracks = []
        self.frame_detections = []
        self.images = []
        self.frame_matching_details = {}
    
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
    
    def detect_all_frames(self,
                         merge_method='overlap',
                         merge_iou_threshold=0.5,
                         merge_dist_threshold=30,
                         save_frame_json=False,
                         output_dir=None,
                         debug_frames=None):
        """
        對所有幀進行 tiled inference
        
        Args:
            merge_method: 合併方法 ('overlap', 'greedy', 'nms')
            merge_iou_threshold: IoU 閾值
            merge_dist_threshold: 距離閾值
            save_frame_json: 是否儲存每幀的 JSON
            output_dir: JSON 輸出目錄
            debug_frames: 需要除錯的幀列表
        """
        print("\n" + "="*60)
        print("開始 Tiled Inference...")
        print("="*60)
        print(f"參數設定：")
        print(f"  裁剪區域: {self.crop_region}")
        print(f"  Tile 大小: {self.tile_size}×{self.tile_size}")
        print(f"  Overlap: {self.overlap} pixels")
        print(f"  合併方法: {merge_method}")
        print(f"  IoU 閾值: {merge_iou_threshold}")
        print(f"  距離閾值: {merge_dist_threshold}")
        print()
        
        self.frame_detections = []
        start_time = time.time()
        
        for frame_id, img_file in enumerate(tqdm(self.image_files, desc="檢測進度")):
            debug_this_frame = debug_frames is not None and frame_id in debug_frames
            
            t0 = time.time()
            # Tiled inference
            detections = self.tiled_inference.process_single_image(
                image_path=str(img_file),
                crop_region=self.crop_region,
                merge_method=merge_method,
                merge_iou_threshold=merge_iou_threshold,
                merge_dist_threshold=merge_dist_threshold,
                debug=debug_this_frame
            )
            t_infer = time.time() - t0
            
            # 載入灰度圖
            img_gray = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            self.images.append(img_gray)
            
            # 為每個檢測添加 detection_idx
            for i, det in enumerate(detections):
                det['detection_idx'] = i

            # 計算每個 detection 的 focus 分數（從原圖 patch 裁切計算）
            for det in detections:
                bx, by, bw, bh = [int(v) for v in det['bbox']]
                h_img, w_img = img_gray.shape[:2]
                x1 = max(0, bx)
                y1 = max(0, by)
                x2 = min(w_img, bx + bw)
                y2 = min(h_img, by + bh)
                patch = img_gray[y1:y2, x1:x2]
                if patch.size > 0:
                    scores = calculate_focus_scores(patch)
                    det['focus_laplacian']        = scores['laplacian']
                    det['focus_tenengrad']         = scores['tenengrad']
                    det['focus_center_surround']   = scores['center_surround']
                else:
                    det['focus_laplacian']        = 0.0
                    det['focus_tenengrad']         = 0.0
                    det['focus_center_surround']   = 0.0

            # 批次提取 embeddings
            if len(detections) > 0:
                t1 = time.time()
                embeddings = self.embedding_extractor.extract_batch_embeddings(
                    img_gray, detections
                )
                t_embed = time.time() - t1
                
                for det, emb in zip(detections, embeddings):
                    det['embedding'] = emb
            
            print(f"幀{frame_id}: tiled={t_infer:.1f}s, embed={t_embed:.1f}s, dets={len(detections)}")
            # 儲存檢測結果
            self.frame_detections.append({
                'frame_id': frame_id,
                'image_file': str(img_file),
                'detections': detections
            })
            
            # 可選：儲存每幀的 JSON
            if save_frame_json and output_dir:
                json_dir = Path(output_dir) / 'frame_detections'
                json_dir.mkdir(exist_ok=True, parents=True)
                
                json_file = json_dir / f'frame_{frame_id:04d}.json'
                self.tiled_inference.save_detections(
                    detections=detections,
                    output_file=str(json_file),
                    image_path=str(img_file),
                    crop_region=self.crop_region,
                    save_masks=False
                )
        end_time = time.time()
        process_time = end_time - start_time
        print(f"\n✓ Tiled Inference 完成")
        print(f'process_time:{process_time}')
        print(f"  總幀數: {len(self.frame_detections)}")
        total_dets = sum(len(f['detections']) for f in self.frame_detections)
        print(f"  總檢測數: {total_dets}")
        print(f"  平均每幀: {total_dets / len(self.frame_detections):.1f}")
    
    # Track 類定義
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
        """提取 bbox 區域的平均光流"""
        x, y, w, h = bbox
        x1, y1 = int(x), int(y)
        x2, y2 = int(x + w), int(y + h)
        
        flow_h, flow_w = full_flow.shape[:2]
        x1 = max(0, min(x1, flow_w - 1))
        y1 = max(0, min(y1, flow_h - 1))
        x2 = max(x1 + 1, min(x2, flow_w))
        y2 = max(y1 + 1, min(y2, flow_h))
        
        bbox_flow = full_flow[y1:y2, x1:x2]
        
        if bbox_flow.size == 0:
            return [0.0, 0.0]
        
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
                        match_score_threshold=60,
                        min_distance_score=45,
                        min_appearance_score=50,
                        max_missing_frames=5,
                        search_radius=80,
                        stationary_threshold=10,
                        debug_frames=None):
        """
        對所有幀執行追蹤（使用全局分數排序的貪心匹配算法）
        
        Args:
            match_score_threshold: 總分最低閾值（預設 60）
            min_distance_score: 距離分數最低閾值（預設 45）
            min_appearance_score: 外觀分數最低閾值（預設 50）
            max_missing_frames: 最大遺失幀數
            search_radius: 搜尋半徑
            stationary_threshold: 靜止閾值
            debug_frames: 要顯示調試資訊的幀
        """
        if not self.frame_detections:
            raise ValueError("請先執行 detect_all_frames()")
        
        next_track_id = 0

        # active_tracks_set 維護當前活躍軌跡的 id，避免每幀掃描全部 self.tracks
        # terminated 時直接從 set 移除，新增時加入，取用時 O(1)
        active_tracks_set = {}   # {track_id: Track object}
        
        print("\n" + "="*60)
        print("開始追蹤（全局分數排序的貪心匹配算法）...")
        print("="*60)
        print(f"參數設定：")
        print(f"  總分閾值: {match_score_threshold}")
        print(f"  距離分數閾值: {min_distance_score}")
        print(f"  外觀分數閾值: {min_appearance_score}")
        print(f"  最大遺失幀數: {max_missing_frames}")
        print(f"  搜尋半徑: {search_radius} pixel")
        print(f"  靜止閾值: {stationary_threshold} pixel")
        if debug_frames:
            print(f"  除錯幀: {debug_frames}")
        print()
        
        for frame_data in tqdm(self.frame_detections, desc="追蹤進度"):
            frame_id = frame_data['frame_id']
            current_dets = frame_data['detections']
            
            debug_this_frame = debug_frames is not None and frame_id in debug_frames
            
            if debug_this_frame:
                print(f"\n{'='*60}")
                print(f"Frame {frame_id}")
                print(f"{'='*60}")
            
            # 第一幀：初始化所有軌跡
            if frame_id == 0:
                for det in current_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    active_tracks_set[next_track_id] = new_track
                    next_track_id += 1
                
                if debug_this_frame:
                    print(f"初始化 {len(current_dets)} 條軌跡")
                continue
            
            # 從 set 直接取活躍軌跡，不用掃描 self.tracks
            active_tracks = list(active_tracks_set.values())
            
            if debug_this_frame:
                print(f"活躍軌跡: {len(active_tracks)}")
                print(f"檢測數: {len(current_dets)}")
            
            # 沒有活躍軌跡：所有檢測創建新軌跡
            if not active_tracks:
                for det in current_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
                continue
            
            # 沒有檢測：所有活躍軌跡標記為遺失
            if not current_dets:
                for track in active_tracks:
                    track.add_missing(frame_id)
                    if track.missing_count > max_missing_frames:
                        track.terminated = True
                        active_tracks_set.pop(track.track_id, None)
                continue
            
            # 計算光流
            prev_img = self.images[frame_id - 1]
            curr_img = self.images[frame_id]
            full_flow = cv2.calcOpticalFlowFarneback(
                prev_img, curr_img, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            # 初始化成本矩陣和匹配詳情
            n_tracks = len(active_tracks)
            n_dets = len(current_dets)
            cost_matrix = np.full((n_tracks, n_dets), 1e9, dtype=np.float64)
            
            self.frame_matching_details[frame_id] = {}
            
            # === 步驟 1: 構建候選並過濾 ===
            track_idx = 0
            for track in active_tracks:
                last_det = track.get_last_real_detection()
                if last_det is None:
                    track_idx += 1
                    continue
                
                local_flow = self.extract_bbox_flow_mean(full_flow, last_det['bbox'])
                pred_pos = track.predict_next_position(local_flow, stationary_threshold)
                
                if pred_pos is None:
                    track_idx += 1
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
            
            # === 步驟 2: 全局分數排序的貪心匹配算法 ===
            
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
            
            # === 步驟 3: 處理未匹配的軌跡 ===
            for i, track in enumerate(active_tracks):
                if i not in matched_tracks:
                    track.add_missing(frame_id)
                    if track.missing_count > max_missing_frames:
                        track.terminated = True
                        active_tracks_set.pop(track.track_id, None)
            
            # === 步驟 4: 未匹配檢測創建新軌跡 ===
            for det_idx, det in enumerate(current_dets):
                if det_idx not in matched_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    active_tracks_set[next_track_id] = new_track
                    next_track_id += 1
                    
                    if debug_this_frame:
                        print(f"  + 創建新軌跡 {next_track_id-1} ← Det {det_idx}")
        
        print(f"\n✓ 追蹤完成")
        print(f"  總軌跡數: {len(self.tracks)}")
        active = sum(1 for t in self.tracks if not t.terminated)
        # print(f"  活躍軌跡: {active} (最後一幀仍在追蹤的軌跡)")
        # print(f"  已終止: {len(self.tracks) - active} (連續遺失 >{max_missing_frames} 幀)")
    
    def split_mismatched_tracks(self,
                                min_track_frames=10,
                                min_segment_frames=8,
                                savgol_window=5,
                                savgol_polyorder=2,
                                peak_prominence_ratio=0.15,
                                peak_distance=5,
                                cs_smooth_window=3,
                                cs_confirm_frames=2):
        """
        配對完成後的後處理：拆分錯誤匹配的 track

        判斷邏輯（雙重確認）：
        1. Laplacian 平滑後找到 >= 2 個峰值
        2. 相鄰峰值之間的 CS 序列出現「負→正」反轉且持續 cs_confirm_frames 幀
        兩個條件都成立才拆分。

        Args:
            min_track_frames    : track 總幀數低於此值不處理（預設 10）
            min_segment_frames  : 相鄰峰值之間區段幀數低於此值不拆（預設 8）
            savgol_window       : Savitzky-Golay 視窗大小（奇數，預設 5）
            savgol_polyorder    : Savitzky-Golay 多項式階數（預設 2）
            peak_prominence_ratio: 峰值突出度比例（相對於最大值，預設 0.15）
            peak_distance       : 相鄰峰值最小間距（幀數，預設 5）
            cs_smooth_window    : CS 移動平均視窗（預設 3）
            cs_confirm_frames   : CS 反轉後需持續為正的幀數（預設 2）
        """
        try:
            from scipy.signal import find_peaks, savgol_filter
        except ImportError:
            print("警告: scipy 未安裝，跳過 split_mismatched_tracks")
            return

        # 現有最大 track_id，新 track 從此往後編號
        next_id = max(t.track_id for t in self.tracks) + 1

        new_tracks = []
        split_count = 0

        for track in self.tracks:
            # ── 基本過濾 ──────────────────────────────────────
            real_traj = [(fid, det) for fid, det in track.trajectory
                         if det is not None]

            if len(real_traj) < min_track_frames:
                continue

            fids = [r[0] for r in real_traj]
            laps = np.array([r[1].get('focus_laplacian', 0.0) for r in real_traj])
            css  = np.array([r[1].get('focus_center_surround', 0.0) for r in real_traj])

            # ── Step 1：Savitzky-Golay 平滑 Laplacian ─────────
            win = min(savgol_window, len(laps))
            if win % 2 == 0:
                win -= 1
            if win < 3:
                continue

            lap_smooth = savgol_filter(laps, window_length=win,
                                       polyorder=min(savgol_polyorder, win - 1))

            # ── Step 2：找峰值 ─────────────────────────────────
            prominence = float(lap_smooth.max()) * peak_prominence_ratio
            peaks, _ = find_peaks(lap_smooth,
                                  prominence=prominence,
                                  distance=peak_distance)

            if len(peaks) < 2:
                continue

            # ── Step 3：對每對相鄰峰值間的區段檢查 CS 反轉 ────
            cs_smooth = np.convolve(css,
                                    np.ones(cs_smooth_window) / cs_smooth_window,
                                    mode='same')

            split_indices = []

            for pi in range(len(peaks) - 1):
                seg_start = peaks[pi]
                seg_end   = peaks[pi + 1]
                seg_len   = seg_end - seg_start

                if seg_len < min_segment_frames:
                    continue

                seg_cs = cs_smooth[seg_start:seg_end + 1]
                reversal_idx = None

                for i in range(1, len(seg_cs)):
                    if seg_cs[i - 1] < 0 and seg_cs[i] >= 0:
                        confirm_end = min(i + cs_confirm_frames, len(seg_cs))
                        if all(seg_cs[j] >= 0 for j in range(i, confirm_end)):
                            reversal_idx = seg_start + i
                            break

                if reversal_idx is not None:
                    split_indices.append(reversal_idx)

            if not split_indices:
                continue

            # ── Step 4：執行拆分 ───────────────────────────────
            split_indices = sorted(set(split_indices))
            split_fids = [fids[i] for i in split_indices]

            print(f"  拆分 Track {track.track_id}（{len(real_traj)} 幀）"
                  f" → 截斷點 frame {split_fids}")

            # 依截斷 frame_id 切割完整 trajectory
            segments = []
            remaining = list(track.trajectory)
            for cut_fid in split_fids:
                cut_pos = next(
                    (i for i, (fid, _) in enumerate(remaining)
                     if fid == cut_fid), None
                )
                if cut_pos is None:
                    continue
                segments.append(remaining[:cut_pos])
                remaining = remaining[cut_pos:]
            segments.append(remaining)

            if len(segments) < 2:
                continue

            # 第一段保留原 track
            track.trajectory = segments[0]
            if segments[0]:
                track.last_frame = segments[0][-1][0]

            # 後續段建立新 track
            for seg in segments[1:]:
                if not seg:
                    continue
                first_fid, first_det = next(
                    ((fid, det) for fid, det in seg if det is not None),
                    (None, None)
                )
                if first_det is None:
                    continue

                new_track = self.Track(next_id, first_fid, first_det)
                new_track.trajectory = seg
                new_track.last_frame = seg[-1][0]
                new_track.terminated = track.terminated
                new_tracks.append(new_track)
                print(f"    → 新 Track {next_id}（起始 frame {first_fid}，"
                      f"{sum(1 for _, d in seg if d is not None)} 幀有效）")
                next_id += 1
                split_count += 1

        self.tracks.extend(new_tracks)
        print(f"\n✓ split_mismatched_tracks 完成：共拆分出 {split_count} 條新 track")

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
    
    def save_trajectory_visualization(self, output_dir='./trajectory_frames'):
        """
        儲存軌跡可視化圖片

        架構：
          最終輸出 = 原圖 + trajectory_canvas（當幀重繪）+ mask_layer（當幀 mask）+ 文字標籤

          trajectory_canvas：每幀重置，只畫當幀有 detection 的 track 的完整歷史座標
            - 歷史座標存在輕量 dict（純座標，< 1MB），不存圖
            - 中斷偵測：非相鄰幀不連線，實現軌跡斷開
          mask_layer：每幀重置，所有 detection 共用同一張 canvas，一次性 blend
          文字標籤：直接寫在 result，不寫進任何持久 canvas，避免累積重疊
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True, parents=True)

        print(f"\n生成軌跡可視化...")

        self.assign_colors()

        crop_x, crop_y, crop_w, crop_h = self.crop_region
        n_frames = len(self.images)
        img_h, img_w = self.images[0].shape[:2]

        # 預處理：frame_id → [(track, det)] 索引
        frame_to_tracks = {i: [] for i in range(n_frames)}
        for track in self.tracks:
            for traj_frame, det in track.trajectory:
                if det is not None and 0 <= traj_frame < n_frames:
                    frame_to_tracks[traj_frame].append((track, det))

        # 純座標歷史記錄 {track_id: [(px, py, frame_id), ...]}
        track_coord_history = {}

        # 每幀共用 canvas（每幀重置）
        trajectory_canvas = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        mask_layer        = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        for frame_id in tqdm(range(n_frames), desc="生成視覺化"):
            img_gray  = self.images[frame_id]
            img_color = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR)

            trajectory_canvas[:] = 0
            mask_layer[:] = 0

            # 更新座標歷史
            for track, det in frame_to_tracks[frame_id]:
                cx, cy = det['center']
                tid = track.track_id
                if tid not in track_coord_history:
                    track_coord_history[tid] = []
                track_coord_history[tid].append((int(cx), int(cy), frame_id))

            # ROI 框
            cv2.rectangle(trajectory_canvas,
                          (crop_x, crop_y), (crop_x + crop_w, crop_y + crop_h),
                          (0, 255, 255), 2)

            # 繪製當幀有 detection 的 track 的完整歷史軌跡
            active_track_map = {track.track_id: track for track, _ in frame_to_tracks[frame_id]}
            for tid, track_obj in active_track_map.items():
                color   = track_obj.color
                history = track_coord_history.get(tid, [])
                for i, (px, py, fid) in enumerate(history):
                    cv2.circle(trajectory_canvas, (px, py), 3, color, -1)
                    if i > 0:
                        ppx, ppy, pfid = history[i - 1]
                        if fid - pfid == 1:
                            cv2.line(trajectory_canvas, (ppx, ppy), (px, py), color, 2)

            # polygon 與文字標籤
            labels = []
            for track, current_det in frame_to_tracks[frame_id]:
                color  = track.color
                cx, cy = current_det['center']
                labels.append((f"T{track.track_id}", (int(cx), int(cy))))

                # 用 polygon 填充取代 pixel mask（全圖座標，直接畫）
                polygon = current_det.get('polygon')
                if polygon and len(polygon) >= 3:
                    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.fillPoly(mask_layer, [pts], color)

            # 合成
            result = cv2.addWeighted(img_color, 0.7, trajectory_canvas, 0.3, 0)
            mask_pixels = np.any(mask_layer > 0, axis=2)
            if np.any(mask_pixels):
                result[mask_pixels] = cv2.addWeighted(
                    result, 0.6, mask_layer, 0.4, 0
                )[mask_pixels]

            # 文字標籤（寫在 result，不累積）
            for label_text, (lx, ly) in labels:
                cv2.putText(result, label_text, (lx - 15, ly - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            cv2.putText(result, f"Frame {frame_id}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            output_file = output_path / f"frame_{frame_id:04d}.jpg"
            cv2.imwrite(str(output_file), result, [cv2.IMWRITE_JPEG_QUALITY, 70])

        print(f"✓ 可視化完成，儲存於: {output_path}")
    
    def save_trajectory_data(self, output_file='./trajectory_data.json'):
        """儲存完整的軌跡數據（供 3D 可視化使用）
        
        mask 已在推論後轉換為 polygon 座標（全圖座標），
        直接存為座標陣列，不需要 RLE 編碼，速度快、體積小。
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(exist_ok=True, parents=True)
        
        print(f"\n儲存軌跡數據...")
        
        trajectory_data = {
            'metadata': {
                'total_frames': len(self.image_files),
                'total_tracks': len(self.tracks),
                'image_dir': str(self.image_dir),
                'model_path': str(self.model_path),
                'conf_threshold': self.conf_threshold,
                'matching_algorithm': 'Greedy (global score sorting)',
                'crop_region': list(self.crop_region),
                'tile_size': self.tile_size,
                'overlap': self.overlap,
                'image_files': [str(f) for f in self.image_files]
            },
            'tracks': []
        }
        
        total_detections = 0
        polygons_saved = 0
        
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

                    # 計算 circularity：4π × area / perimeter²
                    # 需要 polygon 輪廓點，若無則為 0.0
                    polygon = det.get('polygon')
                    circularity = 0.0
                    if polygon and len(polygon) >= 3:
                        pts = np.array(polygon, dtype=np.float32)
                        perimeter = cv2.arcLength(pts, closed=True)
                        if perimeter > 0:
                            circularity = float(4 * np.pi * det['area'] / (perimeter ** 2))

                    # 等效直徑：假設細胞為圓形，從面積反推 diameter = 2 * sqrt(area / π)
                    area = det['area']
                    equivalent_diameter = float(2 * np.sqrt(area / np.pi)) if area > 0 else 0.0

                    frame_entry.update({
                        'center': list(det['center']),
                        'area': area,
                        'size': det.get('size', [det['bbox'][2], det['bbox'][3]]),
                        'bbox': list(det['bbox']),
                        'confidence': det.get('confidence', 0.0),
                        'class_id': det.get('class_id', 0),
                        'focus_laplacian': det.get('focus_laplacian', 0.0),
                        'focus_tenengrad': det.get('focus_tenengrad', 0.0),
                        'focus_center_surround': det.get('focus_center_surround', 0.0),
                        'circularity': circularity,
                        'equivalent_diameter': equivalent_diameter
                    })

                    # polygon：全圖座標的輪廓點 [[x0,y0],[x1,y1],...]
                    # 直接存座標，不需要 RLE 編碼
                    if polygon:
                        frame_entry['polygon'] = polygon
                        polygons_saved += 1
                
                track_data['frames'].append(frame_entry)
            
            trajectory_data['tracks'].append(track_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(trajectory_data, f, indent=2, ensure_ascii=False, separators=(',', ':'))
        
        file_size_mb = os.path.getsize(output_file) / 1024 / 1024
        
        print(f"✓ 軌跡數據已儲存: {output_file}")
        print(f"  檔案大小: {file_size_mb:.2f} MB")
        print(f"  總偵測數: {total_detections}")
        if total_detections > 0:
            print(f"  已儲存 polygon: {polygons_saved} ({polygons_saved/total_detections*100:.1f}%)")
    
    def save_matching_records(self, output_file='./matching_records.json'):
        """儲存匹配記錄"""
        output_path = Path(output_file)
        output_path.parent.mkdir(exist_ok=True, parents=True)
        
        # 轉換為可序列化的格式
        serializable_records = {}
        
        for frame_id, tracks_data in self.frame_matching_details.items():
            serializable_records[str(frame_id)] = {}
            
            for track_id, matching_info in tracks_data.items():
                candidates_data = []
                for cand in matching_info['candidates']:
                    candidates_data.append({
                        'detection_idx': int(cand['detection_idx']),
                        'list_idx': int(cand.get('list_idx', cand['detection_idx'])),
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
                    'matched_list_idx': int(matching_info['matched_list_idx']) if matching_info.get('matched_list_idx') is not None else None,
                    'match_score': float(matching_info['match_score']) if matching_info.get('match_score') else None
                }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(serializable_records, f, indent=2, ensure_ascii=False)
        
        file_size_mb = os.path.getsize(output_file) / 1024 / 1024
        print(f"✓ 匹配記錄已儲存: {output_file}")

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='細胞追蹤系統  - 大圖版本（全局分數排序的貪心匹配算法）'
    )
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./tracking_output')
    parser.add_argument('--conf_threshold', type=float, default=0.2)
    parser.add_argument('--crop_region', type=str, default='160,164,2260,1720',
                       help='裁剪區域 x,y,w,h')
    parser.add_argument('--tile_size', type=int, default=640)
    parser.add_argument('--overlap', type=int, default=100)
    parser.add_argument('--merge_method', type=str, default='overlap',
                       choices=['overlap', 'greedy', 'nms'])
    parser.add_argument('--merge_iou_threshold', type=float, default=0.5)
    parser.add_argument('--merge_dist_threshold', type=float, default=30)
    parser.add_argument('--match_score_threshold', type=float, default=62,
                       help='總分最低閾值（預設 62）')
    parser.add_argument('--min_distance_score', type=float, default=45,
                       help='距離分數最低閾值（預設 45）')
    parser.add_argument('--min_appearance_score', type=float, default=50,
                       help='外觀分數最低閾值（預設 50）')
    parser.add_argument('--max_missing_frames', type=int, default=3)
    parser.add_argument('--search_radius', type=float, default=80)
    parser.add_argument('--stationary_threshold', type=float, default=4)
    parser.add_argument('--debug_frames', type=str, default=None)
    parser.add_argument('--skip_split', action='store_true',
                       help='跳過 split_mismatched_tracks 後處理')
    parser.add_argument('--split_min_track_frames', type=int, default=10,
                       help='track 總幀數低於此值不拆分（預設 10）')
    parser.add_argument('--split_min_segment_frames', type=int, default=8,
                       help='相鄰峰值區段幀數低於此值不拆分（預設 8）')
    parser.add_argument('--split_peak_prominence', type=float, default=0.15,
                       help='峰值突出度比例（預設 0.15）')
    parser.add_argument('--split_cs_confirm', type=int, default=2,
                       help='CS 反轉後持續確認幀數（預設 2）')

    parser.add_argument('--skip_2d_viz', action='store_true',
                       help='跳過 2D 可視化輸出')
    
    args = parser.parse_args()
    whole_process = time.time()
    
    
    # 解析裁剪區域
    crop_region = tuple(map(int, args.crop_region.split(',')))
    
    # 解析除錯幀
    debug_frames = None
    if args.debug_frames:
        debug_frames = [int(x.strip()) for x in args.debug_frames.split(',')]
    
    # 創建輸出目錄
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*60)
    print("細胞追蹤系統  - 大圖版本（全局分數排序的貪心匹配算法）")
    print("="*60)
    
    # 初始化追蹤器
    tracker = CellTrackerTiled(
        image_dir=args.image_dir,
        model_path=args.model_path,
        conf_threshold=args.conf_threshold,
        crop_region=crop_region,
        tile_size=args.tile_size,
        overlap=args.overlap
    )
    
    # 執行 Tiled Inference
    tracker.detect_all_frames(
        merge_method=args.merge_method,
        merge_iou_threshold=args.merge_iou_threshold,
        merge_dist_threshold=args.merge_dist_threshold,
        save_frame_json=False,
        output_dir=args.output_dir,
        debug_frames=debug_frames
    )
    
    # 執行追蹤
    tracker.track_all_frames(
        match_score_threshold=args.match_score_threshold,
        min_distance_score=args.min_distance_score,
        min_appearance_score=args.min_appearance_score,
        max_missing_frames=args.max_missing_frames,
        search_radius=args.search_radius,
        stationary_threshold=args.stationary_threshold,
        debug_frames=debug_frames
    )

    # 後處理：拆分錯誤匹配的 track
    if not args.skip_split:
        print("\n" + "="*60)
        print("後處理：拆分錯誤匹配 track...")
        print("="*60)
        tracker.split_mismatched_tracks(
            min_track_frames=args.split_min_track_frames,
            min_segment_frames=args.split_min_segment_frames,
            peak_prominence_ratio=args.split_peak_prominence,
            cs_confirm_frames=args.split_cs_confirm,
        )
    else:
        print("\n⏩ 跳過 split_mismatched_tracks")
    
    # 2D 可視化
    if not args.skip_2d_viz:
        frames_dir = output_dir / 'trajectory_frames'
        tracker.save_trajectory_visualization(
            output_dir=frames_dir
        )
    else:
        print("\n⏩ 跳過 2D 可視化")

    # 儲存結果
    tracker.save_trajectory_data(output_dir / 'trajectory_data.json')
    tracker.save_matching_records(output_dir / 'matching_records.json')
    finish_process = time.time() - whole_process
    print(f"\n{'='*60}")
    print(f'whole process time:{finish_process}')
    print("處理完成！")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
    
# python cell_tracker_full_v2.py --image_dir "DS2026011900000045_DispensingAOI\A11111DS222026AKM2026AKC00TG2026AS7000074\Focus" --model_path segmentation_model.pth --output_dir ./tracking_output_full