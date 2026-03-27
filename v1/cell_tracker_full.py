"""
細胞追蹤系統 - Tiled Inference 版本

整合大圖切割推理與細胞追蹤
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

from tiled_inference import TiledInference


class CellTrackerTiled:
    """細胞追蹤器（整合 Tiled Inference）"""
    
    # 軌跡顏色 palette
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
        print(f"載入模型: {model_path}")
        self.model = RFDETRSegPreview(pretrain_weights=str(model_path))
        self.model.optimize_for_inference()
        print("模型載入完成並已優化")
        
        # 初始化 Tiled Inference
        self.tiled_inference = TiledInference(
            model=self.model,
            tile_size=tile_size,
            overlap=overlap,
            conf_threshold=conf_threshold
        )
        
        # 追蹤相關
        self.tracks = []
        self.matching_records = []
        self.frame_detections = []  # 儲存每幀的檢測結果
        self.images = []  # 儲存灰度圖（用於 flow 和可視化）
        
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
        
        for frame_id, img_file in enumerate(tqdm(self.image_files, desc="檢測進度")):
            debug_this_frame = debug_frames is not None and frame_id in debug_frames
            
            # Tiled inference
            detections = self.tiled_inference.process_single_image(
                image_path=str(img_file),
                crop_region=self.crop_region,
                merge_method=merge_method,
                merge_iou_threshold=merge_iou_threshold,
                merge_dist_threshold=merge_dist_threshold,
                debug=debug_this_frame
            )
            
            # 儲存檢測結果
            self.frame_detections.append({
                'frame_id': frame_id,
                'image_file': str(img_file),
                'detections': detections
            })
            
            # 載入灰度圖（用於後續追蹤）
            img_gray = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            self.images.append(img_gray)
            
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
        
        print(f"\n✓ Tiled Inference 完成")
        print(f"  總幀數: {len(self.frame_detections)}")
        total_dets = sum(len(f['detections']) for f in self.frame_detections)
        print(f"  總檢測數: {total_dets}")
        print(f"  平均每幀: {total_dets / len(self.frame_detections):.1f}")
    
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
        
        def get_avg_velocity(self, n=3):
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
            
            return (
                sum(v[0] for v in velocities) / len(velocities),
                sum(v[1] for v in velocities) / len(velocities)
            )
        
        def get_avg_size(self):
            real_dets = [d for _, d in self.trajectory if d is not None]
            if not real_dets:
                return (0, 0)
            
            # 使用 area 計算等效直徑
            avg_area = sum(d.get('area', 0) for d in real_dets) / len(real_dets)
            equiv_diameter = 2 * np.sqrt(avg_area / np.pi)
            return (equiv_diameter, equiv_diameter)
        
        def predict_position(self, target_frame):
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
            for frame, det in reversed(self.trajectory):
                if det is not None:
                    return det
            return None
    
    def compute_matching_score(self, track, detection, frame_id, flow=None):
        """計算匹配分數"""
        score_breakdown = {
            'track_id': track.track_id,
            'detection_center': detection['center'],
            'frame_id': frame_id
        }
        
        total_score = 0
        
        # 1. 位置分數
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
        
        # 2. 速度一致性
        track_velocity = track.get_avg_velocity()
        last_det = track.get_last_detection()
        real_detections = [d for _, d in track.trajectory if d is not None]
        
        if len(real_detections) < 2:
            score_breakdown['velocity_score'] = 0
            score_breakdown['velocity_diff'] = None
        elif last_det:
            last_frame = track.last_frame
            dt = frame_id - last_frame
            
            if dt > 0:
                observed_vx = (det_pos[0] - last_det['center'][0]) / dt
                observed_vy = (det_pos[1] - last_det['center'][1]) / dt
                
                v_diff = np.sqrt((observed_vx - track_velocity[0])**2 + 
                               (observed_vy - track_velocity[1])**2)
                
                score_breakdown['velocity_diff'] = float(v_diff)
                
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
        
        # 3. Flow 一致性
        if flow is not None and last_det:
            last_center = last_det['center']
            global_fx = float(np.mean(flow[:, :, 0]))
            global_fy = float(np.mean(flow[:, :, 1]))
            expected_pos = (last_center[0] + global_fx, last_center[1] + global_fy)
            flow_dist = np.sqrt((expected_pos[0] - det_pos[0])**2 + 
                              (expected_pos[1] - det_pos[1])**2)
            
            score_breakdown['flow_distance'] = float(flow_dist)
            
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
        
        # 4. 大小一致性
        avg_size = track.get_avg_size()
        det_area = detection.get('area', 0)
        det_diameter = 2 * np.sqrt(det_area / np.pi) if det_area > 0 else 0
        
        size_diff = abs(avg_size[0] - det_diameter)
        score_breakdown['size_diff'] = float(size_diff)
        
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
        對所有幀執行追蹤（使用已檢測的結果）
        使用高效的貪婪匹配算法
        """
        if not self.frame_detections:
            raise ValueError("請先執行 detect_all_frames()")
        
        print("\n" + "="*60)
        print("開始追蹤（貪婪匹配）...")
        print("="*60)
        print(f"參數設定：")
        print(f"  匹配閾值: {matching_threshold}")
        print(f"  最大遺失幀數: {max_missing_frames}")
        print(f"  搜尋半徑: {search_radius} pixels")
        print()
        
        next_track_id = 0
        
        for frame_data in tqdm(self.frame_detections, desc="追蹤進度"):
            frame_id = frame_data['frame_id']
            current_dets = frame_data['detections']
            
            debug_this_frame = debug_frames is not None and frame_id in debug_frames
            
            # 第一幀
            if frame_id == 0:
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
            
            # 貪婪匹配階段
            # 步驟 1: 預先計算所有候選對及其分數（嚴格遵守 search_radius）
            all_candidates = []
            
            for track_idx, track in enumerate(active_tracks):
                pred_pos = track.predict_position(frame_id)
                
                if pred_pos is None:
                    continue
                
                # 只考慮搜尋半徑內的檢測（關鍵優化！）
                for det_idx, det in enumerate(current_dets):
                    det_pos = det['center']
                    
                    # 快速距離檢查（避免不必要的計算）
                    dist = np.sqrt((pred_pos[0] - det_pos[0])**2 + 
                                 (pred_pos[1] - det_pos[1])**2)
                    
                    if dist < search_radius:  # ← 嚴格遵守 radius
                        # 計算詳細分數
                        score, breakdown = self.compute_matching_score(
                            track, det, frame_id, flow
                        )
                        
                        # 只保留分數足夠高的候選
                        if score > matching_threshold:
                            all_candidates.append({
                                'track_idx': track_idx,
                                'det_idx': det_idx,
                                'score': score,
                                'breakdown': breakdown
                            })
            
            if debug_this_frame:
                print(f"\nFrame {frame_id}:")
                print(f"  活躍軌跡: {len(active_tracks)}")
                print(f"  檢測數: {len(current_dets)}")
                print(f"  有效候選對: {len(all_candidates)}")
            
            # 記錄匹配資訊（用於分析）
            frame_matching_records = {
                'frame_id': frame_id,
                'num_detections': len(current_dets),
                'num_active_tracks': len(active_tracks),
                'num_candidates': len(all_candidates),
                'candidates': []
            }
            
            # 步驟 2: 按分數排序（從高到低）
            all_candidates.sort(key=lambda x: x['score'], reverse=True)
            
            # 步驟 3: 貪婪匹配
            matched_tracks = set()
            matched_dets = set()
            match_count = 0
            
            for candidate in all_candidates:
                track_idx = candidate['track_idx']
                det_idx = candidate['det_idx']
                score = candidate['score']
                
                # 如果還沒被匹配，則匹配
                if track_idx not in matched_tracks and det_idx not in matched_dets:
                    track = active_tracks[track_idx]
                    det = current_dets[det_idx]
                    
                    track.add_detection(frame_id, det)
                    matched_tracks.add(track_idx)
                    matched_dets.add(det_idx)
                    match_count += 1
                    
                    if debug_this_frame:
                        print(f"    ✓ 匹配: Track {track.track_id} ← Det {det_idx}, "
                              f"Score={score:.1f}")
                    
                    # 記錄到 matching_records
                    frame_matching_records['candidates'].append({
                        'track_id': track.track_id,
                        'detection_idx': det_idx,
                        'score': score,
                        'breakdown': candidate['breakdown']
                    })
            
            self.matching_records.append(frame_matching_records)
            
            # 步驟 4: 處理未匹配的軌跡
            for track_idx, track in enumerate(active_tracks):
                if track_idx not in matched_tracks:
                    track.add_missing(frame_id)
                    if track.missing_count > max_missing_frames:
                        track.terminated = True
            
            # 步驟 5: 處理未匹配的檢測（創建新軌跡）
            new_tracks = 0
            for det_idx, det in enumerate(current_dets):
                if det_idx not in matched_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    next_track_id += 1
                    new_tracks += 1
            
            if frame_id % 10 == 0 or debug_this_frame:
                print(f"\nFrame {frame_id}: "
                      f"檢測={len(current_dets)}, "
                      f"活躍={len(active_tracks)}, "
                      f"候選對={len(all_candidates)}, "
                      f"匹配={match_count}, "
                      f"新軌跡={new_tracks}")
        
        print(f"\n✓ 追蹤完成！總軌跡數: {len(self.tracks)}")
    
    def assign_colors(self):
        """分配顏色"""
        random.seed(42)
        for track in self.tracks:
            hue = random.randint(0, 179)
            color = cv2.cvtColor(np.uint8([[[hue, 255, 255]]]), cv2.COLOR_HSV2BGR)[0][0]
            track.color = tuple(int(c) for c in color)
    
    def save_trajectory_data(self, output_file='./trajectory_data.json'):
        """儲存軌跡數據"""
        print(f"\n儲存軌跡數據...")
        
        trajectory_data = {
            'metadata': {
                'total_frames': len(self.image_files),
                'total_tracks': len(self.tracks),
                'image_dir': str(self.image_dir),
                'crop_region': self.crop_region,
                'tile_size': self.tile_size,
                'overlap': self.overlap,
                'image_files': [str(f) for f in self.image_files]
            },
            'tracks': []
        }
        
        for track in self.tracks:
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
                    frame_entry.update({
                        'center': det['center'],
                        'area': det.get('area', 0),
                        'bbox': det['bbox'],
                        'confidence': det.get('confidence', 0.0)
                    })
                
                track_data['frames'].append(frame_entry)
            
            trajectory_data['tracks'].append(track_data)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(trajectory_data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 軌跡數據已儲存: {output_file}")
        print(f"  檔案大小: {os.path.getsize(output_file) / 1024 / 1024:.2f} MB")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='細胞追蹤系統（Tiled Inference）')
    parser.add_argument('--image_dir', type=str, required=True)
    parser.add_argument('--model_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./tracking_output_tiled')
    parser.add_argument('--conf_threshold', type=float, default=0.2)
    
    # Tiled inference 參數
    parser.add_argument('--crop_x', type=int, default=160)
    parser.add_argument('--crop_y', type=int, default=164)
    parser.add_argument('--crop_w', type=int, default=2260)
    parser.add_argument('--crop_h', type=int, default=1720)
    parser.add_argument('--tile_size', type=int, default=640)
    parser.add_argument('--overlap', type=int, default=100)
    parser.add_argument('--merge_method', type=str, default='overlap', 
                       choices=['overlap', 'greedy', 'nms'],
                       help='合併方法 (overlap=只比較相鄰tiles, greedy=全局貪婪, nms=全局NMS)')
    parser.add_argument('--merge_iou', type=float, default=0.5)
    parser.add_argument('--merge_dist', type=float, default=30)
    
    # 追蹤參數
    parser.add_argument('--matching_threshold', type=float, default=20)
    parser.add_argument('--max_missing_frames', type=int, default=5)
    parser.add_argument('--search_radius', type=float, default=60)
    
    # 其他
    parser.add_argument('--save_frame_json', action='store_true')
    parser.add_argument('--debug_frames', type=str, default=None)
    
    args = parser.parse_args()
    
    # 解析除錯幀
    debug_frames = None
    if args.debug_frames:
        debug_frames = [int(x.strip()) for x in args.debug_frames.split(',')]
    
    # 創建輸出目錄
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    print("="*60)
    print("細胞追蹤系統（Tiled Inference）")
    print("="*60)
    
    # 初始化
    tracker = CellTrackerTiled(
        image_dir=args.image_dir,
        model_path=args.model_path,
        conf_threshold=args.conf_threshold,
        crop_region=(args.crop_x, args.crop_y, args.crop_w, args.crop_h),
        tile_size=args.tile_size,
        overlap=args.overlap
    )
    
    # 步驟 1: Tiled Inference
    tracker.detect_all_frames(
        merge_method=args.merge_method,
        merge_iou_threshold=args.merge_iou,
        merge_dist_threshold=args.merge_dist,
        save_frame_json=args.save_frame_json,
        output_dir=output_dir,
        debug_frames=debug_frames
    )
    
    # 步驟 2: 跨幀追蹤
    tracker.track_all_frames(
        matching_threshold=args.matching_threshold,
        max_missing_frames=args.max_missing_frames,
        search_radius=args.search_radius,
        debug_frames=debug_frames
    )
    
    # 儲存結果
    tracker.save_trajectory_data(output_dir / 'trajectory_data.json')
    
    print("\n" + "="*60)
    print("✓ 完成！")
    print("="*60)
    print(f"輸出目錄: {output_dir}")
    print(f"軌跡數據: {output_dir / 'trajectory_data.json'}")
    print(f"\n下一步: 使用 cell_visualizer_3d.py 進行 3D 可視化")
    print("="*60)


if __name__ == "__main__":
    main()

# 使用範例:
# python cell_tracker_full.py --image_dir "DS2025050700001015\A99999DS691900A1M2025E7C00TG2025E89001014\a" --model_path segmentation_model.pth --output_dir ./tracking_output_full