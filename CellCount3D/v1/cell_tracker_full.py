"""
細胞追蹤系統 V2 Style - 全局分數排序貪心匹配
"""

import cv2
import numpy as np
import json
import os
import time
from pathlib import Path
import random
from tqdm import tqdm
from PIL import Image
import torch
import torchvision.transforms as transforms
from rfdetr import RFDETRSegPreview
from pycocotools import mask as mask_utils

from tiled_inference import TiledInference
from config import settings
from logger import setup_logging
import logging
from counting_service import CountingService

setup_logging()
logger = logging.getLogger(__name__)

def calculate_focus_scores(image_patch):
    if len(image_patch.shape) == 3:
        gray = cv2.cvtColor(image_patch, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_patch
    gray_f = gray.astype(np.float64)
    h, w = gray_f.shape
    try:
        laplacian = cv2.Laplacian(gray_f, cv2.CV_64F)
        focus_laplacian = float(laplacian.var())
    except:
        focus_laplacian = 0.0
    try:
        gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(gx**2 + gy**2)
        focus_tenengrad = float(np.sum(gradient_magnitude**2))
    except:
        focus_tenengrad = 0.0
    # Center-Surround Contrast
    try:
        cy, cx = h // 2, w // 2
        r = max(2, min(h, w) // 4)
        center_patch = gray_f[max(0,cy-r):cy+r, max(0,cx-r):cx+r]
        center_mean = float(center_patch.mean())
        surround_mean = float(gray_f.mean())
        focus_center_surround = center_mean - surround_mean
    except:
        focus_center_surround = 0.0
    return {'laplacian': focus_laplacian, 'tenengrad': focus_tenengrad, 'center_surround': focus_center_surround}

class EmbeddingExtractor:
    def __init__(self):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        try:
            from fine_tune.finetuned_embedding import create_finetuned_extractor
            self.extractor = create_finetuned_extractor(
                model_path=settings.model.efficientnet_path,
                embedding_dim=settings.model.efficientnet_embed_dim,
                device=device
            )
            self.is_finetuned = True
        except Exception:
            self.is_finetuned = False
            import torchvision.models as models
            model = models.efficientnet_b0(weights='IMAGENET1K_V1')
            self.model = torch.nn.Sequential(*list(model.children())[:-1]).to(device).eval()
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def extract_batch_embeddings(self, image, detections):
        if not detections: return []
        if self.is_finetuned:
            return self.extractor.extract_batch_embeddings(image, detections)
        
        embeddings_list = []
        for det in detections:
            x, y, w, h = [int(v) for v in det['bbox']]
            roi = image[max(0, y):y+h, max(0, x):x+w]
            if roi.size == 0:
                embeddings_list.append(np.zeros(1280)) # efficientnet_b0 default
                continue
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB) if len(roi.shape) == 2 else roi
            input_tensor = self.transform(Image.fromarray(roi_rgb)).unsqueeze(0).to(self.device)
            with torch.no_grad():
                emb = self.model(input_tensor).squeeze().cpu().numpy()
            emb = emb / (np.linalg.norm(emb) + 1e-8)
            embeddings_list.append(emb)
        
        if self.device == 'cuda':
            torch.cuda.empty_cache()
        return embeddings_list

class CellTrackerTiled:
    def __init__(self, image_dir=None):
        self.image_dir = Path(image_dir) if image_dir else Path(settings.storage.image_root)
        self.image_files = sorted(list(self.image_dir.glob("*.png")) + list(self.image_dir.glob("*.jpg")))
        self.model = RFDETRSegPreview(pretrain_weights=settings.model.rfdetr_path)
        self.model.optimize_for_inference(batch_size=12)
        self.tiled_inference = TiledInference(model=self.model, tile_size=settings.tracker.tile_size, 
                                            overlap=settings.tracker.overlap, conf_threshold=settings.tracker.conf_threshold)
        self.embedding_extractor = EmbeddingExtractor()
        self.tracks = []
        self.frame_detections = []
        self.images = []

    class Track:
        def __init__(self, track_id, frame_id, detection):
            self.track_id = track_id
            self.trajectory = [(frame_id, detection)]
            self.last_frame = frame_id
            self.missing_count = 0
            self.terminated = False
            self.has_been_white = False  # 是否曾經出現過白色細胞
            if detection and detection.get('is_white'):
                self.has_been_white = True
            
        def add_detection(self, frame_id, detection):
            self.trajectory.append((frame_id, detection))
            self.last_frame = frame_id
            self.missing_count = 0
            if detection and detection.get('is_white'):
                self.has_been_white = True
        
        def add_missing(self, frame_id):
            self.trajectory.append((frame_id, None))
            self.last_frame = frame_id
            self.missing_count += 1
        
        def predict_next_position(self, flow):
            last_det = self.get_last_real_detection()
            if not last_det: return None
            return [last_det['center'][0] + flow[0], last_det['center'][1] + flow[1]]

        def get_last_real_detection(self):
            for _, det in reversed(self.trajectory):
                if det: return det
            return None

    def detect_all_frames(self):
        for frame_id, img_file in enumerate(tqdm(self.image_files, desc="檢測")):
            dets = self.tiled_inference.process_single_image(str(img_file), settings.tracker.crop_region_tuple)
            img_gray = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)
            self.images.append(img_gray)
            if dets:
                embeddings = self.embedding_extractor.extract_batch_embeddings(img_gray, dets)
                for det, emb in zip(dets, embeddings):
                    det['embedding'] = emb
                    # 計算對焦分數與中心對比度
                    bx, by, bw, bh = [int(v) for v in det['bbox']]
                    patch = img_gray[max(0,by):by+bh, max(0,bx):bx+bw]
                    if patch.size > 0:
                        scores = calculate_focus_scores(patch)
                        det['focus_laplacian'] = scores['laplacian']
                        det['focus_tenengrad'] = scores['tenengrad']
                        det['focus_center_surround'] = scores['center_surround']
                    # 二分法判斷白色細胞
                    det['is_white'] = det.get('focus_center_surround', 0) > settings.counting.viability_threshold
            self.frame_detections.append({'frame_id': frame_id, 'detections': dets})
            
            # 每幀清理一次記憶體
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def track_all_frames(self):
        next_track_id = 0
        active_tracks = {}
        for frame_data in tqdm(self.frame_detections, desc="追蹤"):
            frame_id = frame_data['frame_id']
            current_dets = frame_data['detections']
            
            if frame_id == 0:
                for det in current_dets:
                    track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(track)
                    active_tracks[next_track_id] = track
                    next_track_id += 1
                continue

            prev_img, curr_img = self.images[frame_id-1], self.images[frame_id]
            full_flow = cv2.calcOpticalFlowFarneback(prev_img, curr_img, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            
            all_candidates = []
            for track in active_tracks.values():
                last_det = track.get_last_real_detection()
                bx, by, bw, bh = [int(v) for v in last_det['bbox']]
                local_flow = full_flow[by:by+bh, bx:bx+bw].mean(axis=(0,1))
                pred_pos = track.predict_next_position(local_flow)
                
                for det_idx, det in enumerate(current_dets):
                    dist = np.sqrt((det['center'][0] - pred_pos[0])**2 + (det['center'][1] - pred_pos[1])**2)
                    if dist < settings.tracker.search_radius:
                        emb_sim = np.dot(last_det['embedding'], det['embedding'])
                        score = 0.4 * (100 * (1 - dist/settings.tracker.search_radius)) + 0.6 * ((emb_sim + 1) / 2 * 100)
                        if score > settings.tracker.match_score_threshold:
                            all_candidates.append((track.track_id, det_idx, score))

            all_candidates.sort(key=lambda x: x[2], reverse=True)
            matched_tracks, matched_dets = set(), set()
            for t_id, d_idx, score in all_candidates:
                if t_id not in matched_tracks and d_idx not in matched_dets:
                    active_tracks[t_id].add_detection(frame_id, current_dets[d_idx])
                    matched_tracks.add(t_id)
                    matched_dets.add(d_idx)
            
            for t_id in list(active_tracks.keys()):
                if t_id not in matched_tracks:
                    active_tracks[t_id].add_missing(frame_id)
                    if active_tracks[t_id].missing_count > settings.tracker.max_missing_frames:
                        active_tracks[t_id].terminated = True
                        del active_tracks[t_id]
            
            for d_idx, det in enumerate(current_dets):
                if d_idx not in matched_dets:
                    new_track = self.Track(next_track_id, frame_id, det)
                    self.tracks.append(new_track)
                    active_tracks[next_track_id] = new_track
                    next_track_id += 1

    def save_results(self, output_file):
        output_dir = Path(output_file).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        data = {'tracks': []}
        for track in self.tracks:
            data['tracks'].append({
                'id': track.track_id, 
                'is_live': track.has_been_white,
                'frames': [{'frame': f, 'center': d['center'] if d else None, 'is_white': d.get('is_white', False) if d else False} for f, d in track.trajectory]
            })
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image_dir',  type=str, default=r'C:\Users\willes.chen\OneDrive\Desktop\Focus')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    args = parser.parse_args()
    
    tracker = CellTrackerTiled(args.image_dir)
    tracker.detect_all_frames()
    tracker.track_all_frames()
    
    output_path = os.path.join(args.output_dir, 'trajectory_data.json')
    tracker.save_results(output_path)

    # 顯示最終統計
    counter = CountingService()
    results = counter.calculate_count_from_trajectory(Path(output_path))
    
    summary = counter.format_counting_result([{
        "folder_id": "Final Result",
        "min_cells": results["min_cells"],
        "max_cells": results["max_cells"],
        "viability": results["viability"]
    }])
    
    logger.info("-" * 30)
    logger.info(f"檢測完成！統計結果：")
    logger.info(summary)
    logger.info("-" * 30)