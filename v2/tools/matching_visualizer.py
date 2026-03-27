"""
匹配記錄可視化工具 - 讀取 cell_tracker 的匹配記錄 JSON 並可視化
支援雙向查看：Track → Detections 和 Detection → Tracks
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from pathlib import Path
from PIL import Image, ImageTk
import json
from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class MatchingCandidate:
    """匹配候選"""
    detection_idx: int
    position: List[float]
    distance_score: float
    appearance_score: float
    total_score: float
    distance_px: float
    embedding_similarity: float
    area_similarity: float

@dataclass
class MatchingRecord:
    """單個 track 在某幀的匹配記錄"""
    frame_id: int
    track_id: int
    last_frame_id: int
    last_position: List[float]
    predicted_position: List[float]
    movement_average_distance: Optional[float]
    local_flow: List[float]
    search_radius: float
    candidates: List[MatchingCandidate]
    matched_idx: Optional[int]
    match_score: Optional[float]

class MatchingVisualizer:
    """匹配記錄可視化工具"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("匹配記錄可視化工具 - 雙向查看")
        self.root.geometry("1600x900")
        
        # 數據
        self.matching_records = {}  # {frame_id: {track_id: MatchingRecord}}
        self.detection_to_tracks = {}  # {frame_id: {detection_idx: [(track_id, score, candidate)]}}
        self.images = {}  # {frame_id: image}
        self.image_dir = None
        self.image_files = []
        
        # 當前狀態
        self.current_frame = 0
        self.selected_track_id = None
        self.selected_detection_idx = None
        self.view_mode = 'track'  # 'track' or 'detection'
        
        # GUI
        self.setup_ui()
    
    def setup_ui(self):
        """設置 UI"""
        # 頂部控制列
        control_frame = ttk.Frame(self.root, padding="10")
        control_frame.pack(fill=tk.X)
        
        ttk.Button(control_frame, text="載入匹配記錄 JSON", 
                  command=self.load_matching_json).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="載入圖片目錄", 
                  command=self.load_images).pack(side=tk.LEFT, padx=5)
        
        self.status_label = ttk.Label(control_frame, text="請載入匹配記錄和圖片")
        self.status_label.pack(side=tk.RIGHT, padx=5)
        
        # Frame 控制
        frame_control = ttk.Frame(self.root, padding="10")
        frame_control.pack(fill=tk.X)
        
        ttk.Label(frame_control, text="Frame:").pack(side=tk.LEFT, padx=5)
        
        self.frame_slider = ttk.Scale(frame_control, from_=0, to=0, 
                                      orient=tk.HORIZONTAL, length=600,
                                      command=self.on_frame_change)
        self.frame_slider.pack(side=tk.LEFT, padx=5)
        
        self.frame_label = ttk.Label(frame_control, text="0")
        self.frame_label.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(frame_control, text="◀ 上一幀", 
                  command=self.prev_frame).pack(side=tk.LEFT, padx=5)
        ttk.Button(frame_control, text="下一幀 ▶", 
                  command=self.next_frame).pack(side=tk.LEFT, padx=5)
        
        # 主要內容區域 - 分左中右三欄
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左側：Track 列表
        left_frame = ttk.Frame(main_frame, width=250)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        
        ttk.Label(left_frame, text="Tracks:", font=('Arial', 12, 'bold')).pack()
        
        self.track_listbox = tk.Listbox(left_frame, height=20)
        self.track_listbox.pack(fill=tk.BOTH, expand=True)
        self.track_listbox.bind('<<ListboxSelect>>', self.on_track_select)
        
        # 新增：Detection 列表
        ttk.Separator(left_frame, orient='horizontal').pack(fill=tk.X, pady=10)
        
        ttk.Label(left_frame, text="Detections:", font=('Arial', 12, 'bold')).pack()
        
        self.detection_listbox = tk.Listbox(left_frame, height=20)
        self.detection_listbox.pack(fill=tk.BOTH, expand=True)
        self.detection_listbox.bind('<<ListboxSelect>>', self.on_detection_select)
        
        # 中間：圖片顯示
        center_frame = ttk.Frame(main_frame)
        center_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        self.image_canvas = tk.Canvas(center_frame, bg='gray')
        self.image_canvas.pack(fill=tk.BOTH, expand=True)
        
        # 右側：匹配詳情
        right_frame = ttk.Frame(main_frame, width=400)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=5)
        
        ttk.Label(right_frame, text="詳情:", font=('Arial', 12, 'bold')).pack()
        
        # 滾動區域
        canvas = tk.Canvas(right_frame, bg='white')
        scrollbar = ttk.Scrollbar(right_frame, orient="vertical", command=canvas.yview)
        self.details_frame = ttk.Frame(canvas)
        
        self.details_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.details_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        self.details_canvas = canvas
    
    def load_matching_json(self):
        """載入匹配記錄 JSON"""
        filename = filedialog.askopenfilename(
            title="選擇匹配記錄 JSON",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if not filename:
            return
        
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 解析匹配記錄
            self.matching_records = {}
            self.detection_to_tracks = {}
            
            for frame_str, tracks_data in data.items():
                if not frame_str.isdigit():
                    continue
                
                frame_id = int(frame_str)
                self.matching_records[frame_id] = {}
                self.detection_to_tracks[frame_id] = {}
                
                for track_str, record_data in tracks_data.items():
                    if not track_str.isdigit():
                        continue
                    
                    track_id = int(track_str)
                    
                    # 解析候選
                    candidates = []
                    for cand_data in record_data.get('candidates', []):
                        candidate = MatchingCandidate(
                            detection_idx=cand_data['detection_idx'],
                            position=cand_data['position'],
                            distance_score=cand_data['distance_score'],
                            appearance_score=cand_data['appearance_score'],
                            total_score=cand_data['total_score'],
                            distance_px=cand_data['distance_px'],
                            embedding_similarity=cand_data['embedding_similarity'],
                            area_similarity=cand_data['area_similarity']
                        )
                        candidates.append(candidate)
                        
                        # 建立 detection → tracks 的反向索引
                        det_idx = candidate.detection_idx
                        if det_idx not in self.detection_to_tracks[frame_id]:
                            self.detection_to_tracks[frame_id][det_idx] = []
                        self.detection_to_tracks[frame_id][det_idx].append(
                            (track_id, candidate.total_score, candidate)
                        )
                    
                    record = MatchingRecord(
                        frame_id=record_data['frame_id'],
                        track_id=record_data['track_id'],
                        last_frame_id=record_data['last_frame_id'],
                        last_position=record_data['last_position'],
                        predicted_position=record_data['predicted_position'],
                        movement_average_distance=record_data.get('movement_average_distance'),
                        local_flow=record_data['local_flow'],
                        search_radius=record_data['search_radius'],
                        candidates=candidates,
                        matched_idx=record_data.get('matched_idx'),
                        match_score=record_data.get('match_score')
                    )
                    
                    self.matching_records[frame_id][track_id] = record
            
            # 對每個 detection 的 tracks 按分數排序
            for frame_id in self.detection_to_tracks:
                for det_idx in self.detection_to_tracks[frame_id]:
                    self.detection_to_tracks[frame_id][det_idx].sort(
                        key=lambda x: x[1], reverse=True
                    )
            
            max_frame = max(self.matching_records.keys()) if self.matching_records else 0
            self.frame_slider.configure(to=max_frame)
            
            self.status_label.config(
                text=f"載入完成: {len(self.matching_records)} 幀匹配記錄"
            )
            
            self.update_frame_display()
            
        except Exception as e:
            messagebox.showerror("錯誤", f"載入 JSON 失敗: {str(e)}")
    
    def load_images(self):
        """載入圖片目錄"""
        directory = filedialog.askdirectory(title="選擇圖片目錄")
        
        if not directory:
            return
        
        self.image_dir = Path(directory)
        
        # 找出所有圖片文件
        image_extensions = ['.png', '.jpg', '.jpeg', '.tif', '.tiff']
        self.image_files = sorted([
            f for f in self.image_dir.iterdir()
            if f.suffix.lower() in image_extensions
        ])
        
        if len(self.image_files) == 0:
            messagebox.showwarning("警告", "目錄中沒有找到圖片文件")
            return
        
        self.status_label.config(
            text=f"載入 {len(self.image_files)} 張圖片"
        )
        
        self.update_frame_display()
    
    def on_frame_change(self, value):
        """Frame slider 改變"""
        self.current_frame = int(float(value))
        self.update_frame_display()
    
    def prev_frame(self):
        """上一幀"""
        if self.current_frame > 0:
            self.current_frame -= 1
            self.frame_slider.set(self.current_frame)
            self.update_frame_display()
    
    def next_frame(self):
        """下一幀"""
        max_frame = int(self.frame_slider.cget('to'))
        if self.current_frame < max_frame:
            self.current_frame += 1
            self.frame_slider.set(self.current_frame)
            self.update_frame_display()
    
    def update_frame_display(self):
        """更新當前幀的顯示"""
        self.frame_label.config(text=str(self.current_frame))
        
        # 更新 track list
        self.track_listbox.delete(0, tk.END)
        if self.current_frame in self.matching_records:
            for track_id in sorted(self.matching_records[self.current_frame].keys()):
                record = self.matching_records[self.current_frame][track_id]
                matched_mark = "✓" if record.matched_idx is not None else "✗"
                self.track_listbox.insert(tk.END, 
                    f"Track {track_id} {matched_mark} ({len(record.candidates)} cands)")
        
        # 更新 detection list
        self.detection_listbox.delete(0, tk.END)
        if self.current_frame in self.detection_to_tracks:
            for det_idx in sorted(self.detection_to_tracks[self.current_frame].keys()):
                tracks = self.detection_to_tracks[self.current_frame][det_idx]
                # 檢查這個 detection 是否被某個 track 匹配
                is_matched = any(
                    self.matching_records[self.current_frame][track_id].matched_idx == det_idx
                    for track_id, _, _ in tracks
                    if track_id in self.matching_records[self.current_frame]
                )
                matched_mark = "✓" if is_matched else ""
                self.detection_listbox.insert(tk.END,
                    f"Det {det_idx} {matched_mark} ({len(tracks)} tracks)")
        
        # 如果有選擇的項目，重新選擇
        if self.view_mode == 'track' and self.selected_track_id is not None:
            self.reselect_track(self.selected_track_id)
        elif self.view_mode == 'detection' and self.selected_detection_idx is not None:
            self.reselect_detection(self.selected_detection_idx)
        else:
            self.clear_display()
    
    def reselect_track(self, track_id):
        """重新選擇 track"""
        if self.current_frame not in self.matching_records:
            return
        if track_id not in self.matching_records[self.current_frame]:
            return
        
        # 在 listbox 中找到對應項目
        for i in range(self.track_listbox.size()):
            text = self.track_listbox.get(i)
            if text.startswith(f"Track {track_id} "):
                self.track_listbox.selection_clear(0, tk.END)
                self.track_listbox.selection_set(i)
                self.track_listbox.see(i)
                self.display_track_view(self.matching_records[self.current_frame][track_id])
                break
    
    def reselect_detection(self, det_idx):
        """重新選擇 detection"""
        if self.current_frame not in self.detection_to_tracks:
            return
        if det_idx not in self.detection_to_tracks[self.current_frame]:
            return
        
        # 在 listbox 中找到對應項目
        for i in range(self.detection_listbox.size()):
            text = self.detection_listbox.get(i)
            if text.startswith(f"Det {det_idx} "):
                self.detection_listbox.selection_clear(0, tk.END)
                self.detection_listbox.selection_set(i)
                self.detection_listbox.see(i)
                self.display_detection_view(det_idx)
                break
    
    def on_track_select(self, event):
        """Track 被選擇"""
        selection = self.track_listbox.curselection()
        if not selection:
            return
        
        # 清除 detection 選擇
        self.detection_listbox.selection_clear(0, tk.END)
        
        text = self.track_listbox.get(selection[0])
        track_id = int(text.split()[1])
        
        self.selected_track_id = track_id
        self.selected_detection_idx = None
        self.view_mode = 'track'
        
        if self.current_frame in self.matching_records:
            if track_id in self.matching_records[self.current_frame]:
                record = self.matching_records[self.current_frame][track_id]
                self.display_track_view(record)
    
    def on_detection_select(self, event):
        """Detection 被選擇"""
        selection = self.detection_listbox.curselection()
        if not selection:
            return
        
        # 清除 track 選擇
        self.track_listbox.selection_clear(0, tk.END)
        
        text = self.detection_listbox.get(selection[0])
        det_idx = int(text.split()[1])
        
        self.selected_detection_idx = det_idx
        self.selected_track_id = None
        self.view_mode = 'detection'
        
        if self.current_frame in self.detection_to_tracks:
            if det_idx in self.detection_to_tracks[self.current_frame]:
                self.display_detection_view(det_idx)
    
    def clear_display(self):
        """清空顯示"""
        self.image_canvas.delete("all")
        for widget in self.details_frame.winfo_children():
            widget.destroy()
        ttk.Label(self.details_frame, text="請選擇一個 Track 或 Detection",
                 font=('Arial', 12)).pack(pady=20)
    
    def display_track_view(self, record: MatchingRecord):
        """顯示 Track 視圖 - Track → Detections"""
        self.display_track_visualization(record)
        self.display_track_details(record)
    
    def display_detection_view(self, det_idx: int):
        """顯示 Detection 視圖 - Detection → Tracks"""
        self.display_detection_visualization(det_idx)
        self.display_detection_details(det_idx)
    
    def display_track_visualization(self, record: MatchingRecord):
        """顯示 Track 的可視化（在圖片上繪製）"""
        if not self.image_files or record.frame_id >= len(self.image_files):
            return
        
        # 讀取圖片
        img_file = self.image_files[record.frame_id]
        image = cv2.imread(str(img_file))
        if image is None:
            return
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_draw = image.copy()
        
        # 繪製上一幀位置（紅色圓圈）
        last_x, last_y = record.last_position
        cv2.circle(img_draw, (int(last_x), int(last_y)), 8, (255, 0, 0), 2)
        cv2.putText(img_draw, f"T{record.track_id} (F{record.last_frame_id})", 
                   (int(last_x) + 10, int(last_y) - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)
        
        # 繪製預測位置（藍色 X）
        pred_x, pred_y = record.predicted_position
        cv2.drawMarker(img_draw, (int(pred_x), int(pred_y)), (0, 0, 255),
                      cv2.MARKER_CROSS, 15, 2)
        cv2.putText(img_draw, "Pred", (int(pred_x) + 10, int(pred_y) + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
        
        # 繪製搜尋半徑（藍色虛線圓）
        cv2.circle(img_draw, (int(pred_x), int(pred_y)), 
                  int(record.search_radius), (0, 0, 255), 1, cv2.LINE_AA)
        
        # 繪製光流箭頭
        fx, fy = record.local_flow
        flow_end_x = int(last_x + fx * 10)
        flow_end_y = int(last_y + fy * 10)
        cv2.arrowedLine(img_draw, (int(last_x), int(last_y)), 
                       (flow_end_x, flow_end_y), (255, 165, 0), 2, tipLength=0.3)
        
        # 繪製候選 detections
        for candidate in record.candidates:
            cx, cy = candidate.position
            
            # 根據分數選擇顏色
            if candidate.detection_idx == record.matched_idx:
                color = (0, 255, 0)  # 綠色 - 匹配成功
                thickness = 3
            else:
                color = (255, 255, 0)  # 黃色 - 候選
                thickness = 2
            
            cv2.circle(img_draw, (int(cx), int(cy)), 8, color, thickness)
            cv2.putText(img_draw, str(candidate.detection_idx), 
                       (int(cx) - 10, int(cy) - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
            # 如果是匹配的，加個勾
            if candidate.detection_idx == record.matched_idx:
                cv2.putText(img_draw, "✓", (int(cx) + 15, int(cy) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
        
        # 顯示在 canvas
        self.display_image_on_canvas(img_draw)
    
    def display_detection_visualization(self, det_idx: int):
        """顯示 Detection 的可視化（在圖片上繪製）"""
        if not self.image_files or self.current_frame >= len(self.image_files):
            return
        
        if self.current_frame not in self.detection_to_tracks:
            return
        if det_idx not in self.detection_to_tracks[self.current_frame]:
            return
        
        # 讀取圖片
        img_file = self.image_files[self.current_frame]
        image = cv2.imread(str(img_file))
        if image is None:
            return
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        img_draw = image.copy()
        
        tracks_data = self.detection_to_tracks[self.current_frame][det_idx]
        
        # 取得 detection 的位置（從第一個 candidate）
        if tracks_data:
            _, _, candidate = tracks_data[0]
            det_x, det_y = candidate.position
            
            # 繪製 detection（粗體綠色圓圈）
            cv2.circle(img_draw, (int(det_x), int(det_y)), 12, (0, 255, 0), 4)
            cv2.putText(img_draw, f"Det {det_idx}", 
                       (int(det_x) + 15, int(det_y) - 15),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # 繪製所有考慮這個 detection 的 tracks
        for track_id, score, candidate in tracks_data:
            if track_id not in self.matching_records[self.current_frame]:
                continue
            
            record = self.matching_records[self.current_frame][track_id]
            
            # 檢查是否匹配
            is_matched = (record.matched_idx == det_idx)
            
            # 上一幀位置
            last_x, last_y = record.last_position
            pred_x, pred_y = record.predicted_position
            
            if is_matched:
                color = (255, 0, 255)  # 紫色 - 匹配的 track
                thickness = 3
            else:
                color = (255, 165, 0)  # 橙色 - 候選 track
                thickness = 2
            
            # 繪製 track 的上一幀位置
            cv2.circle(img_draw, (int(last_x), int(last_y)), 8, color, thickness)
            cv2.putText(img_draw, f"T{track_id}", 
                       (int(last_x) + 10, int(last_y) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # 繪製預測位置
            cv2.drawMarker(img_draw, (int(pred_x), int(pred_y)), color,
                          cv2.MARKER_CROSS, 12, 2)
            
            # 繪製連線（從預測位置到 detection）
            cv2.line(img_draw, (int(pred_x), int(pred_y)), 
                    (int(det_x), int(det_y)), color, 1, cv2.LINE_AA)
            
            # 在連線中間顯示分數
            mid_x = int((pred_x + det_x) / 2)
            mid_y = int((pred_y + det_y) / 2)
            cv2.putText(img_draw, f"{score:.1f}", 
                       (mid_x, mid_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        # 顯示在 canvas
        self.display_image_on_canvas(img_draw)
    
    def display_image_on_canvas(self, image):
        """在 canvas 上顯示圖片"""
        canvas_width = self.image_canvas.winfo_width()
        canvas_height = self.image_canvas.winfo_height()
        
        if canvas_width <= 1:
            canvas_width = 800
        if canvas_height <= 1:
            canvas_height = 600
        
        h, w = image.shape[:2]
        scale = min(canvas_width / w, canvas_height / h)
        
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        img_resized = cv2.resize(image, (new_w, new_h))
        
        img_pil = Image.fromarray(img_resized)
        photo = ImageTk.PhotoImage(img_pil)
        
        self.image_canvas.delete("all")
        self.image_canvas.image = photo
        self.image_canvas.create_image(canvas_width//2, canvas_height//2, image=photo)
    
    def display_track_details(self, record: MatchingRecord):
        """顯示 Track 的詳情"""
        # 清空現有內容
        for widget in self.details_frame.winfo_children():
            widget.destroy()
        
        # Track 資訊
        info_frame = ttk.LabelFrame(self.details_frame, text="Track 資訊", padding=10)
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        info_text = f"""Track ID: {record.track_id}
Frame {record.last_frame_id} → Frame {record.frame_id}

上一幀位置: ({record.last_position[0]:.1f}, {record.last_position[1]:.1f})
預測位置: ({record.predicted_position[0]:.1f}, {record.predicted_position[1]:.1f})
移動平均距離: {record.movement_average_distance if record.movement_average_distance else 'N/A'} px
局部光流: ({record.local_flow[0]:.2f}, {record.local_flow[1]:.2f})
搜尋半徑: {record.search_radius} px"""
        
        ttk.Label(info_frame, text=info_text, font=('Courier', 9), 
                 justify=tk.LEFT).pack()
        
        # 候選列表
        if len(record.candidates) > 0:
            cand_frame = ttk.LabelFrame(self.details_frame, 
                                       text=f"候選 Detections ({len(record.candidates)} 個)", 
                                       padding=10)
            cand_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
            
            # 表格
            tree = ttk.Treeview(cand_frame, 
                               columns=('ID', '位置', '距離分', '外觀分', '總分'),
                               show='headings',
                               height=min(15, len(record.candidates)))
            
            tree.heading('ID', text='ID')
            tree.heading('位置', text='位置')
            tree.heading('距離分', text='距離分')
            tree.heading('外觀分', text='外觀分')
            tree.heading('總分', text='總分')
            
            tree.column('ID', width=50)
            tree.column('位置', width=100)
            tree.column('距離分', width=80)
            tree.column('外觀分', width=80)
            tree.column('總分', width=80)
            
            # 排序候選
            sorted_candidates = sorted(record.candidates, 
                                      key=lambda c: c.total_score, 
                                      reverse=True)
            
            for candidate in sorted_candidates:
                cx, cy = candidate.position
                matched_mark = "✓" if candidate.detection_idx == record.matched_idx else ""
                
                tree.insert('', 'end', values=(
                    f"{candidate.detection_idx} {matched_mark}",
                    f"({cx:.0f}, {cy:.0f})",
                    f"{candidate.distance_score:.1f}",
                    f"{candidate.appearance_score:.1f}",
                    f"{candidate.total_score:.1f}"
                ))
            
            tree.pack(fill=tk.BOTH, expand=True)
            
            # 詳細資訊
            detail_frame = ttk.Frame(self.details_frame)
            detail_frame.pack(fill=tk.X, padx=5, pady=5)
            
            ttk.Label(detail_frame, text="選擇候選查看詳情:", 
                     font=('Arial', 10, 'bold')).pack(anchor=tk.W)
            
            detail_text_widget = tk.Text(detail_frame, height=8, width=50)
            detail_text_widget.pack(fill=tk.X)
            
            def on_select(event):
                selection = tree.selection()
                if selection:
                    item = tree.item(selection[0])
                    id_str = item['values'][0]
                    det_id = int(id_str.split()[0])
                    
                    for candidate in record.candidates:
                        if candidate.detection_idx == det_id:
                            detail_text = f"""Detection {candidate.detection_idx} 詳細資訊:

距離分數: {candidate.distance_score:.2f}
  - 與預測位置距離: {candidate.distance_px:.1f} px

外觀分數: {candidate.appearance_score:.2f}
  - Embedding 相似度: {candidate.embedding_similarity:.2f}
  - Area 相似度: {candidate.area_similarity:.2f}

總分: {candidate.total_score:.2f}
"""
                            detail_text_widget.delete('1.0', tk.END)
                            detail_text_widget.insert('1.0', detail_text)
                            break
            
            tree.bind('<<TreeviewSelect>>', on_select)
        else:
            ttk.Label(self.details_frame, text="搜尋半徑內無候選 detection",
                     font=('Arial', 12)).pack(pady=20)
    
    def display_detection_details(self, det_idx: int):
        """顯示 Detection 的詳情"""
        # 清空現有內容
        for widget in self.details_frame.winfo_children():
            widget.destroy()
        
        if self.current_frame not in self.detection_to_tracks:
            return
        if det_idx not in self.detection_to_tracks[self.current_frame]:
            return
        
        tracks_data = self.detection_to_tracks[self.current_frame][det_idx]
        
        # Detection 資訊
        info_frame = ttk.LabelFrame(self.details_frame, text="Detection 資訊", padding=10)
        info_frame.pack(fill=tk.X, padx=5, pady=5)
        
        # 取得 detection 位置
        if tracks_data:
            _, _, candidate = tracks_data[0]
            det_x, det_y = candidate.position
            
            # 檢查是否被匹配
            matched_by = []
            for track_id, _, _ in tracks_data:
                if track_id in self.matching_records[self.current_frame]:
                    record = self.matching_records[self.current_frame][track_id]
                    if record.matched_idx == det_idx:
                        matched_by.append(track_id)
            
            info_text = f"""Detection ID: {det_idx}
Frame: {self.current_frame}
位置: ({det_x:.1f}, {det_y:.1f})
被考慮的 Tracks: {len(tracks_data)} 個
匹配狀態: {'已匹配 Track ' + str(matched_by[0]) if matched_by else '未匹配'}"""
            
            ttk.Label(info_frame, text=info_text, font=('Courier', 9), 
                     justify=tk.LEFT).pack()
        
        # Tracks 列表
        tracks_frame = ttk.LabelFrame(self.details_frame, 
                                     text=f"考慮此 Detection 的 Tracks ({len(tracks_data)} 個)", 
                                     padding=10)
        tracks_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 表格
        tree = ttk.Treeview(tracks_frame, 
                           columns=('Track', '距離分', '外觀分', '總分', '狀態'),
                           show='headings',
                           height=min(15, len(tracks_data)))
        
        tree.heading('Track', text='Track ID')
        tree.heading('距離分', text='距離分')
        tree.heading('外觀分', text='外觀分')
        tree.heading('總分', text='總分')
        tree.heading('狀態', text='狀態')
        
        tree.column('Track', width=80)
        tree.column('距離分', width=80)
        tree.column('外觀分', width=80)
        tree.column('總分', width=80)
        tree.column('狀態', width=80)
        
        for track_id, score, candidate in tracks_data:
            # 檢查是否匹配
            is_matched = False
            if track_id in self.matching_records[self.current_frame]:
                record = self.matching_records[self.current_frame][track_id]
                is_matched = (record.matched_idx == det_idx)
            
            status = "✓ 已匹配" if is_matched else ""
            
            tree.insert('', 'end', values=(
                f"Track {track_id}",
                f"{candidate.distance_score:.1f}",
                f"{candidate.appearance_score:.1f}",
                f"{candidate.total_score:.1f}",
                status
            ))
        
        tree.pack(fill=tk.BOTH, expand=True)
        
        # 詳細資訊
        detail_frame = ttk.Frame(self.details_frame)
        detail_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(detail_frame, text="選擇 Track 查看詳情:", 
                 font=('Arial', 10, 'bold')).pack(anchor=tk.W)
        
        detail_text_widget = tk.Text(detail_frame, height=10, width=50)
        detail_text_widget.pack(fill=tk.X)
        
        def on_select(event):
            selection = tree.selection()
            if selection:
                item = tree.item(selection[0])
                track_str = item['values'][0]
                track_id = int(track_str.split()[1])
                
                # 找到對應的 candidate
                for tid, _, candidate in tracks_data:
                    if tid == track_id:
                        # 取得 track 的資訊
                        if track_id in self.matching_records[self.current_frame]:
                            record = self.matching_records[self.current_frame][track_id]
                            
                            detail_text = f"""Track {track_id} 詳細資訊:

上一幀位置: ({record.last_position[0]:.1f}, {record.last_position[1]:.1f})
預測位置: ({record.predicted_position[0]:.1f}, {record.predicted_position[1]:.1f})
搜尋半徑: {record.search_radius} px

對 Detection {det_idx} 的評分:
距離分數: {candidate.distance_score:.2f}
  - 與預測位置距離: {candidate.distance_px:.1f} px

外觀分數: {candidate.appearance_score:.2f}
  - Embedding 相似度: {candidate.embedding_similarity:.2f}
  - Area 相似度: {candidate.area_similarity:.2f}

總分: {candidate.total_score:.2f}

匹配狀態: {'✓ 此 Track 選擇了這個 Detection' if record.matched_idx == det_idx else '✗ 此 Track 未選擇這個 Detection'}
"""
                            detail_text_widget.delete('1.0', tk.END)
                            detail_text_widget.insert('1.0', detail_text)
                        break
        
        tree.bind('<<TreeviewSelect>>', on_select)

def main():
    root = tk.Tk()
    app = MatchingVisualizer(root)
    root.mainloop()

if __name__ == "__main__":
    main()
    
# python matching_visualizer.py 