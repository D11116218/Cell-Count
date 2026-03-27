"""
細胞追蹤 3D 整合可視化工具（使用 Napari）

整合三種視覺化：
1. Image Stack (2D 原始圖片堆疊)
2. Surface Layer (3D 圓柱體/膠囊體軌跡)
3. Points Layer (球體，代表每條 track 的起始點)

從 trajectory_data.json 讀取追蹤結果，進行 3D 可視化
"""

import cv2
import numpy as np
import json
from pathlib import Path
import napari
from typing import Tuple, Optional, List
from math import ceil


class CellVisualizer3D:
    """細胞追蹤 3D 可視化器"""
    
    # 軌跡顏色 palette（與 tracker 保持一致）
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
    
    # 柔和彩色系 - 擴展到 50 色
    PASTEL_COLORS = [
        # 原始 10 色
        [1.0, 0.7, 0.7, 1.0],   # 淡珊瑚紅
        [0.7, 1.0, 0.8, 1.0],   # 淡薄荷綠
        [0.7, 0.85, 1.0, 1.0],  # 淡天藍
        [1.0, 1.0, 0.7, 1.0],   # 淡檸檬黃
        [1.0, 0.8, 1.0, 1.0],   # 淡薰衣草
        [0.7, 0.95, 0.95, 1.0], # 淡青色
        [1.0, 0.85, 0.7, 1.0],  # 淡杏桃色
        [0.85, 0.7, 1.0, 1.0],  # 淡紫羅蘭
        [0.7, 0.9, 1.0, 1.0],   # 淡嬰兒藍
        [1.0, 0.75, 0.85, 1.0], # 淡玫瑰粉
        [0.9, 0.7, 0.75, 1.0],  # 淡粉紅
        [0.7, 0.9, 0.75, 1.0],  # 淡青綠
        [0.85, 0.75, 1.0, 1.0], # 淡紫丁香
        [1.0, 0.9, 0.7, 1.0],   # 淡奶油黃
        [0.75, 1.0, 0.85, 1.0], # 淡翡翠綠
        [0.95, 0.7, 0.85, 1.0], # 淡櫻花粉
        [0.7, 0.85, 0.9, 1.0],  # 淡冰藍
        [1.0, 0.85, 0.85, 1.0], # 淡蜜桃色
        [0.8, 0.7, 0.95, 1.0],  # 淡紫藤色
        [0.7, 1.0, 0.9, 1.0],   # 淡薄荷奶綠
        [1.0, 0.75, 0.75, 1.0], # 淡橘粉
        [0.75, 0.85, 1.0, 1.0], # 淡晴空藍
        [0.95, 0.95, 0.7, 1.0], # 淡香草黃
        [0.85, 1.0, 0.75, 1.0], # 淡青檸綠
        [1.0, 0.7, 0.9, 1.0],   # 淡芭比粉
        [0.7, 0.8, 1.0, 1.0],   # 淡矢車菊藍
        [0.9, 0.85, 0.7, 1.0],  # 淡駝色
        [0.75, 1.0, 0.75, 1.0], # 淡青草綠
        [1.0, 0.8, 0.9, 1.0],   # 淡芙蓉粉
        [0.8, 0.9, 1.0, 1.0],   # 淡天際藍
        [0.7, 0.95, 0.85, 1.0], # 淡水鴨綠
        [1.0, 0.9, 0.8, 1.0],   # 淡杏仁色
        [0.9, 0.75, 1.0, 1.0],  # 淡蘭花紫
        [0.8, 1.0, 0.8, 1.0],   # 淡抹茶綠
        [1.0, 0.85, 0.75, 1.0], # 淡珊瑚橘
        [0.75, 0.9, 1.0, 1.0],  # 淡粉藍
        [0.95, 0.8, 0.7, 1.0],  # 淡肉桂色
        [0.7, 1.0, 0.95, 1.0],  # 淡湖水綠
        [1.0, 0.75, 0.95, 1.0], # 淡桃花粉
        [0.85, 0.85, 1.0, 1.0], # 淡紫羅蘭
        [0.95, 1.0, 0.7, 1.0],  # 淡鵝黃
        [0.75, 0.95, 1.0, 1.0], # 淡海天藍
        [1.0, 0.8, 0.75, 1.0],  # 淡鮭魚粉
        [0.8, 0.75, 1.0, 1.0],  # 淡長春花紫
        [0.7, 1.0, 0.85, 1.0],  # 淡碧綠
        [1.0, 0.95, 0.75, 1.0], # 淡米黃
        [0.85, 0.7, 0.9, 1.0],  # 淡梅子紫
        [0.75, 1.0, 0.9, 1.0],  # 淡綠松石
        [1.0, 0.9, 0.85, 1.0],  # 淡杏色
        [0.9, 0.8, 1.0, 1.0],   # 淡紫水晶
    ]
    
    
    @staticmethod
    def generate_pastel_colors(n: int) -> list:
        """
        自動生成任意數量的柔和粉彩色
        
        使用 HSV 色彩空間均勻分佈色相，固定高明度和低飽和度
        
        Args:
            n: 需要的顏色數量
            
        Returns:
            顏色列表 [[r, g, b, a], ...]
        """
        import colorsys
        colors = []
        
        for i in range(n):
            # 均勻分佈色相 (0-360度)
            hue = i / n
            # 低飽和度 (0.3-0.5)
            saturation = 0.3 + (i % 5) * 0.05
            # 高明度 (0.85-0.95)
            value = 0.85 + (i % 3) * 0.05
            
            # HSV 轉 RGB
            r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
            colors.append([r, g, b, 1.0])
        
        return colors
    
    @staticmethod
    def generate_distinct_colors(n: int) -> list:
        """
        自動生成視覺上易於區分的顏色
        
        使用黃金角度分佈確保相鄰顏色差異最大化
        
        Args:
            n: 需要的顏色數量
            
        Returns:
            顏色列表 [[r, g, b, a], ...]
        """
        import colorsys
        colors = []
        
        # 黃金角度 (137.5度)
        golden_angle = 137.508
        
        for i in range(n):
            # 使用黃金角度分佈，確保相鄰顏色差異大
            hue = (i * golden_angle / 360) % 1.0
            # 中等飽和度 (0.5-0.7)
            saturation = 0.5 + (i % 3) * 0.1
            # 中高明度 (0.7-0.9)
            value = 0.7 + (i % 3) * 0.1
            
            # HSV 轉 RGB
            r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
            colors.append([r, g, b, 1.0])
        
        return colors
    
    
    @staticmethod
    def get_color_palette(palette_name: str = 'bright', n_colors: int = None):
        """
        獲取指定的配色方案
        
        Args:
            palette_name: 配色方案名稱
                - 'bright': 鮮豔飽和色（預設）
                - 'pastel': 柔和粉彩色
                - 'auto_pastel': 自動生成柔和色（需指定 n_colors）
                - 'auto_distinct': 自動生成易區分色（需指定 n_colors）
            n_colors: 顏色數量（僅用於 auto_* 方案）
        
        Returns:
            顏色列表
        """
        # 預定義配色
        palettes = {
            'bright': CellVisualizer3D.TRACK_COLORS,
            'pastel': CellVisualizer3D.PASTEL_COLORS
        }
        
        # 自動生成配色
        if palette_name.startswith('auto_'):
            if n_colors is None:
                print(f"⚠️ auto_* 配色方案需要指定 n_colors 參數")
                return palettes['bright']
            
            print(f"自動生成 {n_colors} 個顏色...")
            
            if palette_name == 'auto_pastel':
                return CellVisualizer3D.generate_pastel_colors(n_colors)
            elif palette_name == 'auto_distinct':
                return CellVisualizer3D.generate_distinct_colors(n_colors)
            else:
                print(f"⚠️ 未知自動配色方案 '{palette_name}'")
                return palettes['bright']
        
        # 使用預定義配色
        if palette_name not in palettes:
            print(f"⚠️ 未知配色方案 '{palette_name}'，使用預設 'bright'")
            print(f"   可用方案: {list(palettes.keys())} + auto_pastel, auto_distinct")
            return palettes['bright']
        
        colors = palettes[palette_name]
        
        # 如果指定了顏色數量且當前配色不足，循環使用
        if n_colors and n_colors > len(colors):
            print(f"⚠️ 需要 {n_colors} 色，但 '{palette_name}' 只有 {len(colors)} 色")
            print(f"   建議使用 'auto_{palette_name.split('_')[0]}' 自動生成")
        
        return colors
    
    @staticmethod
    def create_cylinder_mesh(point1: np.ndarray, 
                            point2: np.ndarray, 
                            radius: float = 1.0, 
                            resolution: int = 12) -> Tuple[np.ndarray, np.ndarray]:
        """
        在兩點間生成圓柱體 mesh
        
        Args:
            point1: 起點 (z, y, x)
            point2: 終點 (z, y, x)
            radius: 圓柱半徑
            resolution: 圓周分割數（越大越圓滑）
            
        Returns:
            vertices: (N, 3) 頂點陣列
            faces: (M, 3) 三角面索引陣列
        """
        p1 = np.array(point1, dtype=float)
        p2 = np.array(point2, dtype=float)
        
        # 計算圓柱軸向量
        axis = p2 - p1
        length = np.linalg.norm(axis)
        
        if length < 1e-6:
            return np.array([]), np.array([])
        
        axis = axis / length
        
        # 找一個垂直於軸的向量
        if abs(axis[0]) < 0.9:
            perpendicular = np.cross(axis, [1, 0, 0])
        else:
            perpendicular = np.cross(axis, [0, 1, 0])
        
        perpendicular = perpendicular / np.linalg.norm(perpendicular)
        
        # 第二個垂直向量
        perpendicular2 = np.cross(axis, perpendicular)
        perpendicular2 = perpendicular2 / np.linalg.norm(perpendicular2)
        
        # 生成頂點
        vertices = []
        
        # 底圓和頂圓的頂點
        for i in range(resolution):
            angle = 2 * np.pi * i / resolution
            offset = radius * (np.cos(angle) * perpendicular + 
                             np.sin(angle) * perpendicular2)
            
            vertices.append(p1 + offset)  # 底圓
            vertices.append(p2 + offset)  # 頂圓
        
        vertices = np.array(vertices)
        
        # 生成面
        faces = []
        for i in range(resolution):
            next_i = (i + 1) % resolution
            
            # 側面（兩個三角形）
            v1 = 2 * i
            v2 = 2 * i + 1
            v3 = 2 * next_i
            v4 = 2 * next_i + 1
            
            faces.append([v1, v2, v3])
            faces.append([v3, v2, v4])
        
        faces = np.array(faces)
        
        return vertices, faces
    
    @staticmethod
    def create_sphere_mesh(center: np.ndarray, 
                          radius: float = 1.0, 
                          resolution: int = 12) -> Tuple[np.ndarray, np.ndarray]:
        """
        在指定位置生成球體 mesh
        
        Args:
            center: 球心位置 (z, y, x)
            radius: 球體半徑
            resolution: 分割數（緯度和經度）
            
        Returns:
            vertices: (N, 3) 頂點陣列
            faces: (M, 3) 三角面索引陣列
        """
        vertices = []
        
        # 生成球面頂點（使用球座標）
        for i in range(resolution + 1):
            theta = np.pi * i / resolution  # 緯度角 [0, π]
            for j in range(resolution):
                phi = 2 * np.pi * j / resolution  # 經度角 [0, 2π]
                
                x = radius * np.sin(theta) * np.cos(phi)
                y = radius * np.sin(theta) * np.sin(phi)
                z = radius * np.cos(theta)
                
                vertices.append(center + np.array([z, y, x]))
        
        vertices = np.array(vertices)
        
        # 生成面
        faces = []
        for i in range(resolution):
            for j in range(resolution):
                # 當前四邊形的四個頂點索引
                v1 = i * resolution + j
                v2 = i * resolution + (j + 1) % resolution
                v3 = (i + 1) * resolution + j
                v4 = (i + 1) * resolution + (j + 1) % resolution
                
                # 分成兩個三角形
                if i < resolution:  # 避免最後一圈重複
                    faces.append([v1, v2, v3])
                    faces.append([v3, v2, v4])
        
        faces = np.array(faces)
        
        return vertices, faces
    
    @staticmethod
    def create_track_mesh(trajectory_points: List[np.ndarray],
                         radius: float = 1.0,
                         resolution: int = 12,
                         add_spheres: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """
        為一條完整軌跡創建 mesh（圓柱體連接 + 可選端點球體）
        
        Args:
            trajectory_points: 軌跡點列表 [(z, y, x), ...]
            radius: 圓柱/球體半徑
            resolution: mesh 分割精細度
            add_spheres: 是否在端點加入球體（膠囊效果）
            
        Returns:
            vertices: (N, 3) 頂點陣列
            faces: (M, 3) 三角面索引陣列
        """
        if len(trajectory_points) < 2:
            return np.array([]), np.array([])
        
        all_vertices = []
        all_faces = []
        vertex_offset = 0
        
        # 1. 生成連接各點的圓柱
        for i in range(len(trajectory_points) - 1):
            vertices, faces = CellVisualizer3D.create_cylinder_mesh(
                trajectory_points[i],
                trajectory_points[i + 1],
                radius=radius,
                resolution=resolution
            )
            
            if len(vertices) > 0:
                all_vertices.append(vertices)
                all_faces.append(faces + vertex_offset)
                vertex_offset += len(vertices)
        
        # 2. 可選：在起點和終點加入球體（膠囊效果）
        if add_spheres:
            # 起點球體
            vertices, faces = CellVisualizer3D.create_sphere_mesh(
                trajectory_points[0],
                radius=radius,
                resolution=resolution
            )
            if len(vertices) > 0:
                all_vertices.append(vertices)
                all_faces.append(faces + vertex_offset)
                vertex_offset += len(vertices)
            
            # 終點球體
            vertices, faces = CellVisualizer3D.create_sphere_mesh(
                trajectory_points[-1],
                radius=radius,
                resolution=resolution
            )
            if len(vertices) > 0:
                all_vertices.append(vertices)
                all_faces.append(faces + vertex_offset)
                vertex_offset += len(vertices)
        
        # 合併所有 mesh
        if all_vertices:
            combined_vertices = np.vstack(all_vertices)
            combined_faces = np.vstack(all_faces)
            return combined_vertices, combined_faces
        else:
            return np.array([]), np.array([])
    
    def __init__(self, trajectory_path: str):
        """
        初始化可視化器
        
        Args:
            trajectory_path: trajectory_data.json 路徑
        """
        self.trajectory_path = Path(trajectory_path)
        
        if not self.trajectory_path.exists():
            raise FileNotFoundError(f"找不到追蹤檔案: {trajectory_path}")
        
        # 載入追蹤數據
        with open(self.trajectory_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        
        self.tracks = self.data['tracks']
        self.metadata = self.data['metadata']
        
        # 從 metadata 讀取圖片相關資訊
        self.images = None
        self.image_dir = Path(self.metadata['image_dir']) if 'image_dir' in self.metadata else None
        
        print(f"✓ 已載入追蹤檔案: {self.trajectory_path}")
        print(f"  總幀數: {self.metadata['total_frames']}")
        print(f"  總軌跡數: {self.metadata['total_tracks']}")
        if self.image_dir:
            print(f"  圖片目錄: {self.image_dir}")
    
    def load_image_stack(self) -> Optional[np.ndarray]:
        """
        從 JSON metadata 載入圖片序列為 3D 堆疊
        
        Returns:
            image_stack: (T, H, W) 或 (T, H, W, C) numpy array，若失敗則回傳 None
        """
        if 'image_files' not in self.metadata:
            print(f"⚠️ JSON 中沒有 'image_files' 欄位")
            return None
        
        image_files = [Path(f) for f in self.metadata['image_files']]
        
        if not image_files:
            print(f"⚠️ image_files 列表為空")
            return None
        
        print(f"載入 {len(image_files)} 張圖片...")
        
        # 載入第一張確定尺寸和類型
        first_img = cv2.imread(str(image_files[0]), cv2.IMREAD_UNCHANGED)
        
        if first_img is None:
            print(f"⚠️ 無法載入第一張圖片: {image_files[0]}")
            return None
        
        if len(first_img.shape) == 3:
            # 彩色圖
            stack = np.zeros((len(image_files), first_img.shape[0], 
                            first_img.shape[1], first_img.shape[2]), 
                           dtype=first_img.dtype)
        else:
            # 灰階圖
            stack = np.zeros((len(image_files), first_img.shape[0], 
                            first_img.shape[1]), 
                           dtype=first_img.dtype)
        
        stack[0] = first_img
        
        # 載入剩餘圖片
        for i, img_file in enumerate(image_files[1:], start=1):
            img = cv2.imread(str(img_file), cv2.IMREAD_UNCHANGED)
            if img is None:
                print(f"⚠️ 無法載入: {img_file}")
                continue
            stack[i] = img
            
            if (i + 1) % 50 == 0:
                print(f"  已載入 {i + 1}/{len(image_files)}...")
        
        print(f"✓ 圖片堆疊載入完成")
        print(f"  形狀: {stack.shape}")
        print(f"  記憶體: {stack.nbytes / 1024 / 1024:.1f} MB")
        
        return stack
    
    @staticmethod
    def find_best_focus_frame(frames, focus_metric='laplacian'):
        """
        找到對焦分數最高的 frame
        
        Args:
            frames: frame 列表
            focus_metric: 對焦分數類型 ('laplacian' 或 'tenengrad')
            
        Returns:
            best_frame: 對焦分數最高的 frame，若都沒有則回傳 None
        """
        best_frame = None
        best_score = -float('inf')
        
        metric_key = f'focus_{focus_metric}'
        
        for frame in frames:
            if not frame['has_detection']:
                continue
            
            # 檢查是否有對焦分數
            if metric_key not in frame:
                continue
            
            score = frame[metric_key]
            
            if score > best_score:
                best_score = score
                best_frame = frame
        
        return best_frame
    
    @staticmethod
    def split_sphere_with_randomness(center_x, center_y, frame_id, max_width, max_height, 
                                     split_threshold, position_noise_ratio=0.075, 
                                     diameter_alpha=10, z_scale=1.0):
        """
        拆分矩形bbox的大球體為多個小球體，加入隨機性（向量化優化版本）
        
        Args:
            center_x, center_y: 原始中心座標
            frame_id: Z軸座標（frame編號）
            max_width, max_height: 該track的最大寬度和高度
            split_threshold: 拆分閾值
            position_noise_ratio: 位置擾動比例（相對於grid_spacing）
            diameter_alpha: Dirichlet分佈的alpha參數，控制直徑變化程度
            z_scale: Z軸縮放比例（將frame_id轉換為實際物理距離，單位：pixel）
            
        Returns:
            positions: (N, 3) array of sphere positions [z, y, x] (Napari 坐標系)
            sizes: (N,) array of sphere diameters
        """
        max_edge = max(max_width, max_height)
        
        # 計算實際的 Z 座標（統一使用 z_scale）
        z_coord = frame_id * z_scale
        
        # 判斷是否需要拆分
        if max_edge <= split_threshold:
            # 不需要拆分，返回單個球體 (z, y, x)
            return np.array([[z_coord, center_y, center_x]]), np.array([max_edge])
        
        # 需要拆分 - 計算分割數量
        num_splits_width = ceil(max_width / split_threshold)
        num_splits_height = ceil(max_height / split_threshold)
        total_spheres = num_splits_width * num_splits_height
        
        # 計算每個小球的間隔和平均直徑
        grid_spacing_width = max_width / num_splits_width
        grid_spacing_height = max_height / num_splits_height
        avg_diameter = (grid_spacing_width + grid_spacing_height) / 2
        
        # 使用Dirichlet分佈生成直徑分配
        alpha_params = np.full(total_spheres, diameter_alpha)
        diameter_proportions = np.random.dirichlet(alpha_params)
        total_diameter = avg_diameter * total_spheres
        sizes = diameter_proportions * total_diameter
        
        # 計算位置擾動的幅度
        noise_scale_x = grid_spacing_width * position_noise_ratio
        noise_scale_y = grid_spacing_height * position_noise_ratio
        
        # 計算起始偏移（讓球心均勻分布在原始center周圍）
        start_offset_x = -(max_width - grid_spacing_width) / 2
        start_offset_y = -(max_height - grid_spacing_height) / 2
        
        # 向量化生成網格位置
        i_indices = np.arange(num_splits_width)
        j_indices = np.arange(num_splits_height)
        i_grid, j_grid = np.meshgrid(i_indices, j_indices, indexing='ij')
        i_flat = i_grid.ravel()
        j_flat = j_grid.ravel()
        
        # 計算網格位置（相對於原始中心的偏移）
        offset_x = start_offset_x + i_flat * grid_spacing_width
        offset_y = start_offset_y + j_flat * grid_spacing_height
        
        # 計算網格絕對位置
        grid_x = center_x + offset_x
        grid_y = center_y + offset_y
        
        # 向量化計算往中心靠攏的隨機擾動
        positive_noise_x = np.random.uniform(0, noise_scale_x, total_spheres)
        negative_noise_x = np.random.uniform(-noise_scale_x, 0, total_spheres)
        positive_noise_y = np.random.uniform(0, noise_scale_y, total_spheres)
        negative_noise_y = np.random.uniform(-noise_scale_y, 0, total_spheres)
        
        # 根據位置選擇對應的擾動
        noise_x = np.where(grid_x < center_x, positive_noise_x,
                          np.where(grid_x > center_x, negative_noise_x, 0))
        noise_y = np.where(grid_y < center_y, positive_noise_y,
                          np.where(grid_y > center_y, negative_noise_y, 0))
        
        # 最終位置
        new_center_x = grid_x + noise_x
        new_center_y = grid_y + noise_y
        z_coords = np.full(total_spheres, z_coord)
        
        # Napari 使用 (z, y, x) 坐標系
        positions = np.column_stack([z_coords, new_center_y, new_center_x])
        
        return positions, sizes
    
    def extract_sphere_data(self, split_threshold=25, position_noise_ratio=0.075, 
                           diameter_alpha=10, min_frames=3, z_scale=1.0, focus_metric='laplacian'):
        """
        提取每個track中對焦分數最高的點，並根據該點的bbox大小繪製球體
        
        Args:
            split_threshold: 拆分閾值，當bbox邊長超過此值時進行拆分
            position_noise_ratio: 位置擾動比例（預設7.5%）
            diameter_alpha: Dirichlet分佈的alpha參數（預設10）
            min_frames: 最小frame數量閾值，少於此數的軌跡會被跳過（預設3）
            z_scale: Z軸縮放比例（將frame_id轉換為實際物理距離，單位：pixel）
            focus_metric: 對焦分數類型 ('laplacian' 或 'tenengrad')
            
        Returns:
            positions: (N, 3) array of [z, y, x] coordinates
            sizes: (N,) array of sphere diameters
            colors: (N, 4) array of RGBA colors (all white)
            count_stats: dict with counting statistics
        """
        # 預先過濾有效軌跡
        valid_tracks = [track for track in self.tracks if len(track['frames']) >= min_frames]
        
        # 統計資訊
        total_tracks = len(self.tracks)
        filtered_tracks = total_tracks - len(valid_tracks)
        
        positions_list = []
        sizes_list = []
        split_count = 0
        max_spheres_per_track = 0
        fallback_count = 0  # 沒有對焦分數而使用 fallback 的軌跡數
        focus_scores = []  # 收集對焦分數用於統計
        
        # 新增：記錄每個 frame 的統計
        track_count_per_frame = {}  # 每個 frame 有幾條 track
        sphere_count_per_frame = {}  # 每個 frame 有幾個球體
        
        for track in valid_tracks:
            frames = track['frames']
            
            if len(frames) == 0:
                continue
            
            # 找到對焦分數最高的 frame
            best_focus_frame = self.find_best_focus_frame(frames, focus_metric)
            
            # Fallback: 如果沒有對焦分數，使用第一個有 detection 的 frame
            if best_focus_frame is None:
                fallback_count += 1
                for frame in frames:
                    if frame['has_detection']:
                        best_focus_frame = frame
                        break
            else:
                # 記錄對焦分數用於統計
                metric_key = f'focus_{focus_metric}'
                if metric_key in best_focus_frame:
                    focus_scores.append(best_focus_frame[metric_key])
            
            # 如果還是沒有 frame，跳過這個 track
            if best_focus_frame is None:
                continue
            
            # 取得該 frame 的資訊
            center = best_focus_frame['center']  # [x, y]
            frame_id = best_focus_frame['frame_id']
            bbox = best_focus_frame['bbox']  # [x, y, width, height]
            
            # 計算球體直徑：該 frame 的 bbox 寬高平均值
            bbox_width = bbox[2]
            bbox_height = bbox[3]
            avg_diameter = (bbox_width + bbox_height) / 2
            
            # 拆分球體（如果需要），並加入隨機性
            positions, sizes = self.split_sphere_with_randomness(
                center[0], center[1], frame_id,
                bbox_width, bbox_height,  # 使用該點的實際 bbox 尺寸
                split_threshold,
                position_noise_ratio,
                diameter_alpha,
                z_scale
            )
            
            num_spheres = len(positions)
            if num_spheres > 1:
                split_count += 1
                max_spheres_per_track = max(max_spheres_per_track, num_spheres)
            
            positions_list.append(positions)
            sizes_list.append(sizes)
            
            # 記錄統計：每個 frame 的 track 數和球體數
            track_count_per_frame[frame_id] = track_count_per_frame.get(frame_id, 0) + 1
            sphere_count_per_frame[frame_id] = sphere_count_per_frame.get(frame_id, 0) + num_spheres
        
        # 高效合併結果
        if positions_list:
            positions_array = np.vstack(positions_list)
            sizes_array = np.concatenate(sizes_list)
        else:
            positions_array = np.array([]).reshape(0, 3)
            sizes_array = np.array([])
        
        # 所有球體使用白色
        colors_array = np.ones((len(positions_array), 4))  # RGBA: (1, 1, 1, 1) = 白色
        
        # 計算累計數組
        total_frames = self.metadata['total_frames']
        
        # 軌跡累計
        track_counts = np.zeros(total_frames, dtype=int)
        for frame_id, count in track_count_per_frame.items():
            track_counts[frame_id] = count
        cumulative_tracks = np.cumsum(track_counts)
        
        # 球體累計
        sphere_counts = np.zeros(total_frames, dtype=int)
        for frame_id, count in sphere_count_per_frame.items():
            sphere_counts[frame_id] = count
        cumulative_spheres = np.cumsum(sphere_counts)
        
        # 彙整統計資料
        count_stats = {
            'cumulative_tracks': cumulative_tracks,
            'cumulative_spheres': cumulative_spheres,
            'total_tracks': len(valid_tracks),
            'total_spheres': sum(sphere_count_per_frame.values()) if sphere_count_per_frame else 0,
        }
        
        # 打印統計資訊
        total_spheres = len(positions_array)
        
        print(f"\n【起點球體統計】")
        print(f"對焦分數類型: focus_{focus_metric}")
        print(f"\n軌跡過濾:")
        print(f"  總tracks數: {total_tracks}")
        print(f"  被過濾的短軌跡 (< {min_frames} frames): {filtered_tracks}")
        print(f"  有效的長軌跡 (>= {min_frames} frames): {len(valid_tracks)}")
        if total_tracks > 0:
            print(f"  過濾比例: {filtered_tracks/total_tracks*100:.1f}%")
        
        # 對焦分數統計
        if focus_scores:
            print(f"\n對焦分數統計 (focus_{focus_metric}):")
            print(f"  最小值: {min(focus_scores):.2f}")
            print(f"  最大值: {max(focus_scores):.2f}")
            print(f"  平均值: {np.mean(focus_scores):.2f}")
            print(f"  標準差: {np.std(focus_scores):.2f}")
        
        if fallback_count > 0:
            print(f"\n⚠️  警告: {fallback_count} 條軌跡沒有對焦分數，已使用第一個點作為 fallback")
        
        print(f"\n拆分統計:")
        print(f"  需要拆分的tracks: {split_count}")
        print(f"  生成的總球體數: {total_spheres}")
        if len(valid_tracks) > 0:
            print(f"  平均每track球體數: {total_spheres/len(valid_tracks):.2f}")
        print(f"  單一track最多球體數: {max_spheres_per_track}")
        
        if total_spheres > 0:
            print(f"\n球體大小統計:")
            print(f"  最小直徑: {sizes_array.min():.2f}")
            print(f"  最大直徑: {sizes_array.max():.2f}")
            print(f"  平均直徑: {sizes_array.mean():.2f}")
        
        print(f"\n計數統計（用於 Overlay）:")
        print(f"  總軌跡數: {count_stats['total_tracks']}")
        print(f"  總球體數: {count_stats['total_spheres']}")
        
        return positions_array, sizes_array, colors_array, count_stats
    
    def create_bounding_box_edges(self, z_scale=1.0, xy_resolution=1.0):
        """
        創建 3D bounding box 的 12 條邊框線（基於圖片尺寸）
        
        Args:
            z_scale: Z 軸縮放比例
            xy_resolution: XY 解析度
            
        Returns:
            edges: list of 12 line segments, each is np.array([[z1,y1,x1], [z2,y2,x2]])
        """
        # 計算邊界
        z_min = 0
        y_min = 0
        x_min = 0
        
        # Z 軸最大值：基於 frame 數量
        z_max = (self.metadata['total_frames'] - 1) * z_scale
        
        # X, Y 最大值：基於圖片尺寸
        if self.images is not None:
            # 如果已載入圖片，使用圖片尺寸
            # images shape: (T, H, W) 或 (T, H, W, C)
            height = self.images.shape[1]
            width = self.images.shape[2]
        else:
            # 如果沒有圖片，從第一個 frame 的 bbox 推算
            # 找出所有檢測點的最大座標
            max_x = 0
            max_y = 0
            for track in self.tracks:
                for frame in track['frames']:
                    if frame['has_detection']:
                        bbox = frame['bbox']  # [x, y, width, height]
                        max_x = max(max_x, bbox[0] + bbox[2])
                        max_y = max(max_y, bbox[1] + bbox[3])
            width = max_x
            height = max_y
        
        y_max = height * xy_resolution
        x_max = width * xy_resolution
        
        print(f"\n【Bounding Box 範圍】")
        print(f"  X: {x_min:.2f} - {x_max:.2f}")
        print(f"  Y: {y_min:.2f} - {y_max:.2f}")
        print(f"  Z: {z_min:.2f} - {z_max:.2f}")
        
        # 創建 12 條邊（Napari 使用 ZYX 座標系）
        edges = []
        
        # 4 條 Z 軸方向的垂直線
        edges.append(np.array([[z_min, y_min, x_min], [z_max, y_min, x_min]]))  # 前左
        edges.append(np.array([[z_min, y_min, x_max], [z_max, y_min, x_max]]))  # 前右
        edges.append(np.array([[z_min, y_max, x_min], [z_max, y_max, x_min]]))  # 後左
        edges.append(np.array([[z_min, y_max, x_max], [z_max, y_max, x_max]]))  # 後右
        
        # 4 條底面的水平線（Z = z_min）
        edges.append(np.array([[z_min, y_min, x_min], [z_min, y_min, x_max]]))  # 前邊
        edges.append(np.array([[z_min, y_min, x_max], [z_min, y_max, x_max]]))  # 右邊
        edges.append(np.array([[z_min, y_max, x_max], [z_min, y_max, x_min]]))  # 後邊
        edges.append(np.array([[z_min, y_max, x_min], [z_min, y_min, x_min]]))  # 左邊
        
        # 4 條頂面的水平線（Z = z_max）
        edges.append(np.array([[z_max, y_min, x_min], [z_max, y_min, x_max]]))  # 前邊
        edges.append(np.array([[z_max, y_min, x_max], [z_max, y_max, x_max]]))  # 右邊
        edges.append(np.array([[z_max, y_max, x_max], [z_max, y_max, x_min]]))  # 後邊
        edges.append(np.array([[z_max, y_max, x_min], [z_max, y_min, x_min]]))  # 左邊
        
        return edges
    
    @staticmethod
    def create_overlay_texts(count_stats, multiplier=59998):
        """
        預先計算每個 frame 的顯示文字
        
        Args:
            count_stats: 包含累計統計的 dict
            multiplier: 總計數量的乘數（預設 59998）
            
        Returns:
            overlay_texts: list of str, 每個 frame 對應一個文字
        """
        cumulative_tracks = count_stats['cumulative_tracks']
        cumulative_spheres = count_stats['cumulative_spheres']
        total_tracks = count_stats['total_tracks']
        total_spheres = count_stats['total_spheres']
        last_frame_idx = len(cumulative_tracks) - 1  # 最後一個 frame 的 index
        
        overlay_texts = []
        
        for frame_idx in range(len(cumulative_tracks)):
            # 累計範圍（軌跡數 ~ 球體數）
            cumulative_min = int(cumulative_tracks[frame_idx])
            cumulative_max = int(cumulative_spheres[frame_idx])
            
            # 只在最後一個 frame 顯示總計範圍
            if frame_idx == last_frame_idx:
                total_min = total_tracks * multiplier
                total_max = total_spheres * multiplier
                total_str = f"{total_min:,} ~ {total_max:,}"
            else:
                total_str = "--"
            
            # 使用清楚的英文標籤
            text = f"Cell Count (cumulative sum): {cumulative_min:,} ~ {cumulative_max:,}\n"
            text += f"Total Cell Count: {total_str}"
            overlay_texts.append(text)
        
        return overlay_texts
    
    def visualize_trajectories_3d(self,
                                  z_spacing: float = 1.0,
                                  xy_resolution: float = 1.0,
                                  point_size: float = 5.0,
                                  show_images: bool = False,
                                  show_trajectories: bool = True,
                                  trajectory_width: float = 2.0,
                                  show_cylinder_tracks: bool = True,
                                  cylinder_radius: float = 2.0,
                                  cylinder_resolution: int = 12,
                                  cylinder_add_spheres: bool = True,
                                  color_palette: str = 'bright',
                                  show_start_spheres: bool = True,
                                  sphere_split_threshold: float = 25.0,
                                  sphere_noise_ratio: float = 0.075,
                                  sphere_alpha: float = 10.0,
                                  sphere_min_frames: int = 3,
                                  sphere_focus_metric: str = 'laplacian',
                                  show_bbox: bool = False,
                                  bbox_color: str = 'yellow',
                                  bbox_width: float = 2.0,
                                  show_sphere_count: bool = False,
                                  count_multiplier: int = 59998,
                                  z_scale: float = 12.575):
        """
        整合式 3D 可視化
        
        Args:
            z_spacing: Z 軸物理間距（μm/frame）
            xy_resolution: XY 解析度（μm/pixel）
            point_size: 檢測點顯示大小
            show_images: 是否顯示原始圖片堆疊（從 JSON metadata 讀取）
            show_trajectories: 是否顯示 2D 軌跡線
            trajectory_width: 2D 軌跡線粗細
            show_cylinder_tracks: 是否顯示圓柱體軌跡
            cylinder_radius: 圓柱體半徑
            cylinder_resolution: 圓柱體分割數
            cylinder_add_spheres: 是否在圓柱端點加球體
            color_palette: 軌跡配色方案
            show_start_spheres: 是否顯示起點球體
            sphere_split_threshold: 球體拆分閾值
            sphere_noise_ratio: 球體位置擾動比例
            sphere_alpha: 球體直徑 Dirichlet alpha 參數
            sphere_min_frames: 球體最小 frames 閾值
            sphere_focus_metric: 對焦分數類型 ('laplacian' 或 'tenengrad')
            show_bbox: 是否顯示 3D bounding box 邊框
            bbox_color: 邊框顏色（預設 'yellow'）
            bbox_width: 邊框線條粗細（預設 2.0）
            show_sphere_count: 是否顯示球體計數 overlay（需要 show_images）
            count_multiplier: 總計數量乘數（預設 59998）
            z_scale: Z 軸縮放比例（pixel/frame）統一所有視覺化的 Z 軸
        """
        print("\n" + "="*60)
        print("細胞追蹤整合 3D 可視化")
        print("="*60)
        
        # 創建 Napari viewer
        viewer = napari.Viewer(ndisplay=3)
        
        # 1. 載入並顯示圖片堆疊（可選，從 JSON metadata 讀取）
        if show_images:
            print("\n【1. 載入圖片堆疊】")
            if self.images is None:
                self.images = self.load_image_stack()
            
            if self.images is not None:
                viewer.add_image(
                    self.images,
                    scale=(z_scale, xy_resolution, xy_resolution),  # 統一使用 z_scale
                    name='Original Images',
                    colormap='gray',
                    opacity=0.7,
                    blending='translucent'
                )
                print("✓ 圖片堆疊已加入")
                print(f"  圖片 scale: (Z={z_scale}, Y={xy_resolution}, X={xy_resolution})")
            else:
                print("⚠️ 圖片堆疊載入失敗")
        
        # 2. 準備檢測點數據
        print("\n【2. 準備檢測點數據】")
        all_points = []
        all_colors = []
        
        # 選擇配色方案
        colors = self.get_color_palette(color_palette, len(self.tracks))
        
        for track in self.tracks:
            track_id = track['track_id']
            color = colors[int(track_id) % len(colors)]
            
            for frame_data in track['frames']:
                if frame_data['has_detection']:
                    frame_id = frame_data['frame_id']
                    cx, cy = frame_data['center']
                    
                    # 統一使用 z_scale
                    all_points.append([
                        frame_id * z_scale,  # Z 軸（統一縮放）
                        cy * xy_resolution,  # Y 軸
                        cx * xy_resolution   # X 軸
                    ])
                    all_colors.append(color)
        
        all_points = np.array(all_points)
        all_colors = np.array(all_colors)
        
        print(f"  總檢測點數: {len(all_points)}")
        
        # 加入檢測點 layer
        viewer.add_points(
            all_points,
            name='Detections',
            size=point_size,
            face_color=all_colors,
            border_color='white',
            border_width=0.1,
            opacity=0.6
        )
        
        # 3. 加入 2D 軌跡線（可選）
        if show_trajectories:
            print("\n【3. 生成 2D 軌跡線】")
            all_trajectories = []
            trajectory_edge_colors = []
            
            for track in self.tracks:
                track_id = track['track_id']
                color = colors[int(track_id) % len(colors)]
                
                trajectory_points = []
                for frame_data in track['frames']:
                    if frame_data['has_detection']:
                        frame_id = frame_data['frame_id']
                        cx, cy = frame_data['center']
                        
                        trajectory_points.append([
                            frame_id * z_scale,
                            cy * xy_resolution,
                            cx * xy_resolution
                        ])
                
                if len(trajectory_points) >= 2:
                    all_trajectories.append(np.array(trajectory_points))
                    trajectory_edge_colors.append(color)
            
            print(f"  生成軌跡線數: {len(all_trajectories)}")
            
            if all_trajectories:
                viewer.add_shapes(
                    all_trajectories,
                    shape_type='path',
                    edge_color=trajectory_edge_colors,
                    face_color=[[0, 0, 0, 0]] * len(all_trajectories),  # 透明面
                    edge_width=trajectory_width,
                    name='Trajectories (2D)',
                    visible=not show_cylinder_tracks,  # 如果顯示圓柱，預設隱藏 2D 線
                    opacity=0.7
                )
                print(f"  已加入 {len(all_trajectories)} 條 2D 軌跡")
        
        # 4. 生成並加入圓柱體軌跡（可選）
        if show_cylinder_tracks:
            print("\n【4. 生成圓柱體軌跡】")
            print(f"  圓柱半徑: {cylinder_radius}")
            print(f"  圓周分割數: {cylinder_resolution}")
            print(f"  膠囊效果: {'開啟' if cylinder_add_spheres else '關閉'}")
            
            all_vertices = []
            all_faces = []
            all_values = []
            vertex_offset = 0
            track_count = 0
            
            for track in self.tracks:
                track_id = track['track_id']
                color = colors[int(track_id) % len(colors)]
                
                # 收集軌跡點
                trajectory_points = []
                for frame_data in track['frames']:
                    if frame_data['has_detection']:
                        frame_id = frame_data['frame_id']
                        cx, cy = frame_data['center']
                        
                        trajectory_points.append([
                            frame_id * z_scale,  # Z 軸（統一縮放）
                            cy * xy_resolution,  # Y 軸
                            cx * xy_resolution   # X 軸
                        ])
                
                # 生成軌跡 mesh
                if len(trajectory_points) >= 2:
                    vertices, faces = self.create_track_mesh(
                        trajectory_points,
                        radius=cylinder_radius,
                        resolution=cylinder_resolution,
                        add_spheres=cylinder_add_spheres
                    )
                    
                    if len(vertices) > 0:
                        # 為每個頂點分配 track_id（用於著色）
                        track_values = np.full(len(vertices), int(track_id) % len(colors))
                        
                        all_vertices.append(vertices)
                        all_faces.append(faces + vertex_offset)
                        all_values.append(track_values)
                        
                        vertex_offset += len(vertices)
                        track_count += 1
                        
                        if track_count % 10 == 0:
                            print(f"  已生成 {track_count} 條圓柱軌跡...")
            
            # 合併所有 mesh 並加入 viewer
            if all_vertices:
                print(f"  合併 mesh 數據...")
                combined_vertices = np.vstack(all_vertices)
                combined_faces = np.vstack(all_faces)
                combined_values = np.hstack(all_values)
                
                print(f"  總頂點數: {len(combined_vertices):,}")
                print(f"  總三角面數: {len(combined_faces):,}")
                
                # 根據 track_id 著色
                print(f"  建立 colormap...")
                vertex_colors = np.zeros((len(combined_vertices), 3))
                for i, value in enumerate(combined_values):
                    color_idx = int(value) % len(colors)
                    vertex_colors[i] = colors[color_idx][:3]
                
                print(f"  加入 Surface layer...")
                surface_layer = viewer.add_surface(
                    (combined_vertices, combined_faces),
                    name='Cylinder Tracks',
                    opacity=0.8,
                    shading='smooth'
                )
                surface_layer.vertex_colors = vertex_colors
                
                print(f"✓ 已加入 {track_count} 條圓柱軌跡（合併為單一 layer）")
            else:
                print("  ⚠️ 沒有生成任何圓柱軌跡")
        
        # 5. 生成並加入起點球體（可選）
        count_stats = None  # 初始化
        
        if show_start_spheres:
            print("\n【5. 生成起點球體】")
            positions, sizes, sphere_colors, count_stats = self.extract_sphere_data(
                split_threshold=sphere_split_threshold,
                position_noise_ratio=sphere_noise_ratio,
                diameter_alpha=sphere_alpha,
                min_frames=sphere_min_frames,
                z_scale=z_scale,  # 統一使用 z_scale
                focus_metric=sphere_focus_metric  # 對焦分數類型
            )
            
            if len(positions) > 0:
                points_layer = viewer.add_points(
                    positions,
                    size=sizes,
                    face_color=sphere_colors,
                    border_color='gray',
                    border_width=0.05,
                    shading='spherical',  # 關鍵：球體渲染
                    name=f'Track Start Points (≥{sphere_min_frames} frames)',
                    opacity=0.9
                )
                print(f"✓ 已加入起點球體 Points layer")
            else:
                print("⚠️ 沒有生成任何起點球體")
        
        # 6. 加入 3D Bounding Box（可選）
        if show_bbox:
            print("\n【6. 生成 3D Bounding Box】")
            bbox_edges = self.create_bounding_box_edges(z_scale, xy_resolution)
            
            viewer.add_shapes(
                bbox_edges,
                shape_type='line',
                edge_color=bbox_color,
                edge_width=bbox_width,
                name='Bounding Box',
                opacity=1.0
            )
            print(f"✓ 已加入 Bounding Box（12 條邊框線）")
            print(f"  顏色: {bbox_color}")
            print(f"  粗細: {bbox_width}")
        
        # 7. 設置球體計數 Overlay（可選，需要 images 和 count_stats）
        if show_sphere_count and count_stats is not None and show_images:
            print("\n【7. 設置球體計數 Overlay】")
            
            # 預先計算所有 frame 的顯示文字
            overlay_texts = self.create_overlay_texts(count_stats, count_multiplier)
            
            total_frames = len(overlay_texts)
            last_frame_idx = total_frames - 1
            
            print(f"  總 frames 數: {total_frames}")
            print(f"  最後一個 frame index: {last_frame_idx}")
            print(f"  累計軌跡數組長度: {len(count_stats['cumulative_tracks'])}")
            
            # 顯示最後 5 個 frame 的內容
            print(f"\n  最後 5 個 frames 的顯示內容:")
            for i in range(max(0, total_frames - 5), total_frames):
                display_text = overlay_texts[i].replace('\n', ' | ')
                print(f"    Frame {i}: {display_text}")
            
            # 啟用 text_overlay
            viewer.text_overlay.visible = True
            viewer.text_overlay.font_size = 20
            viewer.text_overlay.color = 'white'
            viewer.text_overlay.position = 'top_left'
            viewer.text_overlay.text = overlay_texts[0]  # 初始顯示第一個 frame
            
            # 獲取 image layer 並監聽 plane position
            if 'Original Images' in viewer.layers:
                image_layer = viewer.layers['Original Images']
                
                # 定義更新函數
                @image_layer.plane.events.position.connect
                def update_overlay(event):
                    # 獲取當前 Z 軸的 frame index（加 0.5 後取整，確保正確對應）
                    position = image_layer.plane.position[0]
                    frame_idx = int(position + 0.5)
                    frame_idx = max(0, min(frame_idx, len(overlay_texts) - 1))
                    
                    # Debug: 列印當前 frame
                    print(f"[Overlay] Position: {position:.1f} → Frame: {frame_idx}, Text: {overlay_texts[frame_idx].replace(chr(10), ' | ')}")
                    
                    # 更新 text_overlay
                    viewer.text_overlay.text = overlay_texts[frame_idx]
                
                print(f"\n✓ 球體計數 Overlay 已啟用")
                print(f"  乘數: {count_multiplier}")
                print(f"  總軌跡數: {count_stats['total_tracks']}")
                print(f"  總球體數: {count_stats['total_spheres']}")
                print(f"  總計範圍: {count_stats['total_tracks'] * count_multiplier:,} ~ {count_stats['total_spheres'] * count_multiplier:,}")
            else:
                print("⚠️ 找不到 'Original Images' layer，無法啟用 Overlay")
        elif show_sphere_count and not show_images:
            print("\n⚠️ 警告: --show_sphere_count 需要配合 --show_images 使用")
        elif show_sphere_count and count_stats is None:
            print("\n⚠️ 警告: --show_sphere_count 需要配合起點球體使用（需要球體統計資料）")
        
        # 8. 設定視角
        viewer.camera.angles = (45, 45, 0)
        viewer.camera.zoom = 2.0
        viewer.dims.axis_labels = ('Z', 'Y', 'X')
        
        # 9. 列印操作說明
        print("\n" + "="*60)
        print("✓ 整合 3D 可視化已開啟")
        print("="*60)
        print("\n操作說明：")
        print("  - 滑鼠左鍵拖曳：旋轉視角")
        print("  - 滑鼠滾輪：縮放")
        print("  - Shift + 滑鼠左鍵：平移")
        print("  - 滑動 Z 軸滑桿：時間切片")
        print("  - 點擊圖層前的眼睛：隱藏/顯示各圖層")
        if show_sphere_count and count_stats is not None and show_images:
            print("  - Z 軸滑動時，左上角會動態顯示累計/總計數量")
        print("\n圖層說明：")
        if show_images:
            print("  * Original Images: 原始圖片堆疊（灰階）")
        print("  * Detections: 所有檢測點")
        if show_trajectories:
            print("  * Trajectories (2D): 平面軌跡線")
        if show_cylinder_tracks:
            print("  * Cylinder Tracks: 圓柱體/膠囊體軌跡")
        if show_start_spheres:
            print(f"  * Track Start Points: 起點球體（白色，≥{sphere_min_frames} frames）")
        if show_bbox:
            print(f"  * Bounding Box: 3D 邊界框（{bbox_color}）")
        if show_sphere_count and count_stats is not None and show_images:
            print(f"  * Text Overlay: 球體計數（左上角動態文字）")
        print("\n特性說明：")
        print(f"  - Z 軸統一縮放: {z_scale} pixel/frame")
        print(f"  - 軌跡配色: {color_palette}")
        if show_start_spheres:
            print(f"  - 球體拆分閾值: {sphere_split_threshold}")
            print(f"  - 球體位置隨機擾動: {sphere_noise_ratio*100:.1f}%")
        print("="*60)
        
        napari.run()
    
    def print_statistics(self):
        """列印軌跡統計資訊"""
        print("\n" + "="*60)
        print("軌跡統計")
        print("="*60)
        
        total_detections = 0
        track_lengths = []
        
        for track in self.tracks:
            detections_in_track = sum(1 for f in track['frames'] if f['has_detection'])
            total_detections += detections_in_track
            track_lengths.append(detections_in_track)
        
        print(f"總軌跡數: {len(self.tracks)}")
        print(f"總檢測數: {total_detections}")
        print(f"平均軌跡長度: {np.mean(track_lengths):.1f} 幀")
        print(f"最長軌跡: {max(track_lengths)} 幀")
        print(f"最短軌跡: {min(track_lengths)} 幀")
        print("="*60)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description='細胞追蹤整合 3D 可視化工具（Image Stack + Mesh + Spheres）'
    )
    
    # 基本參數
    parser.add_argument('--trajectory', type=str, required=True,
                       help='trajectory_data.json 路徑')
    parser.add_argument('--z_scale', type=float, default=12.575,
                       help='Z軸縮放比例（pixel/frame），統一所有視覺化的Z軸（預設12.575）')
    parser.add_argument('--xy_resolution', type=float, default=1.0,
                       help='XY 解析度（μm/pixel）')
    
    # 圖片堆疊參數（從 JSON metadata 讀取）
    parser.add_argument('--show_images', action='store_true',
                       help='顯示原始圖片堆疊（從 JSON metadata 的 image_files 讀取）')
    
    # 檢測點參數
    parser.add_argument('--point_size', type=float, default=5.0,
                       help='檢測點的顯示大小')
    
    # 2D 軌跡線參數
    parser.add_argument('--no_2d_trajectories', action='store_true',
                       help='不顯示 2D 軌跡線')
    parser.add_argument('--trajectory_width', type=float, default=2.0,
                       help='2D 軌跡線條粗細')
    
    # 圓柱體軌跡參數
    parser.add_argument('--no_cylinder_tracks', action='store_true',
                       help='不顯示圓柱體軌跡')
    parser.add_argument('--cylinder_radius', type=float, default=2.0,
                       help='圓柱體半徑')
    parser.add_argument('--cylinder_resolution', type=int, default=12,
                       help='圓柱體圓周分割數（8-16）')
    parser.add_argument('--no_spheres', action='store_true',
                       help='圓柱體不在端點加入球體（膠囊效果）')
    
    # 配色參數
    parser.add_argument('--color_palette', type=str, default='bright',
                       choices=['bright', 'pastel', 'auto_pastel', 'auto_distinct'],
                       help='軌跡配色方案：bright(鮮豔), pastel(粉彩50色), '
                            'auto_pastel(自動生成柔和色), auto_distinct(自動生成易區分色)')
    
    # 起點球體參數
    parser.add_argument('--no_start_spheres', action='store_true',
                       help='不顯示起點球體')
    parser.add_argument('--sphere_threshold', type=float, default=25.0,
                       help='球體拆分閾值（預設25）')
    parser.add_argument('--sphere_noise', type=float, default=0.075,
                       help='球體位置擾動比例（預設0.075即7.5%%）')
    parser.add_argument('--sphere_alpha', type=float, default=10.0,
                       help='球體直徑 Dirichlet 分佈alpha參數（預設10）')
    parser.add_argument('--sphere_min_frames', type=int, default=5,
                       help='球體最小frames數量閾值（預設3）')
    parser.add_argument('--focus_metric', type=str, default='laplacian',
                       choices=['laplacian', 'tenengrad'],
                       help='對焦分數類型：laplacian(預設) 或 tenengrad')
    
    # Bounding Box 參數
    parser.add_argument('--show_bbox', action='store_true',
                       help='顯示 3D bounding box 邊界框')
    parser.add_argument('--bbox_color', type=str, default='yellow',
                       help='Bounding box 邊框顏色（預設 yellow）')
    parser.add_argument('--bbox_width', type=float, default=2.0,
                       help='Bounding box 邊框線條粗細（預設 2.0）')
    
    # 球體計數 Overlay 參數
    parser.add_argument('--show_sphere_count', action='store_true',
                       help='顯示球體計數 overlay（需要 --show_images 和起點球體）')
    parser.add_argument('--count_multiplier', type=int, default=41676,
                       help='總計數量乘數（預設 59998）')
    
    # 其他參數
    parser.add_argument('--stats_only', action='store_true',
                       help='只顯示統計資訊，不開啟可視化')
    
    args = parser.parse_args()
    
    print("="*60)
    print("細胞追蹤整合 3D 可視化工具")
    print("="*60)
    
    # 載入數據
    visualizer = CellVisualizer3D(args.trajectory)
    
    # 列印統計
    visualizer.print_statistics()
    
    # 只顯示統計，不開啟可視化
    if args.stats_only:
        return
    
    # 開啟整合 3D 可視化
    visualizer.visualize_trajectories_3d(
        z_spacing=args.z_scale,  # 使用 z_scale 作為 z_spacing
        xy_resolution=args.xy_resolution,
        point_size=args.point_size,
        show_images=args.show_images,
        show_trajectories=not args.no_2d_trajectories,
        trajectory_width=args.trajectory_width,
        show_cylinder_tracks=not args.no_cylinder_tracks,
        cylinder_radius=args.cylinder_radius,
        cylinder_resolution=args.cylinder_resolution,
        cylinder_add_spheres=not args.no_spheres,
        color_palette=args.color_palette,
        show_start_spheres=not args.no_start_spheres,
        sphere_split_threshold=args.sphere_threshold,
        sphere_noise_ratio=args.sphere_noise,
        sphere_alpha=args.sphere_alpha,
        sphere_min_frames=args.sphere_min_frames,
        sphere_focus_metric=args.focus_metric,  # 對焦分數類型
        show_bbox=args.show_bbox,  # 是否顯示 bounding box
        bbox_color=args.bbox_color,  # 邊框顏色
        bbox_width=args.bbox_width,  # 邊框粗細
        show_sphere_count=args.show_sphere_count,  # 是否顯示球體計數
        count_multiplier=args.count_multiplier,  # 計數乘數
        z_scale=args.z_scale  # 統一 Z 軸縮放
    )


if __name__ == "__main__":
    main()
     
    #  python v2/tools/3d_visualizer_combined.py --trajectory ./tracking_output/trajectory_data.json --z_scale 12.575  --show_images --color_palette auto_pastel --cylinder_radius 1.5 --sphere_threshold 25 --show_bbox --show_sphere_count
    