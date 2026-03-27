"""
Fine-tuned EfficientNet Embedding Extractor
用於細胞追蹤的外觀相似度計算
"""

import torch
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from torchvision import transforms
from PIL import Image


class EfficientNetEmbedding(nn.Module):
    """EfficientNet Embedding 模型（與訓練時相同）"""
    
    def __init__(self, embedding_dim=128, pretrained=True):
        super().__init__()
        
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        
        if pretrained:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = efficientnet_b0(weights=weights)
        else:
            self.backbone = efficientnet_b0(weights=None)
        
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        
        self.embedding = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim)
        )
        
        self.l2_norm = nn.functional.normalize
    
    def forward(self, x):
        features = self.backbone(x)
        embedding = self.embedding(features)
        embedding = self.l2_norm(embedding, p=2, dim=1)
        return embedding


class FineTunedEmbeddingExtractor:
    """Fine-tuned Embedding 提取器（用於細胞追蹤）"""
    
    def __init__(
        self,
        model_path: str,
        embedding_dim: int = 128,
        device: str = 'cuda'
    ):
        """
        Args:
            model_path: 訓練好的模型路徑（.pth 檔案）
            embedding_dim: Embedding 維度（需與訓練時一致）
            device: 運算設備（'cuda' 或 'cpu'）
        """
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.embedding_dim = embedding_dim
        
        # 創建模型
        self.model = EfficientNetEmbedding(
            embedding_dim=embedding_dim,
            pretrained=False  # 不需要預訓練權重
        )
        
        # 載入訓練好的權重
        self.load_model(model_path)
        
        # 設置為評估模式
        self.model.eval()
        self.model.to(self.device)
        
        # 圖像預處理（與訓練時相同）
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print(f"✓ Fine-tuned 模型已載入: {model_path}")
        print(f"✓ Embedding 維度: {embedding_dim}")
        print(f"✓ 設備: {self.device}")
    
    def load_model(self, model_path: str):
        """載入模型權重"""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 載入模型權重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # 顯示訓練資訊
        if 'best_loss' in checkpoint:
            print(f"  模型最佳損失: {checkpoint['best_loss']:.4f}")
        if 'best_epoch' in checkpoint:
            print(f"  最佳 Epoch: {checkpoint['best_epoch']}")
    
    def extract_embedding(
        self,
        image: np.ndarray,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        mask: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        提取細胞的 embedding
        
        Args:
            image: 灰度圖像 (H, W) 或 RGB 圖像 (H, W, 3)
            bbox: (x, y, w, h) 邊界框，如果為 None 則使用整張圖
            mask: 細胞 mask，如果提供則只計算 mask 區域
        
        Returns:
            embedding: (embedding_dim,) 向量，L2 正規化
        """
        # 提取 ROI
        if bbox is not None:
            x, y, w, h = [int(v) for v in bbox]  # 轉為整數
            
            # 加 padding
            padding = 5
            x1 = max(0, x - padding)
            y1 = max(0, y - padding)
            x2 = min(image.shape[1], x + w + padding)
            y2 = min(image.shape[0], y + h + padding)
            
            roi = image[y1:y2, x1:x2]
        else:
            roi = image
        
        # 確保不是空的
        if roi.size == 0:
            return np.zeros(self.embedding_dim, dtype=np.float32)
        
        # 轉為 RGB（如果是灰度）
        if len(roi.shape) == 2:
            roi_rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        else:
            roi_rgb = roi
        
        # 調整大小到 224x224（EfficientNet 輸入）
        roi_resized = cv2.resize(roi_rgb, (224, 224))
        
        # 轉為 PIL Image
        roi_pil = Image.fromarray(roi_resized)
        
        # 預處理
        roi_tensor = self.transform(roi_pil).unsqueeze(0).to(self.device)
        
        # 提取 embedding
        with torch.no_grad():
            embedding = self.model(roi_tensor)
        
        # 轉為 numpy
        embedding = embedding.cpu().numpy()[0]
        
        return embedding
    
    def extract_batch_embeddings(
        self,
        image: np.ndarray,
        detections: list
    ) -> list:
        """
        批次提取多個細胞的 embeddings（兼容原始 API）
        
        Args:
            image: 灰度圖像 (H, W) 或 RGB 圖像 (H, W, 3)
            detections: 檢測結果列表，可以是：
                - Detection 物件列表（dataclass）
                - dict 列表，每個包含 'bbox' 和可選的 'mask'
        
        Returns:
            embeddings: embedding 列表
        """
        embeddings = []
        
        for det in detections:
            # 判斷是 Detection 物件還是 dict
            if hasattr(det, 'bbox'):
                # Detection 物件（dataclass）
                bbox = det.bbox
                mask = getattr(det, 'mask', None)
            else:
                # dict
                bbox = det.get('bbox')
                mask = det.get('mask', None)
            
            embedding = self.extract_embedding(
                image=image,
                bbox=bbox,
                mask=mask
            )
            
            embeddings.append(embedding)
        
        return embeddings
    
    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray
    ) -> float:
        """
        計算兩個 embedding 的相似度（餘弦相似度）
        
        Args:
            embedding1: 第一個 embedding
            embedding2: 第二個 embedding
        
        Returns:
            similarity: 0-1 之間的相似度分數
        """
        # 餘弦相似度（embedding 已經 L2 正規化）
        similarity = np.dot(embedding1, embedding2)
        
        # 轉換到 0-1 範圍
        similarity = (similarity + 1) / 2
        
        return float(similarity)


def create_finetuned_extractor(
    model_path: str,
    embedding_dim: int = 128,
    device: str = 'cuda'
) -> FineTunedEmbeddingExtractor:
    """
    創建 fine-tuned embedding 提取器的便捷函數
    
    Args:
        model_path: 訓練好的模型路徑
        embedding_dim: Embedding 維度
        device: 運算設備
    
    Returns:
        extractor: FineTunedEmbeddingExtractor 實例
    """
    return FineTunedEmbeddingExtractor(
        model_path=model_path,
        embedding_dim=embedding_dim,
        device=device
    )


# ============================================================================
# 整合到 cell_tracker 的示例
# ============================================================================

def integrate_to_cell_tracker_example():
    """
    示範如何整合到現有的 cell_tracker
    """
    
    # 1. 創建 fine-tuned extractor
    extractor = create_finetuned_extractor(
        model_path='checkpoints/best_model.pth',
        embedding_dim=128,
        device='cuda'
    )
    
    # 2. 在 CellTracker 中替換原本的 EmbeddingExtractor
    # 
    # 原本的代碼：
    # from efficientnet_embedding import EmbeddingExtractor
    # self.embedding_extractor = EmbeddingExtractor(device='cuda')
    #
    # 改為：
    # from finetuned_embedding import create_finetuned_extractor
    # self.embedding_extractor = create_finetuned_extractor(
    #     model_path='checkpoints/best_model.pth',
    #     embedding_dim=128,
    #     device='cuda'
    # )
    
    # 3. 使用方式完全相同
    # 
    # 提取 embedding：
    # embedding = self.embedding_extractor.extract_embedding(
    #     image=image,
    #     bbox=bbox,
    #     mask=mask
    # )
    #
    # 計算相似度：
    # similarity = self.embedding_extractor.compute_similarity(emb1, emb2)
    
    print("\n" + "="*60)
    print("整合步驟：")
    print("="*60)
    print()
    print("1. 將 finetuned_embedding.py 放在與 cell_tracker.py 同目錄")
    print()
    print("2. 在 cell_tracker.py 中修改導入：")
    print("   # 原本：")
    print("   # from efficientnet_embedding import EmbeddingExtractor")
    print()
    print("   # 改為：")
    print("   from finetuned_embedding import create_finetuned_extractor")
    print()
    print("3. 修改初始化：")
    print("   # 原本：")
    print("   # self.embedding_extractor = EmbeddingExtractor(device=device)")
    print()
    print("   # 改為：")
    print("   self.embedding_extractor = create_finetuned_extractor(")
    print("       model_path='checkpoints/best_model.pth',")
    print("       embedding_dim=128,")
    print("       device=device")
    print("   )")
    print()
    print("4. 其他代碼不需要修改！")
    print()
    print("="*60)


def test_embedding_quality():
    """
    測試 fine-tuned embedding 的品質
    """
    print("\n" + "="*60)
    print("測試 Embedding 品質")
    print("="*60)
    
    # 載入模型
    extractor = create_finetuned_extractor(
        model_path='checkpoints/best_model.pth',
        embedding_dim=128,
        device='cuda'
    )
    
    # TODO: 載入一些測試圖片
    # 比較 fine-tuned 前後的相似度分數
    
    print("\n測試建議：")
    print("1. 選擇幾對「同一細胞」的圖片")
    print("2. 選擇幾對「不同細胞」的圖片")
    print("3. 計算相似度，檢查分數是否更合理")
    print()
    print("預期結果：")
    print("- 同一細胞：相似度 > 0.8")
    print("- 不同細胞：相似度 < 0.6")
    print("- 分離度增加（相比 ImageNet 預訓練）")


if __name__ == "__main__":
    # 示範整合方法
    integrate_to_cell_tracker_example()
    
    # 測試 embedding 品質（可選）
    # test_embedding_quality()