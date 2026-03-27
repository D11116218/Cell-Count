"""
EfficientNet Fine-tune 訓練腳本
使用 Triplet Loss 訓練細胞外觀 Embedding 模型
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import cv2
import numpy as np
from pathlib import Path
import json
from typing import Tuple, Dict, List
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime


class TripletCellDataset(Dataset):
    """Triplet 細胞數據集"""
    
    def __init__(
        self, 
        triplets_json: str,
        transform=None,
        augment=False
    ):
        """
        Args:
            triplets_json: triplets.json 路徑
            transform: 圖像轉換
            augment: 是否數據增強
        """
        with open(triplets_json, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self.triplets = data['triplets']
        self.metadata = data['metadata']
        self.image_dir = Path(self.metadata['image_dir'])
        self.image_files = self.metadata['image_files']
        
        self.transform = transform
        self.augment = augment
        
        # 快取圖片
        self.image_cache = {}
        
        print(f"載入 {len(self.triplets)} 個 triplets")
        print(f"來自 {self.metadata['total_tracks']} 條 tracks")
        print(f"總細胞數: {self.metadata['total_cells']}")
    
    def __len__(self):
        return len(self.triplets)
    
    def __getitem__(self, idx) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """返回 (anchor, positive, negative) 圖像"""
        triplet = self.triplets[idx]
        
        # 提取三個細胞圖像
        anchor_img = self.extract_cell_image(triplet['anchor'])
        positive_img = self.extract_cell_image(triplet['positive'])
        negative_img = self.extract_cell_image(triplet['negative'])
        
        # 數據增強（只對 anchor 和 positive）
        if self.augment:
            anchor_img = self.augment_image(anchor_img)
            positive_img = self.augment_image(positive_img)
        
        # 轉換
        if self.transform:
            anchor_img = self.transform(anchor_img)
            positive_img = self.transform(positive_img)
            negative_img = self.transform(negative_img)
        
        return anchor_img, positive_img, negative_img
    
    def extract_cell_image(self, cell_info: Dict) -> np.ndarray:
        """提取細胞圖像"""
        frame_id = cell_info['frame_id']
        
        # 載入圖像（帶快取）
        if frame_id not in self.image_cache:
            img_path = Path(self.image_files[frame_id])
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            self.image_cache[frame_id] = img
            
            # 限制快取大小
            if len(self.image_cache) > 50:
                oldest = min(self.image_cache.keys())
                del self.image_cache[oldest]
        else:
            img = self.image_cache[frame_id]
        
        # 提取 ROI
        x, y, w, h = [int(v) for v in cell_info['bbox']]
        
        # 加 padding
        padding = 5
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img.shape[1], x + w + padding)
        y2 = min(img.shape[0], y + h + padding)
        
        roi = img[y1:y2, x1:x2]
        
        # 調整大小到固定尺寸（EfficientNet 輸入）
        roi_resized = cv2.resize(roi, (224, 224))
        
        # 轉為 RGB（EfficientNet 需要 3 通道）
        roi_rgb = cv2.cvtColor(roi_resized, cv2.COLOR_GRAY2RGB)
        
        return roi_rgb
    
    def augment_image(self, img: np.ndarray) -> np.ndarray:
        """數據增強"""
        # 隨機旋轉
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-180, 180)
            h, w = img.shape[:2]
            M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        # 隨機翻轉
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 1)  # 水平翻轉
        if np.random.rand() > 0.5:
            img = cv2.flip(img, 0)  # 垂直翻轉
        
        # 隨機亮度
        if np.random.rand() > 0.5:
            factor = np.random.uniform(0.7, 1.3)
            img = np.clip(img * factor, 0, 255).astype(np.uint8)
        
        # 隨機對比度
        if np.random.rand() > 0.5:
            alpha = np.random.uniform(0.8, 1.2)
            img = np.clip(alpha * img, 0, 255).astype(np.uint8)
        
        # 隨機高斯噪音
        if np.random.rand() > 0.5:
            noise = np.random.normal(0, 5, img.shape).astype(np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        return img


class EfficientNetEmbedding(nn.Module):
    """EfficientNet Embedding 模型"""
    
    def __init__(self, embedding_dim=128, pretrained=True):
        super().__init__()
        
        # 載入預訓練的 EfficientNet-B0
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        
        if pretrained:
            weights = EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = efficientnet_b0(weights=weights)
        else:
            self.backbone = efficientnet_b0(weights=None)
        
        # 移除分類頭，獲取特徵維度
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        
        # 添加 Embedding 投影層
        self.embedding = nn.Sequential(
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, embedding_dim)
        )
        
        # L2 正規化
        self.l2_norm = nn.functional.normalize
    
    def forward(self, x):
        """前向傳播"""
        # 提取特徵
        features = self.backbone(x)
        
        # 投影到 embedding 空間
        embedding = self.embedding(features)
        
        # L2 正規化
        embedding = self.l2_norm(embedding, p=2, dim=1)
        
        return embedding


class TripletLoss(nn.Module):
    """Triplet Loss"""
    
    def __init__(self, margin=0.5):
        super().__init__()
        self.margin = margin
    
    def forward(
        self, 
        anchor: torch.Tensor, 
        positive: torch.Tensor, 
        negative: torch.Tensor
    ) -> torch.Tensor:
        """
        計算 Triplet Loss
        
        Args:
            anchor: anchor embeddings (batch_size, embedding_dim)
            positive: positive embeddings (batch_size, embedding_dim)
            negative: negative embeddings (batch_size, embedding_dim)
        
        Returns:
            loss: triplet loss
        """
        # 計算距離
        pos_dist = torch.sum((anchor - positive) ** 2, dim=1)
        neg_dist = torch.sum((anchor - negative) ** 2, dim=1)
        
        # Triplet Loss
        loss = torch.relu(pos_dist - neg_dist + self.margin)
        
        return loss.mean()


class TripletTrainer:
    """Triplet 訓練器"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader = None,
        learning_rate: float = 1e-4,
        margin: float = 0.5,
        device: str = 'cuda',
        log_dir: str = None
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Loss
        self.criterion = TripletLoss(margin=margin)
        
        # Optimizer
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        # Scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, 
            mode='min', 
            factor=0.5, 
            patience=3
        )
        
        # TensorBoard Writer
        if log_dir is None:
            log_dir = f'runs/cell_tracking_{datetime.now().strftime("%Y%m%d_%H%M%S")}'
        self.writer = SummaryWriter(log_dir)
        self.log_dir = log_dir
        print(f"✓ TensorBoard log 目錄: {log_dir}")
        print(f"  啟動 TensorBoard: tensorboard --logdir {Path(log_dir).parent}")
        
        # 訓練歷史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
        # 最佳模型
        self.best_loss = float('inf')
        self.best_epoch = 0
        
        # 全局步數（用於 TensorBoard）
        self.global_step = 0
    
    def train_epoch(self) -> float:
        """訓練一個 epoch"""
        self.model.train()
        total_loss = 0
        batch_losses = []
        
        pbar = tqdm(self.train_loader, desc='Training')
        for batch_idx, (anchor, positive, negative) in enumerate(pbar):
            # 移到設備
            anchor = anchor.to(self.device)
            positive = positive.to(self.device)
            negative = negative.to(self.device)
            
            # 前向傳播
            anchor_emb = self.model(anchor)
            positive_emb = self.model(positive)
            negative_emb = self.model(negative)
            
            # 計算損失
            loss = self.criterion(anchor_emb, positive_emb, negative_emb)
            
            # 反向傳播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # 統計
            batch_loss = loss.item()
            total_loss += batch_loss
            batch_losses.append(batch_loss)
            
            # TensorBoard: 記錄每個 batch 的 loss
            self.writer.add_scalar('Loss/train_batch', batch_loss, self.global_step)
            self.global_step += 1
            
            # 更新進度條
            pbar.set_postfix({'loss': f'{batch_loss:.4f}'})
        
        avg_loss = total_loss / len(self.train_loader)
        
        # TensorBoard: 記錄 loss 分佈
        self.writer.add_histogram('Loss/train_distribution', 
                                  np.array(batch_losses), 
                                  self.global_step)
        
        return avg_loss
    
    def validate(self) -> float:
        """驗證"""
        if self.val_loader is None:
            return 0.0
        
        self.model.eval()
        total_loss = 0
        
        # 收集距離統計
        pos_distances = []
        neg_distances = []
        
        with torch.no_grad():
            for anchor, positive, negative in tqdm(self.val_loader, desc='Validation'):
                anchor = anchor.to(self.device)
                positive = positive.to(self.device)
                negative = negative.to(self.device)
                
                anchor_emb = self.model(anchor)
                positive_emb = self.model(positive)
                negative_emb = self.model(negative)
                
                loss = self.criterion(anchor_emb, positive_emb, negative_emb)
                total_loss += loss.item()
                
                # 計算距離
                pos_dist = torch.sum((anchor_emb - positive_emb) ** 2, dim=1)
                neg_dist = torch.sum((anchor_emb - negative_emb) ** 2, dim=1)
                
                pos_distances.extend(pos_dist.cpu().numpy().tolist())
                neg_distances.extend(neg_dist.cpu().numpy().tolist())
        
        avg_loss = total_loss / len(self.val_loader)
        
        # TensorBoard: 記錄距離分佈
        self.writer.add_histogram('Distance/positive', 
                                  np.array(pos_distances), 
                                  self.global_step)
        self.writer.add_histogram('Distance/negative', 
                                  np.array(neg_distances), 
                                  self.global_step)
        
        # TensorBoard: 記錄平均距離
        self.writer.add_scalar('Distance/positive_mean', 
                              np.mean(pos_distances), 
                              self.global_step)
        self.writer.add_scalar('Distance/negative_mean', 
                              np.mean(neg_distances), 
                              self.global_step)
        
        # 計算分離度 (separation)
        separation = np.mean(neg_distances) - np.mean(pos_distances)
        self.writer.add_scalar('Metrics/separation', separation, self.global_step)
        
        return avg_loss
    
    def train(self, num_epochs: int, save_dir: str = 'checkpoints'):
        """訓練模型"""
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)
        
        print(f"\n開始訓練 {num_epochs} epochs...")
        print(f"訓練集大小: {len(self.train_loader.dataset)}")
        if self.val_loader:
            print(f"驗證集大小: {len(self.val_loader.dataset)}")
        print(f"Device: {self.device}")
        print(f"TensorBoard: tensorboard --logdir {self.log_dir}\n")
        
        # 記錄模型結構（第一個 epoch 前）
        try:
            # 獲取一個 batch 作為示例輸入
            sample_batch = next(iter(self.train_loader))[0][:1]  # 只取一個樣本
            self.writer.add_graph(self.model, sample_batch.to(self.device))
        except Exception as e:
            print(f"警告: 無法記錄模型結構: {e}")
        
        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # 訓練
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            
            # TensorBoard: 記錄 epoch level 的 loss
            self.writer.add_scalar('Loss/train_epoch', train_loss, epoch)
            
            # 驗證
            if self.val_loader:
                val_loss = self.validate()
                self.history['val_loss'].append(val_loss)
                
                # TensorBoard: 記錄驗證 loss
                self.writer.add_scalar('Loss/val_epoch', val_loss, epoch)
                
                print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
                
                # 更新學習率
                self.scheduler.step(val_loss)
                
                # 保存最佳模型
                if val_loss < self.best_loss:
                    self.best_loss = val_loss
                    self.best_epoch = epoch
                    self.save_checkpoint(save_dir / 'best_model.pth')
                    print(f"✓ 保存最佳模型 (Val Loss: {val_loss:.4f})")
            else:
                print(f"Train Loss: {train_loss:.4f}")
                
                # 沒有驗證集，使用訓練損失
                if train_loss < self.best_loss:
                    self.best_loss = train_loss
                    self.best_epoch = epoch
                    self.save_checkpoint(save_dir / 'best_model.pth')
            
            # 記錄學習率
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['learning_rate'].append(current_lr)
            
            # TensorBoard: 記錄學習率
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            
            print(f"Learning Rate: {current_lr:.6f}")
            
            # TensorBoard: 記錄最佳 loss
            self.writer.add_scalar('Metrics/best_loss', self.best_loss, epoch)
            
            # 定期保存檢查點
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(save_dir / f'checkpoint_epoch_{epoch+1}.pth')
        
        print(f"\n訓練完成！")
        print(f"最佳 Epoch: {self.best_epoch + 1}")
        print(f"最佳損失: {self.best_loss:.4f}")
        
        # 繪製訓練曲線
        self.plot_history(save_dir / 'training_history.png')
        
        # 關閉 TensorBoard writer
        self.writer.close()
        print(f"\n✓ TensorBoard logs 已保存到: {self.log_dir}")
    
    def save_checkpoint(self, filepath: Path):
        """保存檢查點"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'best_loss': self.best_loss,
            'best_epoch': self.best_epoch
        }, filepath)
    
    def load_checkpoint(self, filepath: Path):
        """載入檢查點"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        self.best_loss = checkpoint['best_loss']
        self.best_epoch = checkpoint['best_epoch']
    
    def plot_history(self, filepath: Path):
        """繪製訓練歷史"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss
        axes[0].plot(self.history['train_loss'], label='Train Loss')
        if self.history['val_loss']:
            axes[0].plot(self.history['val_loss'], label='Val Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training History')
        axes[0].legend()
        axes[0].grid(True)
        
        # Learning Rate
        axes[1].plot(self.history['learning_rate'])
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Learning Rate')
        axes[1].set_title('Learning Rate Schedule')
        axes[1].grid(True)
        
        plt.tight_layout()
        plt.savefig(filepath, dpi=150)
        plt.close()
        
        print(f"✓ 訓練曲線已保存到: {filepath}")


def main():
    """主訓練流程"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Fine-tune EfficientNet for Cell Tracking')
    parser.add_argument('--triplets', type=str, required=True, 
                       help='Path to triplets.json')
    parser.add_argument('--batch-size', type=int, default=32, 
                       help='Batch size (default: 32)')
    parser.add_argument('--epochs', type=int, default=100, 
                       help='Number of epochs (default: 50)')
    parser.add_argument('--lr', type=float, default=1e-4, 
                       help='Learning rate (default: 1e-4)')
    parser.add_argument('--margin', type=float, default=0.5, 
                       help='Triplet loss margin (default: 0.5)')
    parser.add_argument('--embedding-dim', type=int, default=256, 
                       help='Embedding dimension (default: 128)')
    parser.add_argument('--val-split', type=float, default=0.2, 
                       help='Validation split ratio (default: 0.1)')
    parser.add_argument('--save-dir', type=str, default='checkpoints_256', 
                       help='Directory to save checkpoints')
    parser.add_argument('--device', type=str, default='cuda', 
                       help='Device (cuda/cpu, default: cuda)')
    parser.add_argument('--num-workers', type=int, default=4, 
                       help='Number of data loading workers')
    parser.add_argument('--no-augment', action='store_true', 
                       help='Disable data augmentation')
    parser.add_argument('--log-dir', type=str, default="runs_256", 
                       help='TensorBoard log directory (default: runs/cell_tracking_TIMESTAMP)')
    
    args = parser.parse_args()
    
    # 設置設備
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"使用設備: {device}")
    
    # 數據轉換
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # 載入完整數據集
    full_dataset = TripletCellDataset(
        args.triplets,
        transform=transform,
        augment=not args.no_augment
    )
    
    # 分割訓練/驗證集
    if args.val_split > 0:
        train_size = int((1 - args.val_split) * len(full_dataset))
        val_size = len(full_dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(
            full_dataset, [train_size, val_size]
        )
        
        print(f"\n訓練集: {len(train_dataset)} triplets")
        print(f"驗證集: {len(val_dataset)} triplets")
    else:
        train_dataset = full_dataset
        val_dataset = None
        print(f"\n訓練集: {len(train_dataset)} triplets (無驗證集)")
    
    # DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = None
    if val_dataset:
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True if device.type == 'cuda' else False
        )
    
    # 創建模型
    print(f"\n創建 EfficientNet 模型 (embedding_dim={args.embedding_dim})...")
    model = EfficientNetEmbedding(
        embedding_dim=args.embedding_dim,
        pretrained=True
    )
    
    # 訓練器
    trainer = TripletTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        learning_rate=args.lr,
        margin=args.margin,
        device=device,
        log_dir=args.log_dir
    )
    
    # 開始訓練
    trainer.train(
        num_epochs=args.epochs,
        save_dir=args.save_dir
    )
    
    print(f"\n✓ 訓練完成！模型已保存到: {args.save_dir}")


if __name__ == "__main__":
    main()
