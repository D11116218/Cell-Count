# EfficientNet Fine-tune 訓練指南

## 🎯 訓練目標

使用 Triplet Loss fine-tune EfficientNet，讓模型學習細胞特有的外觀特徵，對細胞間的細微差異更敏感。

## 📊 你的數據集

```
總 Triplets: 10,905
來自 Tracks: 115
總細胞數: 2,296
```

這是一個**非常優秀**的訓練集規模！✨

## 🚀 快速開始

### 基本訓練

```bash
python train_efficientnet.py \
    --triplets path/to/triplets.json \
    --epochs 50 \
    --batch-size 32 \
    --save-dir checkpoints
```

### 推薦配置（針對你的數據集）

```bash
python train_efficientnet.py \
    --triplets triplets_20250130_153022.json \
    --epochs 50 \
    --batch-size 64 \
    --lr 1e-4 \
    --margin 0.5 \
    --embedding-dim 128 \
    --val-split 0.1 \
    --device cuda \
    --num-workers 4 \
    --save-dir checkpoints_cell_tracking
```

## 📋 參數說明

| 參數 | 說明 | 預設值 | 推薦值 |
|------|------|--------|--------|
| `--triplets` | triplets.json 路徑 | 必填 | - |
| `--batch-size` | Batch 大小 | 32 | 64 (如果 GPU 記憶體足夠) |
| `--epochs` | 訓練輪數 | 50 | 50-100 |
| `--lr` | 學習率 | 1e-4 | 1e-4 (穩定) 或 3e-4 (快速) |
| `--margin` | Triplet Loss margin | 0.5 | 0.5-1.0 |
| `--embedding-dim` | Embedding 維度 | 128 | 128 (平衡) 或 256 (更強) |
| `--val-split` | 驗證集比例 | 0.1 | 0.1 (10%) |
| `--device` | 設備 | cuda | cuda / cpu |
| `--num-workers` | 資料載入線程 | 4 | 4-8 |
| `--no-augment` | 關閉數據增強 | False | 不建議 |

## 🔧 訓練配置建議

### 配置 1：快速測試（約 30 分鐘）

```bash
python train_efficientnet.py \
    --triplets triplets.json \
    --epochs 10 \
    --batch-size 64 \
    --lr 3e-4 \
    --save-dir test_run
```

**適用場景：**
- 測試程式是否正常運行
- 檢查 GPU 記憶體使用
- 驗證數據載入正確

### 配置 2：標準訓練（約 3-4 小時）

```bash
python train_efficientnet.py \
    --triplets triplets.json \
    --epochs 50 \
    --batch-size 64 \
    --lr 1e-4 \
    --margin 0.5 \
    --embedding-dim 128 \
    --val-split 0.1 \
    --save-dir checkpoints_standard
```

**適用場景：**
- 正常 fine-tune
- 平衡訓練時間和效果
- **推薦首次訓練使用**

### 配置 3：深度訓練（約 6-8 小時）

```bash
python train_efficientnet.py \
    --triplets triplets.json \
    --epochs 100 \
    --batch-size 32 \
    --lr 5e-5 \
    --margin 0.7 \
    --embedding-dim 256 \
    --val-split 0.15 \
    --save-dir checkpoints_deep
```

**適用場景：**
- 追求最佳效果
- 有充足訓練時間
- 標準訓練效果不夠理想

### 配置 4：CPU 訓練（較慢）

```bash
python train_efficientnet.py \
    --triplets triplets.json \
    --epochs 30 \
    --batch-size 16 \
    --lr 1e-4 \
    --device cpu \
    --num-workers 2 \
    --save-dir checkpoints_cpu
```

**注意：** CPU 訓練會慢 10-20 倍

## 📁 輸出文件

訓練後會在 `save-dir` 生成以下文件：

```
checkpoints/
├── best_model.pth              # 最佳模型（驗證損失最低）
├── checkpoint_epoch_5.pth      # 每 5 epoch 的檢查點
├── checkpoint_epoch_10.pth
├── ...
└── training_history.png        # 訓練曲線圖
```

### best_model.pth 內容

```python
{
    'model_state_dict': ...,      # 模型權重
    'optimizer_state_dict': ...,  # 優化器狀態
    'scheduler_state_dict': ...,  # 學習率調度器
    'history': {                  # 訓練歷史
        'train_loss': [...],
        'val_loss': [...],
        'learning_rate': [...]
    },
    'best_loss': 0.123,          # 最佳損失
    'best_epoch': 25             # 最佳 epoch
}
```

## 📊 訓練過程

### 訓練輸出示例

```
使用設備: cuda

載入 10905 個 triplets
來自 115 條 tracks
總細胞數: 2296

訓練集: 9814 triplets
驗證集: 1091 triplets

創建 EfficientNet 模型 (embedding_dim=128)...

開始訓練 50 epochs...
訓練集大小: 9814
驗證集大小: 1091
Device: cuda

Epoch 1/50
--------------------------------------------------
Training: 100%|████████| 154/154 [00:45<00:00, 3.41it/s, loss=0.4523]
Validation: 100%|████████| 17/17 [00:03<00:00, 5.21it/s]
Train Loss: 0.4523 | Val Loss: 0.3891
✓ 保存最佳模型 (Val Loss: 0.3891)
Learning Rate: 0.000100

Epoch 2/50
--------------------------------------------------
Training: 100%|████████| 154/154 [00:44<00:00, 3.47it/s, loss=0.3654]
Validation: 100%|████████| 17/17 [00:03<00:00, 5.18it/s]
Train Loss: 0.3654 | Val Loss: 0.3201
✓ 保存最佳模型 (Val Loss: 0.3201)
Learning Rate: 0.000100

...

Epoch 50/50
--------------------------------------------------
Training: 100%|████████| 154/154 [00:43<00:00, 3.52it/s, loss=0.0823]
Validation: 100%|████████| 17/17 [00:03<00:00, 5.25it/s]
Train Loss: 0.0823 | Val Loss: 0.0956
Learning Rate: 0.000025

訓練完成！
最佳 Epoch: 43
最佳損失: 0.0891
✓ 訓練曲線已保存到: checkpoints/training_history.png

✓ 訓練完成！模型已保存到: checkpoints
```

### 訓練時間估計

**使用 RTX 5090（你的 GPU）：**

| 配置 | Batch Size | Epochs | 預計時間 |
|------|------------|--------|---------|
| 快速測試 | 64 | 10 | ~30 分鐘 |
| 標準訓練 | 64 | 50 | ~2.5 小時 |
| 深度訓練 | 32 | 100 | ~6 小時 |

**每個 epoch 約 3 分鐘**（batch_size=64）

## 🎯 訓練目標

### Loss 預期變化

```
初始 Loss: ~0.45-0.50（ImageNet 預訓練）
  ↓
經過 10 epochs: ~0.30-0.35
  ↓
經過 30 epochs: ~0.15-0.20
  ↓
經過 50 epochs: ~0.08-0.12（收斂）
```

### 判斷訓練效果

**✅ 訓練良好的標誌：**
- Train Loss 穩定下降
- Val Loss 跟隨 Train Loss 下降
- Val Loss 在 epoch 30-40 後趨於穩定
- 最終 Val Loss < 0.15

**⚠️ 需要調整的標誌：**
- Val Loss 不下降（學習率太大或太小）
- Val Loss 比 Train Loss 高很多（過擬合）
- Loss 震盪（學習率太大）

## 🔍 監控訓練

### 1. 查看訓練曲線

訓練完成後查看 `training_history.png`：

```python
# 或手動繪製
import matplotlib.pyplot as plt
import torch

checkpoint = torch.load('checkpoints/best_model.pth')
history = checkpoint['history']

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['val_loss'], label='Val')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(history['learning_rate'])
plt.xlabel('Epoch')
plt.ylabel('Learning Rate')
plt.grid(True)

plt.tight_layout()
plt.savefig('my_history.png')
```

### 2. 使用 TensorBoard（可選）

如果想要更詳細的監控，可以添加 TensorBoard：

```bash
# 安裝
pip install tensorboard

# 在訓練腳本中添加
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('runs/cell_tracking')

# 記錄
writer.add_scalar('Loss/train', train_loss, epoch)
writer.add_scalar('Loss/val', val_loss, epoch)

# 查看
tensorboard --logdir runs/
```

## 🎓 訓練技巧

### 1. 學習率調整

**學習率過大：**
- 症狀：Loss 震盪、不收斂
- 解決：降低學習率（1e-4 → 5e-5）

**學習率過小：**
- 症狀：Loss 下降太慢
- 解決：提高學習率（1e-4 → 3e-4）

### 2. Batch Size 調整

**記憶體不足（CUDA Out of Memory）：**
```
降低 batch size：
64 → 32 → 16

或關閉數據增強：
--no-augment
```

**訓練不穩定：**
```
增加 batch size：
32 → 64 → 128

更大的 batch size = 更穩定的梯度
```

### 3. Margin 調整

**Margin 是 Triplet Loss 的關鍵參數：**

```python
# margin = 0.5（預設）
# 要求：d(anchor, negative) > d(anchor, positive) + 0.5

# margin 太小（0.1-0.3）：
# 容易滿足，模型學習不充分

# margin 太大（1.0-2.0）：
# 難以滿足，訓練困難

# 推薦：0.5-0.7
```

### 4. 防止過擬合

**如果 Val Loss >> Train Loss：**

方法 1：增加數據增強
```bash
# 預設已開啟，效果較好
```

方法 2：減少 Embedding 維度
```bash
--embedding-dim 64  # 從 128 降為 64
```

方法 3：增加驗證集
```bash
--val-split 0.2  # 從 0.1 增加到 0.2
```

方法 4：Early Stopping
```python
# 手動停止訓練（當 val loss 不再改善）
# 程式已內建學習率衰減（ReduceLROnPlateau）
```

## 💾 繼續訓練

如果訓練中斷，可以從檢查點繼續：

```python
# 修改訓練腳本，在創建 trainer 後添加：
trainer.load_checkpoint('checkpoints/checkpoint_epoch_30.pth')

# 然後繼續訓練
trainer.train(num_epochs=50, save_dir='checkpoints')
```

## 🧪 評估模型

訓練完成後，可以評估模型品質：

```python
# 載入模型
model = EfficientNetEmbedding(embedding_dim=128)
checkpoint = torch.load('checkpoints/best_model.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 測試 embedding 效果
# 使用原始 cell_tracker 中的 embedding 測試
```

## 🎯 下一步

訓練完成後：

1. ✅ 獲得 `best_model.pth`
2. 創建新的 EmbeddingExtractor
3. 整合到 cell_tracker
4. 重新追蹤細胞
5. 評估改進效果

## 📝 常見問題

### Q1: 訓練太慢？

**A:** 
- 使用更大的 batch size（如果 GPU 允許）
- 減少 num_workers（可能 I/O 瓶頸）
- 關閉數據增強（--no-augment）

### Q2: 顯存不足？

**A:**
- 降低 batch size
- 使用 gradient accumulation（需修改代碼）
- 使用更小的 embedding_dim

### Q3: 訓練震盪？

**A:**
- 降低學習率
- 增大 batch size
- 減小 margin

### Q4: 驗證損失不下降？

**A:**
- 檢查數據是否正確載入
- 嘗試不同的學習率
- 增加訓練 epochs

### Q5: 想用多 GPU 訓練？

**A:**
需要修改代碼使用 DataParallel：
```python
model = nn.DataParallel(model)
```

## 🎉 開始訓練

```bash
# 推薦配置（針對你的 10905 triplets）
python train_efficientnet.py \
    --triplets triplets_20250130_153022.json \
    --epochs 50 \
    --batch-size 64 \
    --lr 1e-4 \
    --margin 0.5 \
    --embedding-dim 128 \
    --val-split 0.1 \
    --device cuda \
    --save-dir checkpoints_cell_tracking
```

預計訓練時間：**2.5-3 小時**

祝訓練順利！🚀
