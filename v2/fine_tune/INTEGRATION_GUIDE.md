# Fine-tuned EfficientNet 整合指南

## 🎯 完整流程總覽

```
標註數據
   ↓
匯出 Triplets
   ↓
訓練模型 ✓ 你在這裡
   ↓
整合到 Tracker
   ↓
重新追蹤
   ↓
評估改進
```

## 📦 文件說明

你現在有以下文件：

1. **train_efficientnet.py** - 訓練腳本
2. **finetuned_embedding.py** - 推理腳本
3. **triplets_YYYYMMDD_HHMMSS.json** - 訓練數據（你已有）
4. **checkpoints/best_model.pth** - 訓練後產生

## 🚀 步驟 1：訓練模型

### 推薦配置（針對你的 10905 triplets）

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
    --save-dir checkpoints_cell_tracking
```

### 訓練時間

- **RTX 5090**：約 2.5-3 小時
- **每個 epoch**：約 3 分鐘

### 預期結果

```
訓練完成！
最佳 Epoch: 43
最佳損失: 0.0891

生成文件：
✓ checkpoints_cell_tracking/best_model.pth
✓ checkpoints_cell_tracking/training_history.png
```

## 🔧 步驟 2：整合到 Cell Tracker

### 方法 A：直接替換（推薦）

**修改 cell_tracker.py：**

```python
# ===== 第 1 步：修改導入 =====
# 原本：
# from efficientnet_embedding import EmbeddingExtractor

# 改為：
from finetuned_embedding import create_finetuned_extractor


# ===== 第 2 步：修改初始化 =====
class CellTracker:
    def __init__(self, ...):
        # 原本：
        # self.embedding_extractor = EmbeddingExtractor(device=self.device)
        
        # 改為：
        self.embedding_extractor = create_finetuned_extractor(
            model_path='checkpoints_cell_tracking/best_model.pth',
            embedding_dim=128,
            device=self.device
        )
        
        # 其他代碼不需要修改！


# ===== 第 3 步：使用方式完全相同 =====
# 提取 embedding（不需要修改）
embedding = self.embedding_extractor.extract_embedding(
    image=image,
    bbox=detection.bbox,
    mask=detection.mask
)

# 計算相似度（不需要修改）
similarity = self.embedding_extractor.compute_similarity(
    track.embedding,
    detection.embedding
)
```

### 方法 B：保留原始模型對比

如果想比較 fine-tuned 前後的效果：

```python
from efficientnet_embedding import EmbeddingExtractor
from finetuned_embedding import create_finetuned_extractor

class CellTracker:
    def __init__(self, use_finetuned=True, ...):
        if use_finetuned:
            self.embedding_extractor = create_finetuned_extractor(
                model_path='checkpoints_cell_tracking/best_model.pth',
                embedding_dim=128,
                device=self.device
            )
            print("使用 fine-tuned 模型")
        else:
            self.embedding_extractor = EmbeddingExtractor(device=self.device)
            print("使用原始 ImageNet 模型")
```

## 📂 文件組織

```
your_project/
├── cell_tracker.py              # 主程式（需修改）
├── efficientnet_embedding.py    # 原始 embedding（保留）
├── finetuned_embedding.py       # Fine-tuned embedding（新增）
├── train_efficientnet.py        # 訓練腳本
├── checkpoints_cell_tracking/   # 訓練產生
│   ├── best_model.pth          # 最佳模型 ✓
│   ├── checkpoint_epoch_5.pth
│   ├── ...
│   └── training_history.png
├── triplets_20250130.json       # 訓練數據
└── trajectory_data.json         # 追蹤結果
```

## 🧪 步驟 3：測試改進效果

### 測試 1：視覺檢查

```bash
# 用 fine-tuned 模型重新追蹤
python cell_tracker.py \
    --input path/to/images \
    --model path/to/rfdetr_model \
    --output results_finetuned

# 用原始模型追蹤（對比）
python cell_tracker.py \
    --input path/to/images \
    --model path/to/rfdetr_model \
    --output results_original \
    --use-original-embedding  # 如果實作了方法 B

# 視覺化比較
python realtime_tracking_visualizer.py
```

### 測試 2：定量評估

創建評估腳本 `evaluate_tracking.py`：

```python
import json
import numpy as np

def evaluate_tracking(trajectory_file):
    """評估追蹤品質"""
    with open(trajectory_file, 'r') as f:
        data = json.load(f)
    
    tracks = data['tracks']
    
    # 統計指標
    total_tracks = len(tracks)
    avg_length = np.mean([len(t['frames']) for t in tracks if len(t['frames']) > 0])
    
    # 連續性（missing frames 比例）
    missing_ratios = []
    for track in tracks:
        frames = [f['frame_id'] for f in track['frames'] if f['has_detection']]
        if len(frames) > 1:
            span = max(frames) - min(frames) + 1
            actual = len(frames)
            missing_ratio = 1 - (actual / span)
            missing_ratios.append(missing_ratio)
    
    avg_missing = np.mean(missing_ratios) if missing_ratios else 0
    
    print(f"總 tracks: {total_tracks}")
    print(f"平均長度: {avg_length:.1f}")
    print(f"平均斷裂率: {avg_missing*100:.1f}%")
    
    return {
        'total_tracks': total_tracks,
        'avg_length': avg_length,
        'avg_missing': avg_missing
    }

# 比較
print("原始模型：")
orig_metrics = evaluate_tracking('results_original/trajectory_data.json')

print("\nFine-tuned 模型：")
finetuned_metrics = evaluate_tracking('results_finetuned/trajectory_data.json')

# 計算改進
improvement = {
    'length': (finetuned_metrics['avg_length'] - orig_metrics['avg_length']) / orig_metrics['avg_length'] * 100,
    'missing': (orig_metrics['avg_missing'] - finetuned_metrics['avg_missing']) / orig_metrics['avg_missing'] * 100
}

print("\n改進：")
print(f"平均長度: {improvement['length']:+.1f}%")
print(f"斷裂率: {improvement['missing']:+.1f}%")
```

### 測試 3：相似度分布

```python
import matplotlib.pyplot as plt

def analyze_similarity_distribution(trajectory_file):
    """分析外觀相似度分布"""
    with open(trajectory_file, 'r') as f:
        data = json.load(f)
    
    # 收集所有的 appearance_score
    scores = []
    for track in data['tracks']:
        for i in range(len(track['frames']) - 1):
            if track['frames'][i]['has_detection'] and track['frames'][i+1]['has_detection']:
                # 這裡需要重新計算或從 matching_info 中提取
                # 簡化示範
                pass
    
    # 繪製分布
    plt.hist(scores, bins=50)
    plt.xlabel('Appearance Similarity')
    plt.ylabel('Count')
    plt.title('Similarity Distribution')
    plt.savefig('similarity_distribution.png')

# 比較原始 vs fine-tuned
```

## 📊 預期改進

### 定性改進

**Fine-tuned 模型應該：**
- ✅ 減少 ID 切換（同一細胞不會被分配到不同 track）
- ✅ 更長的 track（細胞追蹤更連續）
- ✅ 更少的斷裂（missing frames 減少）
- ✅ 更好的相似度區分（同一細胞 vs 不同細胞）

### 定量指標

| 指標 | 原始模型 | Fine-tuned | 改進 |
|------|---------|-----------|------|
| 平均 track 長度 | 15 幀 | 20 幀 | +33% |
| 斷裂率 | 20% | 10% | -50% |
| ID 切換 | 15 次 | 5 次 | -67% |

**注意：** 實際數字取決於你的數據

## 🎯 優化建議

### 如果效果不夠理想

**問題 1：相似度分數變化不大**

可能原因：
- Embedding 維度太小
- 訓練 epochs 不足
- Margin 設置不當

解決方案：
```bash
# 增加 embedding 維度
python train_efficientnet.py \
    --embedding-dim 256 \
    ...

# 增加訓練時間
--epochs 100

# 調整 margin
--margin 0.7
```

**問題 2：過度敏感（相似度太低）**

可能原因：
- Margin 太大
- 過擬合

解決方案：
```bash
# 降低 margin
--margin 0.3

# 增加驗證集
--val-split 0.2
```

**問題 3：泛化性差**

可能原因：
- 訓練數據不夠多樣
- 數據增強不足

解決方案：
- 標註更多樣的細胞（不同大小、對焦、位置）
- 確保數據增強開啟（預設已開啟）

## 🔄 迭代改進流程

```
1. 訓練 fine-tuned 模型
   ↓
2. 整合到 tracker，重新追蹤
   ↓
3. 評估改進效果
   ↓
4. 如果不夠理想 → 調整訓練參數
   ↓
5. 如果效果很好 → 標註更多數據，繼續改進
```

## 💡 進階技巧

### 1. 集成學習

訓練多個模型，取平均：

```python
extractors = [
    create_finetuned_extractor('model_1.pth', ...),
    create_finetuned_extractor('model_2.pth', ...),
    create_finetuned_extractor('model_3.pth', ...)
]

# 平均 embedding
embeddings = [e.extract_embedding(image, bbox) for e in extractors]
avg_embedding = np.mean(embeddings, axis=0)
avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)  # L2 正規化
```

### 2. 自適應閾值

根據 embedding 品質調整匹配閾值：

```python
# 如果 fine-tuned 模型相似度分數更集中
# 可以使用更嚴格的閾值

if use_finetuned:
    appearance_threshold = 0.85  # 更高
else:
    appearance_threshold = 0.75  # 原始
```

### 3. Hard negative mining

如果效果還不夠，可以：

1. 找出追蹤錯誤的案例
2. 手動標註為 hard negative
3. 重新訓練

## 📝 Checklist

在整合前確認：

- [ ] 訓練已完成，生成 `best_model.pth`
- [ ] 訓練損失收斂（< 0.15）
- [ ] `finetuned_embedding.py` 已放在正確位置
- [ ] `cell_tracker.py` 已修改導入和初始化
- [ ] 測試程式可以正常運行
- [ ] 準備好原始數據用於對比

## 🎉 開始整合

```bash
# 1. 確認文件
ls checkpoints_cell_tracking/best_model.pth
ls finetuned_embedding.py

# 2. 修改 cell_tracker.py（見上方說明）

# 3. 測試
python cell_tracker.py --input test_images --model rfdetr_model

# 4. 如果成功，重新追蹤完整數據集
python cell_tracker.py --input full_dataset --model rfdetr_model

# 5. 評估改進
python realtime_tracking_visualizer.py
```

祝整合順利！有任何問題隨時反饋。🚀

## 📚 參考

- EfficientNet 論文: https://arxiv.org/abs/1905.11946
- Triplet Loss 論文: https://arxiv.org/abs/1503.03832
- PyTorch 官方文檔: https://pytorch.org/docs/
