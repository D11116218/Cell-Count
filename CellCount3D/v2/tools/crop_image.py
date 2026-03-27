import os
from PIL import Image
from pathlib import Path

def crop_center(input_folder, output_folder, crop_size=540):
    """
    將指定資料夾中的圖片裁剪出中心區域
    
    Args:
        input_folder: 輸入圖片資料夾路徑
        output_folder: 輸出圖片資料夾路徑
        crop_size: 裁剪尺寸 (預設540x540)
    """
    # 建立輸出資料夾
    os.makedirs(output_folder, exist_ok=True)
    
    # 支援的圖片格式
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # 遍歷輸入資料夾
    input_path = Path(input_folder)
    image_files = [f for f in input_path.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    print(f"找到 {len(image_files)} 張圖片")
    
    for img_file in image_files:
        try:
            # 讀取圖片
            img = Image.open(img_file)
            width, height = img.size
            
            # 計算中心點
            center_x = width // 2
            center_y = height // 2
            
            # 計算裁剪區域
            half_crop = crop_size // 2
            left = center_x - half_crop
            top = center_y - half_crop
            right = center_x + half_crop
            bottom = center_y + half_crop
            
            # 確保裁剪區域在圖片範圍內
            if left < 0 or top < 0 or right > width or bottom > height:
                print(f"警告: {img_file.name} 尺寸 ({width}x{height}) 小於裁剪尺寸，跳過")
                continue
            
            # 裁剪
            cropped_img = img.crop((left, top, right, bottom))
            
            # 儲存
            output_path = Path(output_folder) / img_file.name
            cropped_img.save(output_path)
            
            print(f"✓ {img_file.name}: ({width}x{height}) -> ({crop_size}x{crop_size})")
            
        except Exception as e:
            print(f"✗ 處理 {img_file.name} 時發生錯誤: {e}")

if __name__ == "__main__":
    # 設定路徑
    input_folder = r"DS2026011900000045_DispensingAOI\A11111DS222026AKM2026AKC00TG2026AS7000074\Focus"   # 輸入資料夾
    output_folder = r"cropped_images_A11111DS222026AKM2026AKC00TG2026AS7000074"   # 輸出資料夾
    
    crop_center(input_folder, output_folder, crop_size=540)
    print("完成!")

