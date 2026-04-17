# -*- coding: utf-8 -*-
import cv2
import os
import google.generativeai as genai
from dotenv import load_dotenv
import PIL.Image
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
# 1. Cấu hình hệ thống
load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=api_key)

# Dùng bản Pro hoặc Flash tùy ông, Flash thì nhanh và rẻ hơn
model_gemini = genai.GenerativeModel('gemini-2.5-flash') 

yolo_model = YOLO("best2.pt") 

SYSTEM_PROMPT = """
Bạn là chuyên gia OCR và phân tích tài liệu tiếng Việt. 
Nhiệm vụ của bạn là đọc nội dung từ hình ảnh được cung cấp (đây là một phần nhỏ của trang tài liệu).

QUY TẮC:
1. OCR chính xác: Giữ nguyên nội dung chữ, dấu câu, định dạng.
2. Sửa lỗi tiếng Việt: Nếu phát hiện chữ bị mất dấu hoặc sai chính tả do OCR lỗi, hãy sửa lại cho đúng ngữ cảnh.
3. Định dạng: 
   - Nếu là bảng biểu -> Xuất Markdown Table.
   - Nếu là tiêu đề -> Xuất dạng # Header.
   - Nếu là công thức -> Xuất dạng LaTeX hoặc văn bản dễ đọc.
4. Chỉ trả về nội dung OCR, không giải thích gì thêm.
"""

def process_with_gemini(crop_pil_img):
    """Gửi ảnh nhỏ cho Gemini xử lý OCR và sửa dấu"""
    try:
        response = model_gemini.generate_content([SYSTEM_PROMPT, crop_pil_img])
        return response.text.strip()
    except Exception as e:
        return f"Lỗi OCR: {e}"
    

def tien_xu_ly_anh_improved(cv_img):
    print("--- Đang tiền xử lý (Hough lines Deskew & Gaussian Sharpening)... ---")
    
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 50, 150)
    lines = cv2.HoughLinesP(edged, 1, np.pi/180, 100, minLineLength=100, maxLineGap=10)
    
    if lines is not None:
        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            angles.append(angle)

        filtered_angles = [a for a in angles if abs(a) < 15] # 15 độ là dải lọc phổ biến
        
        if len(filtered_angles) > 0:
            median_angle = np.median(filtered_angles)
            
            if abs(median_angle) > 0.5:
                print(f"-> Phát hiện ảnh nghiêng {median_angle:.2f} độ (theo Hough lines). Đang xoay lại...")
                (h, w) = cv_img.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
                cv_img = cv2.warpAffine(cv_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    alpha = 1.5   
    beta = -0.5  

    blurred_cv = cv2.GaussianBlur(cv_img, (0, 0), sigmaX=3) 
    img_sharpened = cv2.addWeighted(cv_img, alpha, blurred_cv, beta, 0)
    
    return img_sharpened
    
# 4. Đọc và xử lý ảnh gốc
img_path = "baodemo.jpg"
if not os.path.exists(img_path):
    print(f"Không thấy ảnh {img_path} đâu cả!")
    exit()

raw_img = cv2.imread(img_path)
cv_img = tien_xu_ly_anh_improved(raw_img)
output_img = cv_img.copy()

results = yolo_model.predict(cv_img, conf=0.5, iou=0.4)
blocks_result = []

for i, box in enumerate(results[0].boxes):
    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
    cls_id = int(box.cls[0])
    label_name = yolo_model.names[cls_id]


    margin = 10
    h, w, _ = cv_img.shape
    y1_m, y2_m = max(0, y1-margin), min(h, y2+margin)
    x1_m, x2_m = max(0, x1-margin), min(w, x2+margin)
    crop_cv = cv_img[y1_m:y2_m, x1_m:x2_m]

    # Chuyển đổi để gửi cho Gemini
    crop_rgb = cv2.cvtColor(crop_cv, cv2.COLOR_BGR2RGB)
    crop_pil = PIL.Image.fromarray(crop_rgb)

    print(f"Đang xử lý Khối {i+1} ({label_name})...")
    
    content = process_with_gemini(crop_pil)
    
    blocks_result.append({
        "id": i+1,
        "type": label_name,
        "content": content,
        "box": [x1, y1, x2, y2]
    })

# ... (Giữ nguyên các phần trên cho đến hết vòng lặp for)

# 6. Hiển thị kết quả ra màn hình
print("\n" + "="*50)
for b in blocks_result:
    print(f"\n[KHỐI {b['id']} - LOẠI: {b['type'].upper()}]")
    print(b['content'])
    
    # Vẽ box lên ảnh để hiển thị
    cv2.rectangle(output_img, (b['box'][0], b['box'][1]), (b['box'][2], b['box'][3]), (0, 0, 255), 2)
    cv2.putText(output_img, f"#{b['id']} {b['type']}", (b['box'][0], b['box'][1]-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

plt.imshow(cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB))
plt.title("bản demo của Đức làm xử lý hình ảnh")
plt.axis("off") 
plt.show() 