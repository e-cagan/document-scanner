import cv2
import numpy as np
import os
import random

# -------------------------- Yardımcı fonksiyonlar -----------------------------
def resize_keep_aspect(img, long_edge=1500):
    h, w = img.shape[:2]
    if max(h, w) == long_edge:
        return img
    if h >= w:
        scale = long_edge / float(h)
        new_h, new_w = long_edge, int(w * scale)
    else:
        scale = long_edge / float(w)
        new_w, new_h = long_edge, int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

def order_corners(pts):
    # pts: (4,2) float32
    # Sıralama: TL, TR, BR, BL
    s = pts.sum(axis=1)        # x+y
    diff = np.diff(pts, axis=1) # x - y
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)

def four_point_transform(img, pts):
    # Köşelerden hedef boyutu belirle (kenar uzunluklarını ölç)
    tl, tr, br, bl = order_corners(pts)
    widthA  = np.linalg.norm(br - bl)
    widthB  = np.linalg.norm(tr - tl)
    maxW = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxH = int(max(heightA, heightB))

    dst = np.array([[0, 0],
                    [maxW - 1, 0],
                    [maxW - 1, maxH - 1],
                    [0, maxH - 1]], dtype=np.float32)

    M = cv2.getPerspectiveTransform(np.array([tl, tr, br, bl], dtype=np.float32), dst)
    warped = cv2.warpPerspective(img, M, (maxW, maxH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return warped

# -------------------------- Görsel seçimi -------------------------------------
ROOT_DIR = []
ROOT_PATH = "data/raw/frames"
for d in os.listdir(ROOT_PATH):
    dir_path = os.path.join(ROOT_PATH, d)
    if not os.path.isdir(dir_path):
        continue
    for img_name in os.listdir(dir_path):
        if img_name.lower().endswith(".png"):
            ROOT_DIR.append(os.path.join(dir_path, img_name))

assert len(ROOT_DIR) > 0, "ROOT_DIR boş: PNG bulunamadı."
img = cv2.imread(filename=random.choice(ROOT_DIR))

# -------------------------- Preprocessing Pipeline ----------------------------
# 1) Resize (aspect korunur)
img_resized = resize_keep_aspect(img, long_edge=1500)

# 2) Gri + Gürültü azaltma (kenarı koruyarak hafif)
gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), sigmaX=0)

# 3) Kenar ve maske toparlama
edges = cv2.Canny(blur, threshold1=75, threshold2=225, apertureSize=3, L2gradient=False)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
# Close ile kenar boşluklarını kapat, konturu tek parça yap
closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)

# 4) Kontur bulma ve en iyi 4-geni seçme
cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
h_img, w_img = gray.shape[:2]
img_area = h_img * w_img

quad = None
best_area = 0
for c in cnts:
    area = cv2.contourArea(c)
    if area < 0.15 * img_area or area > 0.98 * img_area:
        continue  # çok küçük/büyükleri ele
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4 and cv2.isContourConvex(approx):
        # En büyük geçerli dörtgeni seç
        if area > best_area:
            best_area = area
            quad = approx.reshape(-1, 2).astype(np.float32)

# Fallback: 4-gen bulunamazsa en büyük konturu al ve yine approx dene
if quad is None and len(cnts) > 0:
    c = max(cnts, key=cv2.contourArea)
    peri = cv2.arcLength(c, True)
    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) >= 4:
        # En iyi 4 noktayı seç (en basit: ilk 4); daha iyisi: min-area-rect köşeleri
        approx = approx[:4]
        quad = approx.reshape(-1, 2).astype(np.float32)

# 5) Perspektif düzeltme (warp)
warped = img_resized.copy()
if quad is not None and quad.shape == (4, 2):
    warped = four_point_transform(img_resized, quad)

# 6) Aydınlatma/gölge normalizasyonu + binarizasyon
warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
# Arka plan tahmini (büyük blur) ile normalize (değişken ışıkta faydalı)
bg = cv2.GaussianBlur(warped_gray, (31, 31), 0)
# divide: aydınlık alanları dengele
norm = cv2.divide(warped_gray, bg, scale=255)

# Kontrastı hafif yükselt (CLAHE)
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
norm_clahe = clahe.apply(norm)

# Binarizasyon: OTSU (homojen ışıkta iyi; değişkende de iş görür)
_, doc_bin = cv2.threshold(norm_clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# 7) Temizlik (küçük lekeleri silmek için hafif open)
clean_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
doc_clean = cv2.morphologyEx(doc_bin, cv2.MORPH_OPEN, clean_kernel, iterations=1)

# ------------------------------------------------------------------------------

# İnceleme için pencereler (istersen kapat/aktif et)
# cv2.imshow('resized', img_resized)
# cv2.imshow('edges', edges)
# cv2.imshow('closed', closed)
# if quad is not None:
#     dbg = img_resized.copy()
#     cv2.drawContours(dbg, [quad.astype(np.int32)], -1, (0,255,0), 2)
#     cv2.imshow('quad', dbg)
# cv2.imshow('warped', warped)
# cv2.imshow('norm_clahe', norm_clahe)

cv2.imshow('doc_clean', doc_clean)

# Resmi kaydet
cv2.imwrite("data/out/random_out.png", doc_clean)
print("Output image saved as random_out.png")

cv2.waitKey(0)
cv2.destroyAllWindows()
