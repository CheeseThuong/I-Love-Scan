# I Love Scan — Smart Web Document Scanner (Offline-First PWA)

Ứng dụng quét tài liệu thông minh chạy **100% Client-Side (Zero Backend)** với React 18, TypeScript, Tailwind CSS, Dexie.js (IndexedDB Blob-only), OpenCV.js WASM, ONNX Runtime Web, Tesseract.js (`vie` + `eng`), `pdf-lib` + `@pdf-lib/fontkit`, `pdfjs-dist` và `docx`.

---

## Tính năng chính

### Giai đoạn 1 — Core Offline Document Scanner
- **Lưu trữ 100% Blob (Dexie.js / IndexedDB)**: Toàn bộ ảnh gốc (chuẩn hóa cạnh dài ≤ 2400px), ảnh đã cắt lọc, thumbnail và tệp PDF/DOCX xuất ra được lưu dưới dạng `Blob` (tuyệt đối không lưu Base64).
- **Web Workers bắt buộc**:
  - `src/workers/vision.worker.ts`: OpenCV.js WASM + ONNX Runtime Web (dò 4 góc, cắt phối cảnh, bộ lọc Magic Color / B&W / Thang xám / Làm nét, tính độ nét Laplacian, ghép 2 mặt CCCD).
  - `src/workers/ocr.worker.ts`: Kiến trúc `IOcrEngine` với `TesseractOcrEngine` offline (`vie+eng`), sẵn sàng thay thế bằng `PaddleOnnxOcrEngine`.
  - `src/workers/export.worker.ts`: Tạo PDF chuẩn, Searchable PDF (nhúng font tiếng Việt `public/fonts/Roboto-Regular.ttf` qua `@pdf-lib/fontkit`, lớp chữ ẩn Unicode, Watermark chéo, số trang) và Word `.docx`.
- **Responsive Dual-UX**:
  - **Mobile**: Bottom navigation ưu tiên nút Camera chụp hàng loạt & Web Share API.
  - **Desktop**: Kéo thả nhiều ảnh/PDF, lưới sắp xếp trang (Grid), màn hình chia đôi (ảnh gốc + khung từ OCR — văn bản chỉnh sửa).

### Giai đoạn 2 — Live AI Camera & Auto-Capture
- **Fullscreen Live Camera (`CameraScanner.tsx`)**:
  - `navigator.mediaDevices.getUserMedia` ưu tiên camera sau (`facingMode: "environment"`) ở độ phân giải cao nhất thiết bị hỗ trợ (tự động nâng cấp qua `track.getCapabilities()` tối đa 4K, bật `focusMode: "continuous"` khi có).
  - Nút bật/tắt **đèn Flash (Torch)** tự động hiển thị khi thiết bị hỗ trợ.
  - **3 chế độ chụp**:
    - **Chụp đơn (Single)**: Chụp 1 trang và chuyển thẳng vào không gian làm việc.
    - **Hàng loạt (Batch)**: Lưu liên tiếp vào hàng đợi ngay trong camera để chụp trang kế tiếp không cần thoát.
    - **Ghép 2 mặt CCCD**: Hướng dẫn chụp Mặt trước → Mặt sau theo khung tỷ lệ ISO 7810 ID-1 (`85.6 × 53.98 mm`), tự động cắt phẳng và ghép cả 2 mặt lên 1 trang A4 sắc nét trong `vision.worker.ts`.
- **Hybrid 4-Corner Detector (`OnnxDocDetector` + `OpenCvDocDetector`)**:
  - Tự động nạp model ONNX từ `public/models/doc-seg.onnx` (resize khung hình live về `256×256` để đạt 15–30 FPS).
  - Nếu chưa có file `.onnx` trong `public/models/`, tự động chuyển sang `OpenCvDocDetector` (khử nhiễu giữ biên **Bilateral Filter** + **Multi-threshold Canny** + Otsu mask + chấm điểm contour theo diện tích và độ vuông góc 90°).
- **Overlay đa giác 4 góc mượt thời gian thực**:
  - Ánh xạ chính xác 1:1 theo vùng hiển thị video và làm mượt tọa độ bằng **Exponential Moving Average (`QuadEmaSmoother`)** để khung không bị rung giật.
- **Auto-Capture thông minh (`AutoCaptureController`)**:
  - Chỉ tự động chụp khi đồng thời thỏa mãn **2 điều kiện**:
    1. 4 góc giữ ổn định trong **5 frame liên tiếp** (sai lệch tối đa mỗi trục `< 2%` kích thước khung hình).
    2. Điểm độ nét **Laplacian Variance** trong OpenCV vượt ngưỡng chống mờ (`>= 85` tại ROI chuẩn hóa 320px).
  - Sau khi chụp tự động lưu ngay vào hàng đợi Batch và chờ người dùng đổi trang để chụp tiếp.

---

## Hướng dẫn tích hợp model ONNX (`public/models/doc-seg.onnx`)

Lớp `OnnxDocDetector` (`src/workers/vision/OnnxDocDetector.ts`) tự động kiểm tra và nạp model theo thứ tự ưu tiên sau trong `vision.worker.ts`:

1. `public/models/doc-seg.onnx` *(kèm cấu hình tùy chọn `public/models/doc-seg.json`)* — **Đường dẫn chính cho model Segmentation**
2. `public/models/docaligner-lcnet100.onnx` — *Model corner-heatmap dự phòng (nếu có)*
3. **Fallback tự động sang `OpenCvDocDetector`** (Bilateral + Multi-threshold Canny + Area & Right-Angle Contour Scoring) nếu chưa có file `.onnx` hợp lệ trong `public/models/`.

### 1. Quy chuẩn Input Tensor mặc định

Chỉ cần thả file `.onnx` của bạn vào `public/models/doc-seg.onnx` với đầu vào tương thích:

| Thuộc tính | Giá trị mặc định | Ghi chú |
| --- | --- | --- |
| **Tên tensor** | Tự động đọc `session.inputNames[0]` | Không bắt buộc đặt tên cố định (`images`, `input`, `img`... đều hoạt động) |
| **Kiểu dữ liệu** | `float32` | `ort.Tensor('float32', ...)` |
| **Shape** | `[1, 3, 256, 256]` | Batch = 1, NCHW, resize khung hình live về `256×256` để đạt 15–30 FPS |
| **Thứ tự kênh màu** | `RGB` | Có thể đổi sang `BGR` qua `doc-seg.json` |
| **Chuẩn hóa pixel** | `(pixel / 255.0 - mean) / std` | Mặc định ImageNet: `mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]` |

### 2. Quy chuẩn Output Tensor được hỗ trợ tự động

Khi khởi tạo, `OnnxDocDetector` tự động chạy 1 bước warm-up và kiểm tra `output.dims` của `session.outputNames[0]`:

| Dạng Output Tensor | Loại model | Cách giải mã sang 4 góc `[TL, TR, BR, BL]` |
| --- | --- | --- |
| `[1, 1, H, W]` hoặc `[1, H, W]` | **Binary Segmentation** (xác suất `[0..1]` hoặc raw logits) | Tự nhận diện logits (áp dụng Sigmoid nếu giá trị ngoài `[0,1]`), ngưỡng hóa `>= threshold` (`0.5`), lọc hình thái học OpenCV, tìm contour lớn nhất → `convexHull` → `approxPolyDP` (fallback sang extreme points / `minAreaRect`). |
| `[1, 2, H, W]` | **2-Class Segmentation** (`channel 0 = background`, `channel 1 = document`) | Tự nhận diện xác suất softmax hoặc raw logits (áp dụng softmax 2 lớp), lấy kênh `1` làm mask tài liệu và trích 4 góc bằng OpenCV. |
| `[1, 4, H, W]` | **4-Corner Heatmap** (VD: DocAligner PP-LCNet100) | 4 kênh ứng với `[TL, TR, BR, BL]`, tính trọng tâm sub-pixel quanh cực đại heatmap từng góc. |

> **Lưu ý về tọa độ**: Vì khung hình live được resize trực tiếp (stretch) về `256×256` (không letterbox), tọa độ `(x / W, y / H)` trích ra từ mask/heatmap ánh xạ thẳng thành tọa độ chuẩn hóa `[0..1]` của khung hình gốc ở mọi tỷ lệ (4:3, 16:9, dọc/ngang).

### 3. Tùy chỉnh tiền xử lý qua file cấu hình tùy chọn `public/models/doc-seg.json`

Nếu model segmentation của bạn dùng chuẩn hóa `[0, 1]` (không trừ ImageNet mean/std), dùng `BGR`, hoặc kích thước khác (VD `320×320`), chỉ cần đặt thêm file `public/models/doc-seg.json` cạnh `doc-seg.onnx`:

```json
{
  "inputSize": 256,
  "channelOrder": "rgb",
  "pixelScale": 255,
  "mean": [0, 0, 0],
  "std": [1, 1, 1],
  "threshold": 0.5
}
```

### 4. Cách kiểm tra nhanh sau khi thả `public/models/doc-seg.onnx`

1. Chép model vào `public/models/doc-seg.onnx` (và `doc-seg.json` nếu cần).
2. Chạy `npm run build` để Workbox PWA tự động đưa `doc-seg.onnx` vào precache offline (`globPatterns` đã bật sẵn `*.onnx`).
3. Mở ứng dụng → góc dưới sidebar hiển thị `Vision Worker: OpenCV ✓ • ONNX Seg ✓` và trên màn hình Camera live hiển thị badge `ONNX Seg • XX FPS`.

---

## Cài đặt & Chạy cục bộ

```powershell
# 1. Cài đặt phụ thuộc
npm install

# 2. Sao chép WASM cục bộ (OpenCV, ONNX Runtime, Tesseract, pdf.js) & tạo icon PWA
npm run prepare-assets

# 3. Tải font tiếng Việt (Roboto-Regular.ttf), tessdata (vie/eng) và model ONNX mặc định
node scripts/download-offline-models.mjs

# 4. Chạy dev server HTTPS qua LAN (bật sẵn @vitejs/plugin-basic-ssl + COOP/COEP)
npm run dev

# 5. Build production PWA & chạy bộ kiểm thử tự động
npm run build
npm run verify
```

### Kiểm thử Camera trên điện thoại qua mạng LAN
- Vite bật sẵn `@vitejs/plugin-basic-ssl` và header `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`.
- Chạy `npm run dev`, mở địa chỉ `https://<LAN-IP>:5173` trên trình duyệt điện thoại (chấp nhận chứng chỉ tự ký cục bộ) để sử dụng đầy đủ Camera sau độ phân giải cao, đèn Flash (Torch), Web Share API và WASM đa luồng (`SharedArrayBuffer`).

