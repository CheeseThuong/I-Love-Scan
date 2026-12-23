# I Love Scan — Offline Vietnamese OCR ONNX Export (`ml/ocr/`)

Thư mục này cung cấp pipeline xuất model OCR tiếng Việt (cả **chữ in** lẫn **chữ viết tay**) chạy **100% Client-Side Offline** bằng `onnxruntime-web/wasm` trong `src/workers/ocr.worker.ts`.

## 1. Xuất bộ PP-OCRv4 Det + Vietnamese Rec INT8 (`3.33 MB`)

```powershell
ml\.venv\Scripts\python.exe ml\ocr\export_paddle_vi_onnx.py
```

Tự động tải **PP-OCRv4 Mobile Detection** (`ch_PP-OCRv4_det_infer.onnx`, Apache-2.0) và **Vietnamese Full-Diacritic Mobile Recognition** (`ppocrv5_vi_rec.onnx` + `vi_dict.txt`, 926 ký tự phủ 134/134 chữ cái tiếng Việt có dấu), chuẩn hóa `opset 17`, lượng tử hóa động INT8 và xuất trực tiếp vào `public/models/ocr/`:
- `ppocr_det_int8.onnx` (`1.28 MB`)
- `ppocr_rec_vi_int8.onnx` (`2.05 MB`)
- `vi_dict.txt` (926 ký tự)
- `ocr_manifest.json`

## 2. Xuất VietOCR ONNX chuyên biệt Chữ viết tay Tiếng Việt (`vgg_transformer` INT8)

```powershell
ml\.venv\Scripts\python.exe ml\ocr\export_vietocr_onnx.py
```

Tự động tải bộ trọng số Apache-2.0 **VietOCR Vietnamese Handwriting** (`vudang449/vietocr-vietnamese-handwriting`, tinh chỉnh trên 56.669 dòng chữ viết tay `5CD-AI/Viet-Handwriting-OCR-v2`, CER trung vị 3,2%), lượng tử hóa INT8 tương thích `onnxruntime-web/wasm`, kiểm định độ chính xác trên chữ + số tiếng Việt (`sim = 1.0000`) và xuất trực tiếp vào `public/models/ocr/`:
- `vietocr_encoder.onnx` (`28.11 MB` INT8) — Input `[1, 3, 32, W]` RGB `[0..1]`, Output `memory [S, 1, 256]`
- `vietocr_decoder.onnx` (`14.31 MB` INT8) — Input `tokens [T, 1]` + `memory`, Output `logits [1, 233]`
- `vietocr_vocab.json` (233 ký tự + metadata I/O & SHA-256)

> Các model trong `public/models/ocr/` được loại khỏi precache khởi động trong `vite.config.ts` và chỉ tải lười (Lazy-Load) vào CacheStorage (`scanner-ocr-onnx-v1`) khi người dùng kích hoạt chế độ **Pro ONNX (Offline)** / **Đọc chữ viết tay (VietOCR)**. Nếu không có file VietOCR cục bộ, ứng dụng tự động fallback mượt về `PaddleOCR + Form Preprocessor + viPostProcessor`.
