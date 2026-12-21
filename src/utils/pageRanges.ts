import type { PdfSplitMode } from '../types/scanner';

export interface SplitPartPlan {
  label: string;
  fileSuffix: string;
  /** 0-indexed page indices */
  indices: number[];
}

export interface SplitPlanResult {
  parts: SplitPartPlan[];
  error: string | null;
}

/**
 * Parses human-friendly custom page ranges (1-indexed), e.g.:
 *   "1-3, 5, 8-12" -> 3 split PDF parts: [0,1,2], [4], [7,8,9,10,11]
 * Also supports "every-n" chunking and "single-pages" splitting.
 */
export function buildSplitPlan(
  mode: PdfSplitMode,
  totalPages: number,
  options: { rangesText?: string; everyN?: number }
): SplitPlanResult {
  if (totalPages <= 0) {
    return { parts: [], error: 'Tài liệu chưa có trang nào.' };
  }

  if (mode === 'single-pages') {
    const parts: SplitPartPlan[] = Array.from({ length: totalPages }, (_, i) => {
      const num = String(i + 1).padStart(2, '0');
      return {
        label: `Trang ${i + 1}`,
        fileSuffix: `trang-${num}`,
        indices: [i],
      };
    });
    return { parts, error: null };
  }

  if (mode === 'every-n') {
    const n = Math.floor(Number(options.everyN) || 0);
    if (n < 1) {
      return { parts: [], error: 'Số trang mỗi tệp (N) phải lớn hơn hoặc bằng 1.' };
    }
    const parts: SplitPartPlan[] = [];
    for (let start = 0; start < totalPages; start += n) {
      const end = Math.min(totalPages - 1, start + n - 1);
      const indices: number[] = [];
      for (let i = start; i <= end; i++) indices.push(i);
      const partIdx = parts.length + 1;
      parts.push({
        label: start === end ? `Trang ${start + 1}` : `Trang ${start + 1}–${end + 1}`,
        fileSuffix: `phan-${String(partIdx).padStart(2, '0')}-tr${start + 1}-${end + 1}`,
        indices,
      });
    }
    return { parts, error: null };
  }

  // mode === 'ranges' (e.g. "1-3, 5, 8-12")
  const raw = (options.rangesText ?? '').trim();
  if (!raw) {
    return {
      parts: [],
      error: `Nhập khoảng trang cần tách (VD: 1-${Math.min(2, totalPages)}, ${totalPages}).`,
    };
  }

  const tokens = raw
    .split(/[,;]+/)
    .map((t) => t.trim())
    .filter(Boolean);
  if (tokens.length === 0) {
    return { parts: [], error: 'Không tìm thấy khoảng trang hợp lệ.' };
  }

  const parts: SplitPartPlan[] = [];
  for (let tIdx = 0; tIdx < tokens.length; tIdx++) {
    const token = tokens[tIdx];
    const match = /^(\d+)(?:\s*-\s*(\d+))?$/.exec(token);
    if (!match) {
      return {
        parts: [],
        error: `Cú pháp không hợp lệ tại "${token}". Dùng dạng "1-3, 5, 8-10".`,
      };
    }

    const start1 = Number(match[1]);
    const end1 = match[2] !== undefined ? Number(match[2]) : start1;
    if (start1 < 1 || end1 < 1 || start1 > totalPages || end1 > totalPages) {
      return {
        parts: [],
        error: `Khoảng "${token}" vượt quá tổng số ${totalPages} trang.`,
      };
    }
    if (start1 > end1) {
      return {
        parts: [],
        error: `Trang bắt đầu phải nhỏ hơn hoặc bằng trang kết thúc ("${token}").`,
      };
    }

    const indices: number[] = [];
    for (let p = start1; p <= end1; p++) indices.push(p - 1);
    parts.push({
      label: start1 === end1 ? `Trang ${start1}` : `Trang ${start1}–${end1}`,
      fileSuffix:
        start1 === end1
          ? `phan-${String(tIdx + 1).padStart(2, '0')}-tr${start1}`
          : `phan-${String(tIdx + 1).padStart(2, '0')}-tr${start1}-${end1}`,
      indices,
    });
  }

  return { parts, error: null };
}

