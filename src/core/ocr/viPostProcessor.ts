import type { OcrLine, OcrWord } from '../../types/scanner';

/**
 * Vietnamese Administrative OCR Post-Processor (`src/core/ocr/viPostProcessor.ts`):
 *  1. Strips empty-form garbage lines (e.g. "PE se ee ai Pe", "La a i RI Be ER") produced
 *     by dotted lines or paper specks.
 *  2. Performs strictly context-aware handwritten digit repair right after Vietnamese
 *     numeric field cues (`năm sinh`, `CMND số`, `CCCD`, `số ĐT`, `ngày`, `tháng`, `năm`,
 *     `Mã SV`, `Số tiền`), fixing classic digit confusions (D/O/Q->0, I/l/|->1, Z->2, S->5, B->8),
 *     restoring date separators (`DD-MM-YYYY` / `DD/MM/YYYY`), and re-joining split 9–12 digit
 *     CMND/CCCD numbers.
 */

const VIETNAMESE_VOWEL_RX =
  /[aeiouyàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵ]/i;

const COMMON_SHORT_VI_WORDS = new Set([
  'a',
  'à',
  'ạ',
  'ở',
  'ô',
  'ý',
  'ủ',
  'ba',
  'bà',
  'bé',
  'bị',
  'bộ',
  'ca',
  'cả',
  'có',
  'cô',
  'cũ',
  'cứ',
  'da',
  'đã',
  'để',
  'đi',
  'do',
  'đó',
  'độ',
  'đủ',
  'em',
  'gì',
  'hà',
  'họ',
  'hồ',
  'in',
  'kỳ',
  'ký',
  'là',
  'lê',
  'lô',
  'lý',
  'mà',
  'mã',
  'mẹ',
  'mỹ',
  'nợ',
  'nữ',
  'số',
  'sở',
  'tạ',
  'tổ',
  'tờ',
  'từ',
  'tự',
  'tư',
  'tp',
  'tỷ',
  'ủy',
  'và',
  'về',
  'vì',
  'vị',
  'vợ',
  'vũ',
  'xã',
  'xe',
  'xử',
  'đ',
  'v',
]);

/**
 * Detects spurious OCR garbage lines from dotted form rules or scanner speckles,
 * such as `"PE se ee ai Pe"` or `"La a i RI Be ER"`.
 */
export function isGarbageOcrLine(lineText: string, confidence = 100): boolean {
  const trimmed = lineText.trim();
  if (!trimmed) return true;

  // Strip dot leaders / dashes first
  const withoutLeaders = trimmed.replace(/[._\-–—~=*•·]{3,}/g, ' ').trim();
  if (!withoutLeaders) return true;

  const alnum = withoutLeaders.replace(/[^a-zA-Z0-9\u00C0-\u1EF9]/g, '');
  if (alnum.length === 0) return true;

  // Single stray char with low confidence
  if (alnum.length <= 2 && confidence < 65 && !/^\d{1,2}$/.test(alnum)) {
    return true;
  }

  // Punctuation/symbol dominance
  const nonSpace = withoutLeaders.replace(/\s+/g, '');
  if (nonSpace.length >= 4 && alnum.length / nonSpace.length < 0.35) {
    return true;
  }

  const tokens = withoutLeaders.split(/\s+/).filter(Boolean);
  if (tokens.length >= 3) {
    let shortFragmentCount = 0;
    let unknownShortCount = 0;
    let hasLongWord = false;
    let hasDigit = false;

    for (const rawTok of tokens) {
      const cleanTok = rawTok.replace(/[^a-zA-Z0-9\u00C0-\u1EF9]/g, '');
      if (/\d/.test(cleanTok)) hasDigit = true;
      if (cleanTok.length >= 4) hasLongWord = true;
      if (cleanTok.length <= 2) {
        shortFragmentCount++;
        const lower = cleanTok.toLowerCase();
        if (!COMMON_SHORT_VI_WORDS.has(lower) && !/^\d+$/.test(lower)) {
          unknownShortCount++;
        }
      }
    }

    const shortRatio = shortFragmentCount / tokens.length;
    const unknownShortRatio = unknownShortCount / tokens.length;

    // Classic form-dot gibberish: almost all 1-2 char nonsense fragments ("PE se ee ai Pe", "La a i RI Be ER")
    if (!hasLongWord && !hasDigit && shortRatio >= 0.72 && unknownShortRatio >= 0.5) {
      return true;
    }
    if (confidence < 45 && shortRatio >= 0.65 && !hasDigit) {
      return true;
    }
  }

  // Lines with zero digits and zero vowels (pure consonant gibberish like "BTR KLM") unless short acronym
  if (!/\d/.test(alnum) && !VIETNAMESE_VOWEL_RX.test(alnum) && alnum.length > 4) {
    return true;
  }

  return false;
}

/**
 * Maps handwritten digit look-alike characters inside a numeric token ONLY.
 */
function repairNumericTokenChars(token: string): string {
  return token
    .replace(/[DOQo]/g, '0')
    .replace(/[Il|]/g, '1')
    .replace(/[Zz]/g, '2')
    .replace(/[Ss]/g, '5')
    .replace(/B/g, '8');
}

function isDigitLikeToken(tok: string): boolean {
  return /^[0-9DOQoIl|ZzSsB.,/\-:]+$/.test(tok) && /[0-9]/.test(tok);
}

/**
 * Context-Aware Digit Repair:
 * Repairs classic handwritten digit errors strictly inside numeric values immediately
 * following Vietnamese administrative field keywords:
 *   - `năm sinh` / `sinh năm` / `ngày sinh` (e.g. `năm sinh D9-9 1964` -> `năm sinh 09-9-1964`)
 *   - `CMND số` / `số CMND` / `CCCD` / `số ĐT` / `Mã SV` (e.g. `CMND số 22010.6531` -> `CMND số 220106531`)
 *   - `ngày` / `tháng` / `năm` / `số tiền` / `tổng cộng`
 */
export function repairVietnameseAdministrativeText(rawText: string): string {
  let text = rawText;

  // Clean long dotted/underscored form leaders into single spaces
  text = text.replace(/\.{4,}|_{4,}|…{2,}/g, ' ');
  text = text.replace(/[ \t]{2,}/g, ' ');

  // 1. Birth date / Date fields: `năm sinh`, `sinh năm`, `ngày sinh`, `cấp ngày`
  //    Examples: "năm sinh D9-9 1964" -> "năm sinh 09-9-1964", "ngày sinh O5/l2/198B" -> "ngày sinh 05/12/1988"
  text = text.replace(
    /((?:năm\s+sinh|sinh\s+năm|ngày\s+sinh|cấp\s+ngày|sinh\s+ngày)\s*[:.]?\s*)([0-9DOQoIl|ZzSsB]{1,2})\s*([-/.])\s*([0-9DOQoIl|ZzSsB]{1,2})\s*([-/.]|\s+)\s*([0-9DOQoIl|ZzSsB]{2,4})\b/gi,
    (_m, prefix: string, d: string, sep1: string, mo: string, sep2: string, y: string) => {
      const rd = repairNumericTokenChars(d);
      const rmo = repairNumericTokenChars(mo);
      const ry = repairNumericTokenChars(y);
      const cleanSep = sep2.trim() ? sep2.trim() : sep1;
      return `${prefix}${rd}${sep1}${rmo}${cleanSep}${ry}`;
    }
  );

  // Single 4-digit year right after `năm sinh` / `sinh năm` / `năm`
  text = text.replace(
    /((?:năm\s+sinh|sinh\s+năm|năm)\s*[:.]?\s*)([0-9DOQoIl|ZzSsB]{4})\b/gi,
    (_m, prefix: string, yr: string) => {
      if (!/[0-9]/.test(yr)) return _m;
      return `${prefix}${repairNumericTokenChars(yr)}`;
    }
  );

  // Standalone `ngày <d> tháng <m> năm <y>`
  text = text.replace(
    /\b(ngày\s+)([0-9DOQoIl|ZzSsB]{1,2})(\s+tháng\s+)([0-9DOQoIl|ZzSsB]{1,2})(\s+năm\s+)([0-9DOQoIl|ZzSsB]{2,4})\b/gi,
    (_m, k1: string, d: string, k2: string, mo: string, k3: string, y: string) =>
      `${k1}${repairNumericTokenChars(d)}${k2}${repairNumericTokenChars(mo)}${k3}${repairNumericTokenChars(y)}`
  );

  // 2. ID / Phone / Student ID fields: `CMND số`, `số CMND`, `CCCD`, `số ĐT`, `SĐT`, `điện thoại`, `Mã SV`
  //    Merges broken dots/spaces inside 8–12 digit ID numbers: `CMND số 22010.6531` -> `CMND số 220106531`
  text = text.replace(
    /((?:số\s+)?(?:CMND|CCCD|căn\s+cước|chứng\s+minh)(?:\s+số)?|(?:số\s+ĐT|SĐT|điện\s+thoại|Mã\s+SV|MSSV)\s*(?:số)?)\s*([:.]?)\s*([0-9DOQoIl|ZzSsB][0-9DOQoIl|ZzSsB.\s\-]{6,16}[0-9DOQoIl|ZzSsB])/gi,
    (_m, label: string, colon: string, rawNum: string) => {
      const parts = rawNum.trim().split(/[\s.\-]+/).filter(Boolean);
      if (parts.length === 0 || !parts.every((p) => isDigitLikeToken(p) || /^[DOQoIl|ZzSsB]{1,2}$/.test(p))) {
        return _m;
      }
      const repairedDigits = parts.map((p) => repairNumericTokenChars(p)).join('');
      if (!/^\d{8,13}$/.test(repairedDigits)) {
        return _m;
      }
      const sep = colon ? `${colon} ` : ' ';
      return `${label.trim()}${sep}${repairedDigits}`;
    }
  );

  // 3. Monetary amounts right after `số tiền` / `tổng cộng` / `thành tiền`
  text = text.replace(
    /((?:số\s+tiền|tổng\s+cộng|thành\s+tiền)\s*[:.]?\s*)([0-9DOQoIl|ZzSsB][0-9DOQoIl|ZzSsB.,]{2,15})/gi,
    (_m, prefix: string, amt: string) => {
      if (!/[0-9]/.test(amt)) return _m;
      return `${prefix}${repairNumericTokenChars(amt)}`;
    }
  );

  return text.replace(/[ \t]{2,}/g, ' ').trim();
}

/**
 * Post-processes OCR lines & words: filters garbage lines, cleans low-confidence
 * special-char noise tokens, and applies Vietnamese administrative context-aware digit repair.
 */
export function postProcessVietnameseOcr(input: {
  fullText: string;
  lines: OcrLine[];
  words: OcrWord[];
  minWordConfidence?: number;
}): {
  fullText: string;
  lines: OcrLine[];
  words: OcrWord[];
} {
  const minWordConf = input.minWordConfidence ?? 0;

  if (input.lines.length > 0) {
    const cleanLines: OcrLine[] = [];
    const cleanWords: OcrWord[] = [];

    for (const line of input.lines) {
      let lineWords = line.words ?? [];
      if (minWordConf > 0 && lineWords.length > 0) {
        lineWords = lineWords.filter((w) => {
          const hasAlnum = /[a-zA-Z0-9\u00C0-\u1EF9]/.test(w.text);
          if (!hasAlnum && w.confidence < minWordConf) return false;
          if (w.confidence < minWordConf && w.text.length <= 2 && !/^\d+$/.test(w.text)) {
            return false;
          }
          return true;
        });
      }

      const baseLineText =
        lineWords.length > 0
          ? lineWords.map((w) => w.text).join(' ')
          : line.text;
      if (isGarbageOcrLine(baseLineText, line.confidence)) continue;

      const repairedText = repairVietnameseAdministrativeText(baseLineText);
      if (!repairedText || isGarbageOcrLine(repairedText, line.confidence)) continue;

      cleanLines.push({
        ...line,
        text: repairedText,
        words: lineWords,
      });
      cleanWords.push(...lineWords);
    }

    return {
      fullText: cleanLines.map((l) => l.text).join('\n').trim(),
      lines: cleanLines,
      words: cleanWords,
    };
  }

  // Plain-text fallback when engine only produced fullText
  const cleanedLines = input.fullText
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l && !isGarbageOcrLine(l, 70))
    .map((l) => repairVietnameseAdministrativeText(l))
    .filter(Boolean);

  return {
    fullText: cleanedLines.join('\n').trim(),
    lines: [],
    words: input.words,
  };
}

