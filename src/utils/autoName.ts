export interface AutoNameSuggestion {
  /** Clean human-readable title extracted from the OCR header line */
  displayTitle: string;
  /** Diacritic-free file name prefixed with YYYY-MM-DD_ (e.g. 2026-12-21_hop-dong-lao-dong) */
  fileName: string;
  /** Date prefix used (YYYY-MM-DD) */
  datePrefix: string;
}

/**
 * Strips Vietnamese diacritics cleanly (including đ/Đ) into plain ASCII.
 */
export function stripVietnameseDiacritics(input: string): string {
  return input
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/Đ/g, 'D');
}

function formatDatePrefix(date: Date): string {
  const yyyy = date.getFullYear();
  const mm = String(date.getMonth() + 1).padStart(2, '0');
  const dd = String(date.getDate()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd}`;
}

function normalizedLevenshteinSimilarity(a: string, b: string): number {
  if (!a && !b) return 1;
  if (!a || !b) return 0;
  const m = a.length;
  const n = b.length;
  const dp = new Uint16Array(n + 1);
  for (let j = 0; j <= n; j++) dp[j] = j;
  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const cur = dp[j];
      const cost = a.charCodeAt(i - 1) === b.charCodeAt(j - 1) ? 0 : 1;
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + cost);
      prev = cur;
    }
  }
  return Math.max(0, 1 - dp[n] / Math.max(m, n));
}

/**
 * Reference boilerplate headers printed at the top of Vietnamese administrative documents
 * that MUST NEVER be picked as the document file name — even when OCR misspells letters
 * (e.g. `"Độc Lập — Tw Do — Hạnh Phúc"`, `"Cộng 110a Xã Hội Chủ Nghĩa Việt Nam"`).
 */
const BOILERPLATE_PHRASES: readonly { phrase: string; keywords: readonly string[] }[] = [
  {
    phrase: 'cong hoa xa hoi chu nghia viet nam',
    keywords: ['cong', 'hoa', 'xa', 'hoi', 'chu', 'nghia', 'viet', 'nam'],
  },
  {
    phrase: 'doc lap tu do hanh phuc',
    keywords: ['doc', 'lap', 'tu', 'do', 'hanh', 'phuc'],
  },
  {
    phrase: 'kinh gui',
    keywords: ['kinh', 'gui'],
  },
  {
    phrase: 'mau so',
    keywords: ['mau', 'so'],
  },
  {
    phrase: 'ky hieu',
    keywords: ['ky', 'hieu'],
  },
];

const EXACT_BOILERPLATE_PATTERNS: readonly RegExp[] = [
  /^trang\s+\d+(\s*[/\-]\s*\d+)?$/i,
  /^page\s+\d+(\s*(of|[/\-])\s*\d+)?$/i,
  /^so\s*[:.]?\s*[\d/\-a-z]+$/i,
  /^ngay\s+\d+\s+thang\s+\d+\s+nam\s+\d+/i,
  /^(kinh\s+gui|mau\s+so|ky\s+hieu)\b/i,
  /^ubnd\b/i,
  /^uy\s+ban\s+nhan\s+dan\b/i,
];

/** High-signal Vietnamese document title prefixes prioritized over arbitrary body lines */
const PREFERRED_TITLE_PREFIXES: readonly RegExp[] = [
  /^don\s+(xin|de\s+nghi|khieu\s+nai|dang\s+ky|cam\s+ket|trinh|thoa\s+thuan)\b/i,
  /^bien\s+(lai|ban)\b/i,
  /^hop\s+dong\b/i,
  /^giay\s+(chung\s+nhan|xac\s+nhan|uy\s+quyen|khai\s+sinh|dang\s+ky|de\s+nghi|bien\s+nhan|cam\s+ket|phep)\b/i,
  /^hoa\s+don\b/i,
  /^quyet\s+dinh\b/i,
  /^thong\s+bao\b/i,
  /^to\s+khai\b/i,
  /^phieu\s+(thu|chi|nhap|xuat|dang\s+ky|xac\s+nhan)\b/i,
  /^so\s+yeu\s+ly\s+lich\b/i,
  /^bao\s+cao\b/i,
  /^bang\s+(ke|gia|tong\s+hop|cham\s+cong|luong)\b/i,
  /^thuc\s+don\b/i,
  /^menu\b/i,
];

function fuzzyTokenHitCount(lineTokens: string[], keywords: readonly string[]): number {
  const usedLineIdx = new Set<number>();
  let hits = 0;
  for (const kw of keywords) {
    let bestIdx = -1;
    let bestSim = 0;
    for (let i = 0; i < lineTokens.length; i++) {
      if (usedLineIdx.has(i)) continue;
      const tok = lineTokens[i];
      if (tok === kw) {
        bestIdx = i;
        bestSim = 1;
        break;
      }
      if (kw.length >= 3 && tok.length >= 3) {
        const sim = normalizedLevenshteinSimilarity(tok, kw);
        const minSim = kw.length === 3 ? 0.72 : 0.65;
        if (sim >= minSim && sim > bestSim) {
          bestSim = sim;
          bestIdx = i;
        }
      }
    }
    if (bestIdx >= 0) {
      usedLineIdx.add(bestIdx);
      hits++;
    }
  }
  return hits;
}

/**
 * Fuzzy Vietnamese boilerplate detector:
 * Strips diacritics, lowercases, and rejects republic header, motto, `kính gửi`, `mẫu số`,
 * `ký hiệu`, page numbers, and dates — even with OCR typos (`doc lap tw do hanh phuc`,
 * `cong 110a xa hoi...`), while never false-matching genuine document titles like `Hóa đơn...`.
 */
export function isVietnameseBoilerplateLine(rawLine: string): boolean {
  const ascii = stripVietnameseDiacritics(rawLine)
    .toLowerCase()
    .replace(/[^a-z0-9\s/\-:.]/g, ' ')
    .replace(/\s+/g, ' ')
    .trim();

  if (!ascii) return true;
  if (EXACT_BOILERPLATE_PATTERNS.some((rx) => rx.test(ascii))) return true;

  const tokens = ascii.replace(/[^a-z0-9\s]/g, ' ').split(/\s+/).filter(Boolean);
  const compact = tokens.join(' ');

  for (const bp of BOILERPLATE_PHRASES) {
    // 1. Direct normalized string similarity >= 0.65
    if (normalizedLevenshteinSimilarity(compact, bp.phrase) >= 0.65) {
      return true;
    }

    // 2. 1-to-1 fuzzy token matching: requires >= 3 distinct matched tokens for
    //    multi-word headers (`cong hoa xa hoi...`, `doc lap tu do...`), or exact 2-word
    //    prefix match for short headers (`kinh gui`, `mau so`, `ky hieu`).
    const hits = fuzzyTokenHitCount(tokens, bp.keywords);
    if (bp.keywords.length >= 4) {
      if (hits >= 3) {
        return true;
      }
    } else if (hits >= 2 && tokens.length <= 4) {
      return true;
    }
  }

  return false;
}

function isNoiseLine(rawLine: string): boolean {
  const letters = rawLine.replace(/[^a-zA-Z\u00C0-\u1EF9]/g, '');
  if (letters.length < 3) return true;
  const nonSpace = rawLine.replace(/\s+/g, '');
  if (nonSpace.length > 0 && letters.length / nonSpace.length < 0.38) return true;
  return false;
}

/**
 * Smart Auto-Naming from OCR text:
 *  - Skips noise and fuzzy-matched Vietnamese boilerplate lines (`Cộng hòa...`,
 *    `Độc lập - Tự do - Hạnh phúc` even with OCR typos, `Kính gửi`, `Mẫu số`, `Ký hiệu`).
 *  - Prioritizes genuine document titles (`ĐƠN XIN...`, `BIÊN LAI...`, `HỢP ĐỒNG...`,
 *    `GIẤY CHỨNG NHẬN...`).
 *  - Strips Vietnamese diacritics and prefixes with `YYYY-MM-DD_...`.
 */
export function suggestDocumentTitleFromOcr(
  fullText: string,
  date: Date = new Date()
): AutoNameSuggestion | null {
  const rawLines = fullText
    .split(/\r?\n/)
    .map((line) => line.replace(/^#+\s*/, '').replace(/\*\*/g, '').replace(/\s+/g, ' ').trim())
    .filter((line) => line.length >= 3);

  if (rawLines.length === 0) return null;

  const candidates = rawLines.slice(0, 16).filter((line) => !isNoiseLine(line));
  if (candidates.length === 0) return null;

  const nonBoilerplate = candidates.filter((line) => !isVietnameseBoilerplateLine(line));
  const pool = nonBoilerplate.length > 0 ? nonBoilerplate : candidates;

  // Priority 1: Explicit Vietnamese document title prefix (ĐƠN XIN..., BIÊN LAI..., HỢP ĐỒNG..., GIẤY CHỨNG NHẬN...)
  let chosen =
    pool.find((line) => {
      const ascii = stripVietnameseDiacritics(line).toLowerCase().trim();
      return PREFERRED_TITLE_PREFIXES.some((rx) => rx.test(ascii));
    }) ?? pool[0];

  // Trim overly long lines to a clean readable title
  const displayTitle = chosen.length > 68 ? chosen.slice(0, 68).trim() : chosen;
  const asciiTitle = stripVietnameseDiacritics(displayTitle).toLowerCase();

  const words = asciiTitle
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  if (words.length === 0) return null;

  let slug = '';
  for (const word of words.slice(0, 10)) {
    const next = slug ? `${slug}-${word}` : word;
    if (next.length > 56 && slug.length >= 8) break;
    slug = next;
  }

  slug = slug.replace(/^-+|-+$/g, '');
  if (!slug) return null;

  const datePrefix = formatDatePrefix(date);
  return {
    displayTitle,
    fileName: `${datePrefix}_${slug}`,
    datePrefix,
  };
}
