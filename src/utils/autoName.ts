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

/**
 * Boilerplate lines commonly printed at the very top of Vietnamese official documents
 * that are less descriptive than the actual document title right beneath them.
 */
const BOILERPLATE_PATTERNS: RegExp[] = [
  /^cong hoa xa hoi chu nghia viet nam$/i,
  /^doc lap\s*[-–—]?\s*tu do\s*[-–—]?\s*hanh phuc$/i,
  /^trang\s+\d+(\s*[/\-]\s*\d+)?$/i,
  /^page\s+\d+(\s*(of|[/\-])\s*\d+)?$/i,
  /^so\s*[:.]?\s*[\d/\-a-z]+$/i,
  /^ngay\s+\d+\s+thang\s+\d+\s+nam\s+\d+/i,
];

function isBoilerplateLine(normalizedAscii: string): boolean {
  const cleaned = normalizedAscii
    .replace(/[^a-z0-9\s/\-:.]/gi, ' ')
    .replace(/\s+/g, ' ')
    .trim();
  if (!cleaned) return true;
  return BOILERPLATE_PATTERNS.some((rx) => rx.test(cleaned));
}

function isNoiseLine(rawLine: string): boolean {
  const letters = rawLine.replace(/[^a-zA-Z\u00C0-\u1EF9]/g, '');
  if (letters.length < 3) return true;
  // Reject lines dominated by punctuation/digits (e.g. "12/04/2026 --- 001")
  const nonSpace = rawLine.replace(/\s+/g, '');
  if (nonSpace.length > 0 && letters.length / nonSpace.length < 0.38) return true;
  return false;
}

/**
 * Smart Auto-Naming from OCR text:
 * Extracts the first meaningful title line from recognized text (skipping noise and
 * standard Vietnamese republic/motto headers when a more specific title follows),
 * strips Vietnamese diacritics, and prefixes with today's date (`YYYY-MM-DD_...`).
 */
export function suggestDocumentTitleFromOcr(
  fullText: string,
  date: Date = new Date()
): AutoNameSuggestion | null {
  const rawLines = fullText
    .split(/\r?\n/)
    .map((line) => line.replace(/\s+/g, ' ').trim())
    .filter((line) => line.length >= 3);

  if (rawLines.length === 0) return null;

  const candidates = rawLines.slice(0, 12).filter((line) => !isNoiseLine(line));
  if (candidates.length === 0) return null;

  // Prefer the first candidate that is not standard boilerplate; fall back to first candidate
  let chosen = candidates[0];
  for (const line of candidates) {
    const ascii = stripVietnameseDiacritics(line).toLowerCase();
    if (!isBoilerplateLine(ascii)) {
      chosen = line;
      break;
    }
  }

  // Trim overly long paragraphs down to a clean title (max ~7 words / 58 chars)
  const displayTitle = chosen.length > 64 ? chosen.slice(0, 64).trim() : chosen;
  const asciiTitle = stripVietnameseDiacritics(displayTitle).toLowerCase();

  const words = asciiTitle
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .split(/\s+/)
    .filter(Boolean);

  if (words.length === 0) return null;

  // Cap slug at 10 Vietnamese syllables/words or 56 chars for clean cross-OS filenames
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

