export interface InlineRunSpec {
  text: string;
  bold?: boolean;
  italics?: boolean;
  code?: boolean;
}

export type TableColumnAlign = 'left' | 'center' | 'right';

export type MarkdownBlock =
  | { kind: 'heading'; level: 1 | 2 | 3; runs: InlineRunSpec[] }
  | { kind: 'paragraph'; runs: InlineRunSpec[]; isUpperHeading?: boolean }
  | { kind: 'list-item'; marker: string; runs: InlineRunSpec[] }
  | {
      kind: 'table';
      headers: InlineRunSpec[][];
      alignments: TableColumnAlign[];
      rows: InlineRunSpec[][][];
    };

/**
 * Parses inline Markdown emphasis (`**bold**`, `*italic*`, `` `code` ``) into styled text runs.
 */
export function parseInlineMarkdownRuns(text: string): InlineRunSpec[] {
  const runs: InlineRunSpec[] = [];
  const tokenRx = /(\*\*([^*\n]+?)\*\*|`([^`\n]+?)`|\*([^*\n]+?)\*)/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = tokenRx.exec(text)) !== null) {
    if (match.index > lastIndex) {
      runs.push({ text: text.slice(lastIndex, match.index) });
    }
    if (match[2] !== undefined) {
      runs.push({ text: match[2], bold: true });
    } else if (match[3] !== undefined) {
      runs.push({ text: match[3], code: true });
    } else if (match[4] !== undefined) {
      runs.push({ text: match[4], italics: true });
    }
    lastIndex = tokenRx.lastIndex;
  }

  if (lastIndex < text.length) {
    runs.push({ text: text.slice(lastIndex) });
  }

  return runs.length > 0 ? runs : [{ text }];
}

function splitMarkdownTableRow(line: string): string[] {
  let trimmed = line.trim();
  if (trimmed.startsWith('|')) trimmed = trimmed.slice(1);
  if (trimmed.endsWith('|')) trimmed = trimmed.slice(0, -1);
  return trimmed.split('|').map((cell) => cell.trim());
}

function isTableSeparatorLine(line: string): boolean {
  const trimmed = line.trim();
  if (!trimmed.includes('|') || !trimmed.includes('-')) return false;
  const cells = splitMarkdownTableRow(trimmed);
  if (cells.length === 0) return false;
  return cells.every((c) => /^:?-{2,}:?$/.test(c));
}

function parseTableAlignments(line: string): TableColumnAlign[] {
  return splitMarkdownTableRow(line).map((cell) => {
    const starts = cell.startsWith(':');
    const ends = cell.endsWith(':');
    if (starts && ends) return 'center';
    if (ends) return 'right';
    return 'left';
  });
}

function looksLikeTableRow(line: string): boolean {
  const t = line.trim();
  return t.includes('|') && splitMarkdownTableRow(t).length >= 2;
}

/**
 * Checks whether OCR text contains explicit Markdown structures (headings, bold, or GFM tables).
 */
export function hasMarkdownSyntax(rawText: string): boolean {
  return (
    /^#{1,6}\s+/m.test(rawText) ||
    /\*\*[^*\n]+\*\*/.test(rawText) ||
    (/^\|.+\|\s*$/m.test(rawText) && /^\|[\s:|-]+\|\s*$/m.test(rawText))
  );
}

/**
 * Parses Markdown (from AI Vision OCR) or plain OCR text into structured document blocks
 * (headings, paragraphs with bold/italic runs, list items, and GFM tables).
 */
export function parseMarkdownToBlocks(rawText: string): MarkdownBlock[] {
  const lines = rawText.replace(/\r\n/g, '\n').split('\n');
  const blocks: MarkdownBlock[] = [];
  let paraBuffer: string[] = [];

  const flushParagraph = () => {
    if (paraBuffer.length === 0) return;
    const joined = paraBuffer.join(' ').replace(/\s+/g, ' ').trim();
    if (joined) {
      const letters = joined.replace(/[^a-zA-Z\u00C0-\u1EF9]/g, '');
      const isUpperHeading =
        paraBuffer.length === 1 &&
        !hasMarkdownSyntax(joined) &&
        joined.length >= 4 &&
        joined.length <= 72 &&
        letters.length >= 4 &&
        letters === letters.toUpperCase();
      blocks.push({
        kind: 'paragraph',
        runs: parseInlineMarkdownRuns(joined),
        isUpperHeading,
      });
    }
    paraBuffer = [];
  };

  for (let i = 0; i < lines.length; i++) {
    const trimmed = lines[i].trim();

    if (!trimmed) {
      flushParagraph();
      continue;
    }

    // Skip standalone horizontal rules
    if (/^[-*_]{3,}$/.test(trimmed)) {
      flushParagraph();
      continue;
    }

    // 1. Markdown Heading (#, ##, ###)
    const headingMatch = /^(#{1,6})\s+(.+)$/.exec(trimmed);
    if (headingMatch) {
      flushParagraph();
      const lvl = Math.min(3, headingMatch[1].length) as 1 | 2 | 3;
      blocks.push({
        kind: 'heading',
        level: lvl,
        runs: parseInlineMarkdownRuns(headingMatch[2].trim()),
      });
      continue;
    }

    // 2. GFM Markdown Table (header row + separator row + 0..N body rows)
    if (
      looksLikeTableRow(trimmed) &&
      i + 1 < lines.length &&
      isTableSeparatorLine(lines[i + 1])
    ) {
      flushParagraph();
      const headerCells = splitMarkdownTableRow(trimmed);
      const alignments = parseTableAlignments(lines[i + 1]);
      const colCount = Math.max(headerCells.length, alignments.length);
      const normalizedHeaders = Array.from({ length: colCount }, (_, idx) =>
        parseInlineMarkdownRuns(headerCells[idx] ?? '')
      );
      const normalizedAligns: TableColumnAlign[] = Array.from(
        { length: colCount },
        (_, idx) => alignments[idx] ?? 'left'
      );

      const rows: InlineRunSpec[][][] = [];
      let r = i + 2;
      while (r < lines.length && looksLikeTableRow(lines[r]) && !isTableSeparatorLine(lines[r])) {
        const rawCells = splitMarkdownTableRow(lines[r]);
        rows.push(
          Array.from({ length: colCount }, (_, idx) =>
            parseInlineMarkdownRuns(rawCells[idx] ?? '')
          )
        );
        r++;
      }
      i = r - 1;

      blocks.push({
        kind: 'table',
        headers: normalizedHeaders,
        alignments: normalizedAligns,
        rows,
      });
      continue;
    }

    // 3. Bullet or Numbered List Item
    const listMatch = /^([-•*+]|(?:\d+|[a-zA-Z])[.)])\s+(.+)$/.exec(trimmed);
    if (listMatch) {
      flushParagraph();
      blocks.push({
        kind: 'list-item',
        marker: listMatch[1],
        runs: parseInlineMarkdownRuns(listMatch[2].trim()),
      });
      continue;
    }

    // 4. Standalone ALL-CAPS heading from plain OCR
    const letters = trimmed.replace(/[^a-zA-Z\u00C0-\u1EF9]/g, '');
    if (
      !hasMarkdownSyntax(trimmed) &&
      trimmed.length <= 72 &&
      letters.length >= 4 &&
      letters === letters.toUpperCase()
    ) {
      flushParagraph();
      blocks.push({
        kind: 'paragraph',
        runs: [{ text: trimmed, bold: true }],
        isUpperHeading: true,
      });
      continue;
    }

    paraBuffer.push(trimmed);
    if (/[.!?:;]$/.test(trimmed) && trimmed.length < 62) {
      flushParagraph();
    }
  }

  flushParagraph();
  return blocks;
}

/**
 * Converts parsed Markdown / OCR text blocks into real `docx` Paragraphs & Tables
 * (with native Word Headings, Bold/Italic Runs, and bordered shaded Tables).
 */
export function buildDocxNodesFromMarkdown(
  docxMod: typeof import('docx'),
  rawText: string
): Array<
  InstanceType<typeof import('docx').Paragraph> | InstanceType<typeof import('docx').Table>
> {
  const {
    AlignmentType,
    BorderStyle,
    HeadingLevel,
    Paragraph,
    ShadingType,
    Table,
    TableCell,
    TableRow,
    TextRun,
    WidthType,
  } = docxMod;

  const blocks = parseMarkdownToBlocks(rawText);
  const nodes: Array<InstanceType<typeof Paragraph> | InstanceType<typeof Table>> = [];

  const toTextRuns = (
    runs: InlineRunSpec[],
    baseSize: number,
    forceBold = false
  ): InstanceType<typeof TextRun>[] =>
    runs.map(
      (r) =>
        new TextRun({
          text: r.text,
          bold: forceBold || Boolean(r.bold),
          italics: Boolean(r.italics),
          font: r.code ? 'Consolas' : 'Roboto',
          size: baseSize,
        })
    );

  const mapAlign = (a: TableColumnAlign) => {
    if (a === 'center') return AlignmentType.CENTER;
    if (a === 'right') return AlignmentType.RIGHT;
    return AlignmentType.LEFT;
  };

  const cellBorder = {
    style: BorderStyle.SINGLE,
    size: 4,
    color: 'CBD5E1',
  };

  for (const block of blocks) {
    if (block.kind === 'heading') {
      const headingLevel =
        block.level === 1
          ? HeadingLevel.HEADING_1
          : block.level === 2
            ? HeadingLevel.HEADING_2
            : HeadingLevel.HEADING_3;
      const size = block.level === 1 ? 28 : block.level === 2 ? 25 : 23;
      nodes.push(
        new Paragraph({
          heading: headingLevel,
          spacing: { before: 160, after: 100 },
          children: toTextRuns(block.runs, size, true),
        })
      );
    } else if (block.kind === 'list-item') {
      const prefix = /^[-*+•]$/.test(block.marker) ? '• ' : `${block.marker} `;
      nodes.push(
        new Paragraph({
          indent: { left: 360 },
          spacing: { after: 80, line: 276 },
          children: [
            new TextRun({ text: prefix, bold: true, font: 'Roboto', size: 22 }),
            ...toTextRuns(block.runs, 22),
          ],
        })
      );
    } else if (block.kind === 'table') {
      const colCount = Math.max(1, block.headers.length);
      const colPct = Number((100 / colCount).toFixed(2));

      const headerRow = new TableRow({
        tableHeader: true,
        children: block.headers.map(
          (cellRuns, ci) =>
            new TableCell({
              width: { size: colPct, type: WidthType.PERCENTAGE },
              shading: {
                type: ShadingType.CLEAR,
                fill: 'F1F5F9',
              },
              borders: {
                top: cellBorder,
                bottom: cellBorder,
                left: cellBorder,
                right: cellBorder,
              },
              margins: { top: 80, bottom: 80, left: 110, right: 110 },
              children: [
                new Paragraph({
                  alignment: mapAlign(block.alignments[ci] ?? 'left'),
                  children: toTextRuns(cellRuns, 20, true),
                }),
              ],
            })
        ),
      });

      const bodyRows = block.rows.map(
        (rowCells) =>
          new TableRow({
            children: rowCells.map(
              (cellRuns, ci) =>
                new TableCell({
                  width: { size: colPct, type: WidthType.PERCENTAGE },
                  borders: {
                    top: cellBorder,
                    bottom: cellBorder,
                    left: cellBorder,
                    right: cellBorder,
                  },
                  margins: { top: 70, bottom: 70, left: 110, right: 110 },
                  children: [
                    new Paragraph({
                      alignment: mapAlign(block.alignments[ci] ?? 'left'),
                      children: toTextRuns(cellRuns, 20, false),
                    }),
                  ],
                })
            ),
          })
      );

      nodes.push(
        new Table({
          width: { size: 100, type: WidthType.PERCENTAGE },
          rows: [headerRow, ...bodyRows],
        })
      );
      // Breathing room after table
      nodes.push(new Paragraph({ spacing: { after: 100 }, children: [] }));
    } else {
      nodes.push(
        new Paragraph({
          spacing: {
            before: block.isUpperHeading ? 120 : 0,
            after: 120,
            line: 276,
          },
          children: toTextRuns(
            block.runs,
            block.isUpperHeading ? 24 : 22,
            Boolean(block.isUpperHeading)
          ),
        })
      );
    }
  }

  return nodes;
}

