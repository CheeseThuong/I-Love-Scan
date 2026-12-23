import type { FilterMode, QuadPoints, RotationAngle } from '../../types/scanner';
import { applyImageFilterV3 } from '../../core/imageFilters.ts';
import { MatScope, type CvMat, type CvModule } from './cvTypes.ts';
import { executeSinglePassGeometry } from './singlePassWarp.ts';

/** Standard ISO/IEC 7810 ID-1 card ratio: 85.6 mm × 53.98 mm ≈ 1.5858:1 */
export const ISO_ID1_ASPECT_RATIO = 85.6 / 53.98;

/** Standard crisp portrait A4 canvas dimensions for mobile + print (exact A4 0.707 ratio, <= 2200px iOS cap) */
export const CCCD_A4_WIDTH = 1556;
export const CCCD_A4_HEIGHT = 2200;

/** Crisp ISO ID-1 card slot dimensions on the 1556×2200 A4 sheet (1040 / 656 = 1.5854 ≈ 1.586:1) */
export const CCCD_CARD_WIDTH = 1040;
export const CCCD_CARD_HEIGHT = Math.round(CCCD_CARD_WIDTH / ISO_ID1_ASPECT_RATIO); // 656

export interface CccdSideWarpOptions {
  corners: QuadPoints;
  rotation: RotationAngle;
  filter: FilterMode;
  brightness: number;
  contrast: number;
  antiGlare: number;
  autoRectify: boolean;
  targetCardWidth?: number;
  targetCardHeight?: number;
}

export interface CccdComposeOptions {
  pageWidth?: number;
  pageHeight?: number;
  pageRotation?: RotationAngle;
}

export interface CccdComposeMatResult {
  /** Final composed A4 RGBA Mat tracked in callerScope */
  a4Mat: CvMat;
  /** Front card warped & filtered ISO ID-1 RGBA Mat tracked in callerScope */
  frontCardMat: CvMat;
  /** Back card warped & filtered ISO ID-1 RGBA Mat tracked in callerScope */
  backCardMat: CvMat;
  cardWidth: number;
  cardHeight: number;
  width: number;
  height: number;
}

function rotateMatByAngle(
  cv: CvModule,
  src: CvMat,
  angle: RotationAngle,
  scope: MatScope
): CvMat {
  if (angle === 0) return src;
  const dst = scope.track(new cv.Mat());
  const code =
    angle === 90
      ? cv.ROTATE_90_CLOCKWISE
      : angle === 180
        ? cv.ROTATE_180
        : cv.ROTATE_90_COUNTERCLOCKWISE;
  cv.rotate(src, dst, code);
  return dst;
}

/**
 * Perspective-warps, orients, and enhances a single CCCD side (Front or Back)
 * into a crisp ISO/IEC 7810 ID-1 card (`1040×656`, aspect `1.586:1`).
 * All intermediate cv.Mats are freed inside `localScope`; only the returned Mat
 * is owned by `callerScope`.
 */
export function warpAndEnhanceCccdSide(
  cv: CvModule,
  srcRgba: CvMat,
  options: CccdSideWarpOptions,
  callerScope: MatScope
): CvMat {
  const cardW = options.targetCardWidth ?? CCCD_CARD_WIDTH;
  const cardH = options.targetCardHeight ?? CCCD_CARD_HEIGHT;

  const localScope = new MatScope();
  try {
    const geo = executeSinglePassGeometry(
      cv,
      srcRgba,
      options.corners,
      {
        maxLongEdge: Math.max(1400, cardW),
        autoRectify: options.autoRectify,
        userRotation: 0,
      },
      localScope
    );

    // Deterministic landscape baseline when autoRectify is enabled:
    // if card photo was held vertically, align horizontally first, then apply explicit user rotation.
    let oriented = geo.mat;
    if (options.autoRectify && oriented.rows > oriented.cols * 1.12) {
      oriented = rotateMatByAngle(cv, oriented, 90, localScope);
    }

    if (options.rotation !== 0) {
      oriented = rotateMatByAngle(cv, oriented, options.rotation, localScope);
    }

    const filtered = applyImageFilterV3(
      cv,
      oriented,
      {
        filter: options.filter,
        brightness: options.brightness,
        contrast: options.contrast,
        antiGlare: options.antiGlare,
      },
      localScope
    ).mat;

    const interp = cv.INTER_LANCZOS4 ?? cv.INTER_CUBIC;

    if (filtered.cols >= filtered.rows) {
      // Standard horizontal ISO ID-1 card -> exact 1040x656 (85.6 x 53.98 mm ≈ 1.586:1)
      const fitted = callerScope.track(new cv.Mat());
      cv.resize(filtered, fitted, new cv.Size(cardW, cardH), 0, 0, interp);
      return fitted;
    }

    // If user intentionally rotated the card 90°/270° into portrait, fit centered cleanly
    // inside the card slot without stretching/distorting the portrait photo.
    const slot = callerScope.track(
      new cv.Mat(cardH, cardW, cv.CV_8UC4, new cv.Scalar(255, 255, 255, 255))
    );
    const scale = Math.min(cardW / Math.max(1, filtered.cols), cardH / Math.max(1, filtered.rows));
    const drawW = Math.max(16, Math.min(cardW, Math.round(filtered.cols * scale)));
    const drawH = Math.max(16, Math.min(cardH, Math.round(filtered.rows * scale)));
    const resized = localScope.track(new cv.Mat());
    cv.resize(filtered, resized, new cv.Size(drawW, drawH), 0, 0, interp);
    const offX = Math.floor((cardW - drawW) / 2);
    const offY = Math.floor((cardH - drawH) / 2);
    const roi = localScope.track(slot.roi(new cv.Rect(offX, offY, drawW, drawH)));
    resized.copyTo(roi);
    return slot;
  } finally {
    localScope.dispose();
  }
}

/**
 * Composes independently warped Front & Back CCCD cards onto a crisp portrait A4
 * canvas (`1556×2200`) with symmetrical margins and subtle print borders.
 */
export function composeCccdA4FromMats(
  cv: CvModule,
  frontSrcRgba: CvMat,
  frontOptions: CccdSideWarpOptions,
  backSrcRgba: CvMat,
  backOptions: CccdSideWarpOptions,
  composeOptions: CccdComposeOptions,
  callerScope: MatScope
): CccdComposeMatResult {
  const pageW = composeOptions.pageWidth ?? CCCD_A4_WIDTH;
  const pageH = composeOptions.pageHeight ?? CCCD_A4_HEIGHT;
  const cardW = Math.round(pageW * (CCCD_CARD_WIDTH / CCCD_A4_WIDTH));
  const cardH = Math.round(cardW / ISO_ID1_ASPECT_RATIO);

  const frontCardMat = warpAndEnhanceCccdSide(
    cv,
    frontSrcRgba,
    { ...frontOptions, targetCardWidth: cardW, targetCardHeight: cardH },
    callerScope
  );
  const backCardMat = warpAndEnhanceCccdSide(
    cv,
    backSrcRgba,
    { ...backOptions, targetCardWidth: cardW, targetCardHeight: cardH },
    callerScope
  );

  const localScope = new MatScope();
  try {
    const a4Base = localScope.track(
      new cv.Mat(pageH, pageW, cv.CV_8UC4, new cv.Scalar(255, 255, 255, 255))
    );

    const marginX = Math.round((pageW - cardW) / 2);
    const gapY = Math.round(pageH * 0.085); // ~187px gap
    const totalCardsH = cardH * 2 + gapY;
    const topY = Math.max(40, Math.round((pageH - totalCardsH) / 2));
    const bottomY = Math.min(pageH - cardH - 20, topY + cardH + gapY);

    const frontRoi = localScope.track(a4Base.roi(new cv.Rect(marginX, topY, cardW, cardH)));
    frontCardMat.copyTo(frontRoi);

    const backRoi = localScope.track(a4Base.roi(new cv.Rect(marginX, bottomY, cardW, cardH)));
    backCardMat.copyTo(backRoi);

    const borderColor = new cv.Scalar(203, 213, 225, 255);
    cv.rectangle(
      a4Base,
      { x: marginX, y: topY },
      { x: marginX + cardW, y: topY + cardH },
      borderColor,
      2
    );
    cv.rectangle(
      a4Base,
      { x: marginX, y: bottomY },
      { x: marginX + cardW, y: bottomY + cardH },
      borderColor,
      2
    );

    const pageRot = composeOptions.pageRotation ?? 0;
    let finalA4: CvMat;
    if (pageRot !== 0) {
      finalA4 = rotateMatByAngle(cv, a4Base, pageRot, callerScope);
    } else {
      finalA4 = callerScope.track(a4Base.clone());
    }

    return {
      a4Mat: finalA4,
      frontCardMat,
      backCardMat,
      cardWidth: cardW,
      cardHeight: cardH,
      width: finalA4.cols,
      height: finalA4.rows,
    };
  } finally {
    localScope.dispose();
  }
}
