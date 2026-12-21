import { applySoftKneeIllumination } from '../../core/imageFilters.ts';
import type { CvMat, CvModule, MatScope } from './cvTypes.ts';

/**
 * Vision Engine v3 — Flatbed Illumination Flattening (Soft-Knee Background Division).
 * Delegates to the CIE Lab Soft-Knee illumination normalizer in `src/core/imageFilters.ts`
 * so curved book-spine shadows and corner vignetting vanish without hard 255 highlight clipping.
 */
export function flattenIlluminationChannel(
  cv: CvModule,
  singleChannel: CvMat,
  scope: MatScope,
  targetWhite = 246
): CvMat {
  return applySoftKneeIllumination(cv, singleChannel, scope, {
    blend: 0.92,
    targetPaper: Math.min(248, Math.max(236, targetWhite)),
    kneeStart: 218,
    ceiling: Math.min(250, Math.max(244, targetWhite + 2)),
  });
}
