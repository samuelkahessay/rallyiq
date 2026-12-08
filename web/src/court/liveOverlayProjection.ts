import type { CourtPoint, Rect, Size } from "./types";

/**
 * The one coordinate seam between camera pixels and screen points.
 * Direct port of `RallyIQ/Services/LiveOverlayProjection.swift`.
 *
 * Normalized/pixel space (top-left origin) -> aspect-fitted rect -> view space, and back.
 * Do not introduce a second convention.
 */
export const LiveOverlayProjection = {
  fittedRect(sourceSize: Size, containerSize: Size): Rect {
    const sourceAspect = sourceSize.width / Math.max(sourceSize.height, 1);
    const containerAspect = containerSize.width / Math.max(containerSize.height, 1);
    let fittedWidth: number;
    let fittedHeight: number;

    if (containerAspect > sourceAspect) {
      fittedWidth = containerSize.height * sourceAspect;
      fittedHeight = containerSize.height;
    } else {
      fittedWidth = containerSize.width;
      fittedHeight = containerSize.width / sourceAspect;
    }

    return {
      x: (containerSize.width - fittedWidth) / 2,
      y: (containerSize.height - fittedHeight) / 2,
      width: fittedWidth,
      height: fittedHeight,
    };
  },

  viewRect(pixelRect: Rect, sourceSize: Size, videoRect: Rect): Rect {
    return {
      x: videoRect.x + (pixelRect.x / sourceSize.width) * videoRect.width,
      y: videoRect.y + (pixelRect.y / sourceSize.height) * videoRect.height,
      width: (pixelRect.width / sourceSize.width) * videoRect.width,
      height: (pixelRect.height / sourceSize.height) * videoRect.height,
    };
  },

  viewPoint(point: CourtPoint, sourceSize: Size, videoRect: Rect): CourtPoint {
    return {
      x: videoRect.x + (point.x / sourceSize.width) * videoRect.width,
      y: videoRect.y + (point.y / sourceSize.height) * videoRect.height,
    };
  },

  pixelPoint(point: CourtPoint, sourceSize: Size, videoRect: Rect): CourtPoint {
    return {
      x: ((point.x - videoRect.x) / videoRect.width) * sourceSize.width,
      y: ((point.y - videoRect.y) / videoRect.height) * sourceSize.height,
    };
  },
} as const;
