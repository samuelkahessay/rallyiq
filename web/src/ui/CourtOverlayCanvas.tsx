import { useEffect, useRef } from "preact/hooks";
import {
  type CourtCalibrationFit,
  LiveOverlayProjection,
  SquashCourtGeometry,
  type Size,
} from "../court";

export interface CourtOverlayCanvasProps {
  readonly fit: CourtCalibrationFit | null;
  readonly sourceSize: Size;
  readonly showReferenceGuide: boolean;
}

/**
 * Draws the projected squash court lines, 1.5 m T-control circle, and T cross
 * strictly through `LiveOverlayProjection`, mirroring `RallyIQ/Views/CourtOverlayView.swift`.
 */
export function CourtOverlayCanvas({
  fit,
  sourceSize,
  showReferenceGuide,
}: CourtOverlayCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const draw = () => {
      const rect = canvas.getBoundingClientRect();
      const width = rect.width;
      const height = rect.height;
      if (width <= 0 || height <= 0) return;

      const dpr = window.devicePixelRatio || 1;
      const targetW = Math.round(width * dpr);
      const targetH = Math.round(height * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, width, height);

      if (sourceSize.width <= 0 || sourceSize.height <= 0) {
        ctx.restore();
        return;
      }

      const videoRect = LiveOverlayProjection.fittedRect(sourceSize, {
        width,
        height,
      });

      // Subtle reference guide matching iOS's CourtReferenceOverlay.
      if (showReferenceGuide) {
        ctx.save();
        ctx.strokeStyle = "rgba(255, 255, 255, 0.38)";
        ctx.lineWidth = 1.5;
        ctx.lineCap = "round";
        ctx.lineJoin = "round";

        const shortLineY = videoRect.y + videoRect.height * 0.55;
        const serviceLineY = videoRect.y + videoRect.height * 0.78;
        const centerX = videoRect.x + videoRect.width / 2;

        ctx.strokeRect(
          videoRect.x,
          videoRect.y,
          videoRect.width,
          videoRect.height
        );

        ctx.beginPath();
        ctx.moveTo(videoRect.x, shortLineY);
        ctx.lineTo(videoRect.x + videoRect.width, shortLineY);
        ctx.moveTo(centerX, shortLineY);
        ctx.lineTo(centerX, videoRect.y + videoRect.height);
        ctx.moveTo(videoRect.x, serviceLineY);
        ctx.lineTo(videoRect.x + videoRect.width, serviceLineY);
        ctx.stroke();
        ctx.restore();
      }

      if (!fit) {
        ctx.restore();
        return;
      }

      // Court lines that run out of the camera frame stop at its edge, not in the letterbox bars.
      ctx.beginPath();
      ctx.rect(videoRect.x, videoRect.y, videoRect.width, videoRect.height);
      ctx.clip();

      const project = (mx: number, my: number) => {
        const px = fit.homography.pixel({ x: mx, y: my });
        return LiveOverlayProjection.viewPoint(px, sourceSize, videoRect);
      };

      const degraded = fit.quality === "degraded";
      ctx.save();
      ctx.strokeStyle =
        fit.quality === "full"
          ? "rgba(74, 222, 128, 0.85)"
          : "rgba(250, 204, 21, 0.85)";
      ctx.lineWidth = 2.5;
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.setLineDash(degraded ? [6, 5] : []);

      for (const line of SquashCourtGeometry.courtLines) {
        const start = project(line.start.x, line.start.y);
        const end = project(line.end.x, line.end.y);
        ctx.beginPath();
        ctx.moveTo(start.x, start.y);
        ctx.lineTo(end.x, end.y);
        ctx.stroke();
      }
      ctx.restore();

      // T-control zone: 1.5 m circle around the T, sampled in court metres.
      const tM = SquashCourtGeometry.tPointM;
      const steps = 48;
      ctx.save();
      ctx.strokeStyle = "rgba(34, 211, 238, 0.65)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      for (let i = 0; i <= steps; i++) {
        const angle = (i / steps) * 2 * Math.PI;
        const pt = project(tM.x + 1.5 * Math.cos(angle), tM.y + 1.5 * Math.sin(angle));
        if (i === 0) ctx.moveTo(pt.x, pt.y);
        else ctx.lineTo(pt.x, pt.y);
      }
      ctx.stroke();

      // T cross marker.
      const tView = project(tM.x, tM.y);
      const r = 9;
      ctx.strokeStyle = "rgba(34, 211, 238, 0.95)";
      ctx.lineWidth = 3;
      ctx.beginPath();
      ctx.moveTo(tView.x - r, tView.y);
      ctx.lineTo(tView.x + r, tView.y);
      ctx.moveTo(tView.x, tView.y - r);
      ctx.lineTo(tView.x, tView.y + r);
      ctx.stroke();
      ctx.restore();

      ctx.restore();
    };

    draw();
    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    window.addEventListener("resize", draw);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", draw);
    };
  }, [fit, sourceSize.width, sourceSize.height, showReferenceGuide]);

  return <canvas ref={canvasRef} class="overlay-canvas" aria-hidden="true" />;
}
