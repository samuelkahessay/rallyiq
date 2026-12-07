import Foundation
import simd

/// A 3x3 homography between squash-court meters and image pixels, with a precomputed inverse.
///
/// `courtToPixel` projects the *known* court model (lines, T, service boxes) onto the camera
/// frame for the live overlay. `pixelToCourt` maps a detected player footpoint back to court
/// meters for the mobility metrics. One homography powers both directions.
///
/// Solved on-device with a normalized Direct Linear Transform (no OpenCV) — see
/// `CourtHomographySolver`. Validated against a synthetic ground-truth homography
/// (0.65 px reprojection under ~1 px input noise; exact inverse round-trip).
struct CourtHomography: Sendable, Equatable {
    var courtToPixel: simd_double3x3
    var pixelToCourt: simd_double3x3

    init(courtToPixel: simd_double3x3) {
        self.courtToPixel = courtToPixel
        self.pixelToCourt = courtToPixel.inverse
    }

    /// Project a court-space point (meters) to image pixels.
    func pixel(forCourtMeters p: SIMD2<Double>) -> CourtPoint {
        let v = courtToPixel * SIMD3<Double>(p.x, p.y, 1)
        return CourtPoint(x: v.x / v.z, y: v.y / v.z)
    }

    /// Map an image pixel back to court space (meters).
    func courtMeters(forPixel p: CourtPoint) -> SIMD2<Double> {
        let v = pixelToCourt * SIMD3<Double>(p.x, p.y, 1)
        return SIMD2(v.x / v.z, v.y / v.z)
    }

    /// Absolute-geometry sanity for an auto-fitted homography. Every landmark must lie in front of
    /// the camera (one homogeneous-`w` sign), and the part of the court in front of the camera must
    /// project to a convex, consistently wound shape. A homography fitted to non-floor features —
    /// behind-glass mullion bars, wall corners — tends to "swim up the glass": landmarks cross the
    /// horizon or the court folds into a non-convex / degenerate shape. Reprojection error cannot
    /// catch this (a minimal fit reprojects near-zero regardless of what it fitted to), so this
    /// inspects the projected *shape* of the known court instead.
    ///
    /// Only the part in front of the camera is judged: a wide-lens phone just behind the back wall,
    /// turned toward a side wall, can have a back corner of the court behind it while every
    /// landmark is in view, and that court is real.
    func projectsPlausibleCourt() -> Bool {
        func w(_ m: SIMD2<Double>) -> Double { (courtToPixel * SIMD3<Double>(m.x, m.y, 1)).z }

        let landmarkW = CalibrationLandmark.allCases.compactMap(SquashCourtGeometry.courtMeters(for:))
            .map { w(SIMD2<Double>(Double($0.x), Double($0.y))) }
        guard let first = landmarkW.first,
              landmarkW.allSatisfy({ abs($0) > 1e-9 && ($0 > 0) == (first > 0) }) else {
            return false  // a landmark on or behind the horizon
        }
        let front: Double = first > 0 ? 1 : -1
        let epsilon = 1e-3 * (landmarkW.map(abs).max() ?? 1)

        // Clip the court rectangle to the half-plane in front of the camera.
        let width = Double(SquashCourtGeometry.courtWidthM)
        let length = Double(SquashCourtGeometry.courtLengthM)
        let corners = [SIMD2<Double>(0, 0), SIMD2(width, 0), SIMD2(width, length), SIMD2(0, length)]
        var visible: [SIMD2<Double>] = []
        for i in 0..<4 {
            let a = corners[i], b = corners[(i + 1) % 4]
            let wa = front * w(a), wb = front * w(b)
            if wa > epsilon { visible.append(a) }
            if (wa > epsilon) != (wb > epsilon) { visible.append(a + (epsilon - wa) / (wb - wa) * (b - a)) }
        }
        guard visible.count >= 3 else { return false }

        // Convex + consistently wound + non-degenerate: every consecutive turn must share a sign.
        let projected = visible.map { m -> SIMD2<Double> in
            let v = courtToPixel * SIMD3<Double>(m.x, m.y, 1)
            return SIMD2(v.x / v.z, v.y / v.z)
        }
        var windingSign = 0.0
        for i in projected.indices {
            let a = projected[i], b = projected[(i + 1) % projected.count], c = projected[(i + 2) % projected.count]
            let cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
            guard abs(cross) > 1e-6 else { return false }  // collinear / collapsed vertex
            let sign = cross > 0 ? 1.0 : -1.0
            if windingSign == 0 { windingSign = sign }
            else if sign != windingSign { return false }  // non-convex (bow-tie / fold)
        }
        return true
    }
}

/// The outcome of fitting a calibration from landmark pixels (manual taps or detected keypoints).
struct CourtCalibrationFit: Sendable, Equatable {
    var homography: CourtHomography
    /// Landmarks that survived outlier rejection and were used in the final fit.
    var inliers: [CalibrationLandmark]
    /// RMS reprojection error (pixels) of the inliers.
    var reprojectionErrorPx: Double
    var quality: CalibrationQuality
}

/// On-device court homography solver: normalized DLT + greedy outlier rejection, pure Swift.
///
/// The same solver serves both calibration paths — the existing manual tap flow
/// (`CalibrationDraft.landmarksPx`) and the auto court-keypoint detector.
enum CourtHomographySolver {
    static let maxReprojectionErrorPx = CalibrationData.maximumReprojectionErrorPx

    /// Fit a court→pixel homography from landmark pixel positions.
    ///
    /// Robust to a few bad points: solves on all available landmarks, then drops the single
    /// worst-reprojecting point and refits while any point exceeds the 80 px gate (and ≥4 remain).
    /// Returns `nil` if fewer than 4 usable landmarks or the system is degenerate (collinear).
    static func fit(landmarksPx: [CalibrationLandmark: CourtPoint]) -> CourtCalibrationFit? {
        var items: [(landmark: CalibrationLandmark, court: SIMD2<Double>, pixel: SIMD2<Double>)] = []
        for (landmark, px) in landmarksPx {
            guard let m = SquashCourtGeometry.courtMeters(for: landmark) else { continue }
            items.append((landmark, SIMD2(Double(m.x), Double(m.y)), SIMD2(px.x, px.y)))
        }
        guard items.count >= 4 else { return nil }

        var working = items
        while working.count >= 4 {
            guard let H = solve(court: working.map(\.court), pixel: working.map(\.pixel)) else { return nil }
            var worstIndex = -1
            var worstError = 0.0
            var sumSquared = 0.0
            for (index, item) in working.enumerated() {
                let error = simd_length(apply(H, item.court) - item.pixel)
                sumSquared += error * error
                if error > worstError { worstError = error; worstIndex = index }
            }
            if worstError <= maxReprojectionErrorPx {
                let rms = (sumSquared / Double(working.count)).squareRoot()
                let quality: CalibrationQuality =
                    working.count >= CalibrationData.minimumVisibleLandmarks ? .full
                    : working.count >= CalibrationData.minimumDegradedVisibleLandmarks ? .degraded
                    : .insufficient
                return CourtCalibrationFit(
                    homography: CourtHomography(courtToPixel: H),
                    inliers: working.map(\.landmark),
                    reprojectionErrorPx: rms,
                    quality: quality
                )
            }
            // Never accept a fit that still breaks the reprojection gate. A minimal 4-point fit
            // reprojects near-zero *by construction* (8 DOF, 4 exact correspondences), so it can no
            // longer serve as an unconditional escape hatch — if the 4-point floor is over the gate
            // the correspondences are degenerate and the fit is untrustworthy, so bail to nil rather
            // than lock onto garbage.
            guard working.count > 4 else { return nil }
            working.remove(at: worstIndex)
        }
        return nil
    }

    // MARK: - Normalized DLT (court → pixel)

    /// Solve a court→pixel homography from ≥4 correspondences. Hartley-normalizes both point
    /// sets (court meters vs thousands-of-pixels are wildly different scales) so the linear
    /// system is well conditioned, then de-normalizes `H = T_dst⁻¹ · Ĥ · T_src`.
    static func solve(court: [SIMD2<Double>], pixel: [SIMD2<Double>]) -> simd_double3x3? {
        guard court.count == pixel.count, court.count >= 4 else { return nil }
        let tSrc = normalization(court)
        let tDst = normalization(pixel)
        let src = court.map { apply(tSrc, $0) }
        let dst = pixel.map { apply(tDst, $0) }

        // A·h = b, h = [h11,h12,h13,h21,h22,h23,h31,h32], h33 fixed at 1. Column-major A.
        let count = court.count, rows = 2 * count, cols = 8
        var a = [Double](repeating: 0, count: rows * cols)
        var b = [Double](repeating: 0, count: rows)
        func set(_ r: Int, _ c: Int, _ value: Double) { a[r + c * rows] = value }
        for i in 0..<count {
            let x = src[i].x, y = src[i].y, u = dst[i].x, v = dst[i].y
            let r1 = 2 * i, r2 = 2 * i + 1
            set(r1, 0, x); set(r1, 1, y); set(r1, 2, 1); set(r1, 6, -x * u); set(r1, 7, -y * u); b[r1] = u
            set(r2, 3, x); set(r2, 4, y); set(r2, 5, 1); set(r2, 6, -x * v); set(r2, 7, -y * v); b[r2] = v
        }
        guard let h = solveLeastSquares(a: a, rows: rows, cols: cols, b: b) else { return nil }
        let hNorm = simd_double3x3(columns: (
            SIMD3(h[0], h[3], h[6]),
            SIMD3(h[1], h[4], h[7]),
            SIMD3(h[2], h[5], 1)
        ))
        return tDst.inverse * hNorm * tSrc
    }

    static func apply(_ h: simd_double3x3, _ p: SIMD2<Double>) -> SIMD2<Double> {
        let v = h * SIMD3<Double>(p.x, p.y, 1)
        return SIMD2(v.x / v.z, v.y / v.z)
    }

    /// Hartley normalization: similarity transform sending the centroid to the origin and the
    /// mean point distance to √2.
    static func normalization(_ points: [SIMD2<Double>]) -> simd_double3x3 {
        let n = Double(points.count)
        let cx = points.reduce(0) { $0 + $1.x } / n
        let cy = points.reduce(0) { $0 + $1.y } / n
        let meanDistance = points.reduce(0.0) { $0 + simd_length(SIMD2($1.x - cx, $1.y - cy)) } / n
        let scale = meanDistance > 1e-9 ? 2.0.squareRoot() / meanDistance : 1.0
        return simd_double3x3(columns: (
            SIMD3(scale, 0, 0),
            SIMD3(0, scale, 0),
            SIMD3(-scale * cx, -scale * cy, 1)
        ))
    }

    // MARK: - Pure-Swift least squares (normal equations + Gauss-Jordan), no Accelerate.

    static func solveLeastSquares(a: [Double], rows: Int, cols: Int, b: [Double]) -> [Double]? {
        var ata = [[Double]](repeating: [Double](repeating: 0, count: cols), count: cols)
        var atb = [Double](repeating: 0, count: cols)
        for i in 0..<rows {
            for j in 0..<cols {
                let aij = a[i + j * rows]
                atb[j] += aij * b[i]
                for k in 0..<cols { ata[j][k] += aij * a[i + k * rows] }
            }
        }
        return gaussSolve(ata, atb)
    }

    static func gaussSolve(_ matrix: [[Double]], _ rhs: [Double]) -> [Double]? {
        var a = matrix
        var b = rhs
        let n = b.count
        for col in 0..<n {
            var pivot = col
            for row in (col + 1)..<n where abs(a[row][col]) > abs(a[pivot][col]) { pivot = row }
            if abs(a[pivot][col]) < 1e-12 { return nil }  // singular / collinear
            a.swapAt(col, pivot); b.swapAt(col, pivot)
            for row in 0..<n where row != col {
                let factor = a[row][col] / a[col][col]
                if factor == 0 { continue }
                for c in col..<n { a[row][c] -= factor * a[col][c] }
                b[row] -= factor * b[col]
            }
        }
        return (0..<n).map { b[$0] / a[$0][$0] }
    }
}
