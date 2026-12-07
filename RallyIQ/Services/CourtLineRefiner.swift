import Foundation
import simd

/// An 8-bit RGB image the line refiner reads: interleaved, row-major, top-left origin, in the same
/// pixel space as the Court Lock homography.
struct CourtLineImage: Sendable, Equatable {
    let width: Int
    let height: Int
    /// `width * height * 3` bytes, R G B per pixel.
    let pixels: [UInt8]
}

/// A court line the refiner measures, in court metres. `axis == .x` is the line `x = value` for
/// `y` from `start` to `end`; `.y` is the line `y = value`.
struct CourtLineFeature: Sendable, Hashable {
    enum Axis: Sendable { case x, y }
    enum Kind: Sendable { case painted, junction, backWall }

    let name: String
    let axis: Axis
    let value: Double
    let start: Double
    let end: Double
    let kind: Kind

    private static let width = Double(SquashCourtGeometry.courtWidthM)
    private static let length = Double(SquashCourtGeometry.courtLengthM)
    private static let shortY = Double(SquashCourtGeometry.shortLineFromFrontM)
    private static let serviceY = Double(SquashCourtGeometry.serviceLineFromFrontM)
    private static let box = Double(SquashCourtGeometry.serviceBoxSideM)

    /// Painted lines are 50 mm stripes, measured at their centres. Junctions are the creases where
    /// the floor meets a wall. The back wall is never measured, but samples keep clear of it.
    static let painted: [CourtLineFeature] = [
        .init(name: "short", axis: .y, value: shortY, start: 0, end: width, kind: .painted),
        .init(name: "left_box_rear", axis: .y, value: serviceY, start: 0, end: box, kind: .painted),
        .init(name: "right_box_rear", axis: .y, value: serviceY, start: width - box, end: width, kind: .painted),
        .init(name: "half", axis: .x, value: width / 2, start: shortY, end: length, kind: .painted),
        .init(name: "left_box_side", axis: .x, value: box, start: shortY, end: serviceY, kind: .painted),
        .init(name: "right_box_side", axis: .x, value: width - box, start: shortY, end: serviceY, kind: .painted),
    ]
    static let junctions: [CourtLineFeature] = [
        .init(name: "front", axis: .y, value: 0, start: 0, end: width, kind: .junction),
        .init(name: "left_wall", axis: .x, value: 0, start: 0, end: length, kind: .junction),
        .init(name: "right_wall", axis: .x, value: width, start: 0, end: length, kind: .junction),
    ]
    static let backWall = CourtLineFeature(name: "back", axis: .y, value: length, start: 0, end: width, kind: .backWall)

    static let measured = painted + junctions
    static let all = measured + [backWall]

    /// The line as homogeneous coefficients (a, b, c), a·x + b·y + c = 0, in court metres.
    var courtLine: SIMD3<Double> {
        Self.courtLine(axis: axis, value: value)
    }

    static func courtLine(axis: Axis, value: Double) -> SIMD3<Double> {
        axis == .x ? SIMD3(1, 0, -value) : SIMD3(0, 1, -value)
    }

    func courtPoint(at s: Double, offset: Double = 0) -> SIMD2<Double> {
        axis == .x ? SIMD2(value + offset, s) : SIMD2(s, value + offset)
    }
}

/// What one refinement did, for the debug HUD and the replay report.
struct CourtLineRefinement: Sendable, Equatable {
    /// The fit the refiner started from.
    var input: CourtHomography
    /// The refit when `accepted`, else `input`.
    var homography: CourtHomography
    var accepted: Bool
    /// "ok", or why the refit was rejected.
    var reason: String
    /// Line-centre samples per line that sit on the refit (within 1.5 px at 1920 px).
    var samplesPerLine: [String: Int] = [:]
    /// Median point-to-line distance (px) of the last round's samples under the input fit and the refit.
    var medianResidualBeforePx: Double?
    var medianResidualAfterPx: Double?
    /// How far (m) the floor moves when each line is left out of the refit.
    var leaveOneOutShiftM: [String: Double] = [:]
    /// Largest move of an in-image landmark, at 1920 px.
    var maxLandmarkShiftPx: Double?
}

/// Seam over the line refiner so `CourtCalibrator` can be tested with a fake.
protocol CourtFitRefining: Sendable {
    func refine(_ homography: CourtHomography, in image: CourtLineImage) -> CourtLineRefinement
}

/// Refines a Court Lock homography so the projected court lines land on the lines visible in the
/// image. A port of `training/court/refine_court.py`; keep the two in step.
///
/// The keypoint network gives a fit that agrees with itself but can sit a few pixels off the
/// painted lines, which is 3 to 15 cm on the floor. For every painted floor line and every
/// floor/wall junction, the refiner searches across the projected line for the line's centre, then
/// refits the homography so those centres lie on the projected court lines. The search radius
/// shrinks over three rounds (12, 6, then 3 px at 1920 px). Painted lines alone leave the far court
/// unpinned, so the junctions are required.
///
/// Give it a per-pixel median of a fixed camera's frames, so Players mostly vanish. The refit is
/// kept only when lines in both directions support it, it fits them better than the input fit did,
/// and no single line decides it. Otherwise the input fit comes back unchanged.
struct CourtLineRefiner: CourtFitRefining {
    static let radiiPx: [Double] = [12, 6, 3]     // search radius per round, at 1920 px
    static let stepPx = 0.5                       // spacing of profile samples across a line
    static let spacingPx = 6.0                    // spacing of samples along a line
    static let junctionWidthPx = 1.5              // expected width of a floor/wall crease
    static let minContrast = 6.0                  // colour distance (0-255) between a line and the floor beside it
    static let minSNR = 3.0                       // contrast over the colour noise of the floor beside the line
    static let huberPx = 2.0                      // residuals beyond this count linearly, not quadratically
    static let priorPx = 4.0                      // how far the refit may move a landmark of the input fit for free
    static let minSamplesPerLine = 5
    static let maxLeaveOneOutShiftM = 0.05        // dropping any one line may move the floor at most this far
    static let maxShiftPx = 20.0                  // largest move of an in-image landmark, at 1920 px

    func refine(_ homography: CourtHomography, in image: CourtLineImage) -> CourtLineRefinement {
        Self.refine(homography, in: image)
    }

    static func refine(
        _ homography: CourtHomography,
        in image: CourtLineImage,
        radii: [Double] = radiiPx
    ) -> CourtLineRefinement {
        let scale = Double(max(image.width, image.height)) / 1920
        let h0 = Matrix3(homography.courtToPixel).normalizedByLast()
        let prior = prior(h0, image: image)
        var current = h0
        var samples = Samples()
        for radius in radii {
            samples = measure(current, image: image, radius: radius * scale)
            guard samples.count >= 2 * minSamplesPerLine else {
                return CourtLineRefinement(input: homography, homography: homography, accepted: false, reason: "\(samples.count) line samples")
            }
            guard let fitted = fit(current, samples.stacked(with: prior)) else {
                return CourtLineRefinement(input: homography, homography: homography, accepted: false, reason: "refit failed")
            }
            current = fitted
        }
        var report = guardRefit(h0, current, samples: samples, prior: prior, image: image)
        report.input = homography
        report.homography = report.accepted ? CourtHomography(courtToPixel: current.simd) : homography
        return report
    }

    // MARK: - Measuring line centres

    /// Line-centre samples: an image point and the court line it lies on.
    struct Samples {
        var points: [SIMD2<Double>] = []
        var lines: [SIMD3<Double>] = []
        var weights: [Double] = []
        /// Index into `CourtLineFeature.measured`, or -1 for a prior row.
        var features: [Int] = []

        var count: Int { points.count }

        func stacked(with prior: Samples) -> Samples {
            Samples(
                points: points + prior.points,
                lines: lines + prior.lines,
                weights: weights + prior.weights,
                features: features + prior.features
            )
        }

        func dropping(feature: Int) -> Samples {
            var out = Samples()
            for i in 0..<count where features[i] != feature {
                out.points.append(points[i]); out.lines.append(lines[i])
                out.weights.append(weights[i]); out.features.append(features[i])
            }
            return out
        }
    }

    static func measure(_ h: Matrix3, image: CourtLineImage, radius: Double) -> Samples {
        var segments: [String: (SIMD2<Double>, SIMD2<Double>)] = [:]
        for line in CourtLineFeature.all {
            let px = stations(h, line, image: image, margin: 0, spacing: 2).pixels
            if px.count >= 2 { segments[line.name] = (px[0], px[px.count - 1]) }
        }
        let imageScale = Double(max(image.width, image.height)) / 1920
        var samples = Samples()
        for (index, line) in CourtLineFeature.measured.enumerated() {
            let found = stations(h, line, image: image, margin: radius + 16, spacing: spacingPx)
            guard found.pixels.count >= 3, let direction = found.direction else { continue }
            let normal = SIMD2(-direction.y, direction.x)
            var widths = line.kind == .painted
                ? stripeWidths(h, line, at: found.positions, normal: normal)
                : [Double](repeating: junctionWidthPx * imageScale, count: found.pixels.count)
            let widest = widths.max() ?? 0
            // Room for the search, a band, and the floor on both sides of it (see `stripeCentres`).
            let reach = radius + widest / 2 + 1 + max(2, widest / 2) + 1
            let steps = Int((reach / stepPx).rounded(.up))
            let offsets = (-steps...steps).map { Double($0) * stepPx }
            let keep = clearOfOtherLines(line, found.pixels, normal: normal, offsets: offsets, segments: segments, h: h)
            guard keep.filter({ $0 }).count >= 3 else { continue }
            let pixels = zip(found.pixels, keep).filter(\.1).map(\.0)
            widths = zip(widths, keep).filter(\.1).map(\.0)
            let profiles = pixels.map { station in
                offsets.map { offset in image.bilinear(station + offset * normal) }
            }
            let centres = stripeCentres(profiles, widths: widths, radius: radius)
            for (station, centre) in zip(pixels, centres) {
                guard let centre else { continue }
                samples.points.append(station + centre * normal)
                samples.lines.append(line.courtLine)
                samples.weights.append(1)
                samples.features.append(index)
            }
        }
        return samples
    }

    /// Sub-pixel centre (px from the middle of each profile) of a band, or nil if none is clear.
    ///
    /// A band is a run of `width` px whose colour differs, in the same direction, from both sides
    /// of it: paint on floor, or the shadowed crease where a wall meets the floor. The search takes
    /// the strongest band within `radius`. Its centre is the midpoint of the two half-height
    /// crossings, each measured against the colour on its own side, so a wall brighter than the
    /// floor does not shift it.
    static func stripeCentres(_ profiles: [[SIMD3<Double>]], widths: [Double], radius: Double) -> [Double?] {
        let gap = Int((1.0 / stepPx).rounded(.toNearestOrEven))
        let reach = Int((radius / stepPx).rounded(.toNearestOrEven))
        return zip(profiles, widths).map { profile, width in
            let length = profile.count
            let middle = length / 2
            let half = max(1, Int((width / 2 / stepPx).rounded(.toNearestOrEven)))
            let band = max(Int((2.0 / stepPx).rounded(.toNearestOrEven)), half)
            var cumulative = [SIMD3<Double>](repeating: .zero, count: length + 1)
            for i in 0..<length { cumulative[i + 1] = cumulative[i] + profile[i] }
            func mean(_ lo: Int, _ hi: Int) -> SIMD3<Double> {
                let lo = min(max(lo, 0), length - 1), hi = min(max(hi, 0), length - 1)
                return (cumulative[hi + 1] - cumulative[lo]) / Double(hi - lo + 1)
            }

            var best = middle - reach
            var strength = -Double.infinity
            for c in (middle - reach)...(middle + reach) {
                let inside = mean(c - half, c + half)
                let toLeft = inside - mean(c - half - gap - band, c - half - gap - 1)
                let toRight = inside - mean(c + half + gap + 1, c + half + gap + band)
                let contrast = simd_dot(toLeft, toRight) > 0 ? min(simd_length(toLeft), simd_length(toRight)) : 0
                if contrast > strength { strength = contrast; best = c }
            }
            guard strength >= minContrast else { return nil }

            let c = best
            let l0 = c - half - gap - band, l1 = c - half - gap - 1
            let r0 = c + half + gap + 1, r1 = c + half + gap + band
            guard l0 >= 0, r1 < length else { return nil }
            let sideLeft = profile[l0...l1], sideRight = profile[r0...r1]
            let meanLeft = sideLeft.reduce(.zero, +) / Double(sideLeft.count)
            let meanRight = sideRight.reduce(.zero, +) / Double(sideRight.count)
            func variance(_ side: ArraySlice<SIMD3<Double>>, _ mean: SIMD3<Double>) -> Double {
                let squares = side.reduce(SIMD3<Double>.zero) { $0 + ($1 - mean) * ($1 - mean) }
                return (squares / Double(side.count)).sum()
            }
            let noise = (0.5 * (variance(sideLeft, meanLeft) + variance(sideRight, meanRight))).squareRoot()
            guard strength >= minSNR * noise else { return nil }

            let inside = profile[(c - half)...(c + half)].reduce(.zero, +) / Double(2 * half + 1)
            var colour = inside - (meanLeft + meanRight) / 2
            let colourLength = simd_length(colour)
            guard colourLength > 0 else { return nil }
            colour /= colourLength
            let signal = profile.map { simd_dot($0, colour) }
            var peak = c - half - gap
            for j in (c - half - gap)...(c + half + gap) where signal[j] > signal[peak] { peak = j }
            let leftLevel = (signal[peak] + simd_dot(meanLeft, colour)) / 2
            let rightLevel = (signal[peak] + simd_dot(meanRight, colour)) / 2
            var first = peak
            while first > l1, signal[first - 1] > leftLevel { first -= 1 }
            var last = peak
            while last < r0, signal[last + 1] > rightLevel { last += 1 }
            let rise = Double(first - 1) + (leftLevel - signal[first - 1]) / max(signal[first] - signal[first - 1], 1e-9)
            let fall = Double(last) + (signal[last] - rightLevel) / max(signal[last] - signal[last + 1], 1e-9)
            let centre = ((rise + fall) / 2 - Double(middle)) * stepPx
            guard abs(centre) <= radius, (fall - rise) * stepPx <= 2.5 * width + 2.5 else { return nil }
            return centre
        }
    }

    // MARK: - Refit

    /// Robust Levenberg-Marquardt refit: each point should lie on its court line, in image pixels.
    ///
    /// Solves for G = H⁻¹ (image → court) in normalized coordinates, where a point-to-line distance
    /// and its derivative are short closed forms. Returns the refit H, or nil.
    static func fit(_ h: Matrix3, _ samples: Samples) -> Matrix3? {
        let tImage = normalizer(samples.points)
        let width = Double(SquashCourtGeometry.courtWidthM), length = Double(SquashCourtGeometry.courtLengthM)
        let tCourt = normalizer([SIMD2(0, 0), SIMD2(width, 0), SIMD2(width, length), SIMD2(0, length)])
        let p = samples.points.map { tImage.apply(SIMD3($0.x, $0.y, 1)) }
        let tCourtInverse = tCourt.inverse
        let court = samples.lines.map { tCourtInverse.leftMultiply($0) }
        let perPx = tImage[0, 0]
        guard let hInverse = h.inverseOrNil, let tImageInverse = tImage.inverseOrNil else { return nil }
        var g = tCourt * hInverse * tImageInverse
        g = g / g.frobenius

        func residuals(_ g: Matrix3) -> (r: [Double], lines: [SIMD3<Double>], lengths: [Double]) {
            var r = [Double](repeating: 0, count: p.count)
            var lines = [SIMD3<Double>](repeating: .zero, count: p.count)
            var lengths = [Double](repeating: 0, count: p.count)
            for i in 0..<p.count {
                let line = g.leftMultiply(court[i])
                let norm = (line.x * line.x + line.y * line.y).squareRoot()
                lines[i] = line; lengths[i] = norm
                r[i] = simd_dot(line, p[i]) / norm
            }
            return (r, lines, lengths)
        }
        func cost(_ r: [Double], _ w: [Double]) -> Double {
            var total = 0.0
            for i in 0..<r.count { total += w[i] * r[i] * r[i] }
            return total
        }

        var (r, imageLines, lengths) = residuals(g)
        var damping = 1e-3
        for _ in 0..<50 {
            var w = [Double](repeating: 0, count: p.count)
            for i in 0..<p.count {
                let size = abs(r[i]) / perPx
                w[i] = samples.weights[i] * (size <= huberPx ? 1 : huberPx / max(size, 1e-12))
            }
            var a = [Double](repeating: 0, count: 81)
            var gradient = [Double](repeating: 0, count: 9)
            var jacobian = [Double](repeating: 0, count: 9)
            for n in 0..<p.count {
                let normal = SIMD3(imageLines[n].x / lengths[n], imageLines[n].y / lengths[n], 0)
                let q = p[n] - r[n] * normal
                for i in 0..<3 {
                    for j in 0..<3 { jacobian[3 * i + j] = court[n][i] * q[j] / lengths[n] }
                }
                for i in 0..<9 {
                    let wj = w[n] * jacobian[i]
                    gradient[i] += wj * r[n]
                    for k in i..<9 { a[9 * i + k] += wj * jacobian[k] }
                }
            }
            for i in 0..<9 { for k in 0..<i { a[9 * i + k] = a[9 * k + i] } }
            let currentCost = cost(r, w)
            var step = [Double](repeating: 0, count: 9)
            while true {
                var damped = a
                for i in 0..<9 { damped[9 * i + i] += damping * (a[9 * i + i] + 1e-12) }
                guard let solved = solve9(damped, gradient.map { -$0 }) else { damping = .infinity; break }
                step = solved
                var trial = g
                for i in 0..<3 { for j in 0..<3 { trial[i, j] += step[3 * i + j] } }
                trial = trial / trial.frobenius
                let next = residuals(trial)
                if cost(next.r, w) < currentCost {
                    g = trial
                    (r, imageLines, lengths) = next
                    damping = max(damping / 3, 1e-9)
                    break
                }
                damping *= 4
                if damping > 1e8 { break }
            }
            if damping > 1e8 || (step.map(abs).max() ?? 0) < 1e-10 { break }
        }
        guard let refit = (tCourtInverse * g * tImage).inverseOrNil else { return nil }
        return refit.normalizedByLast()
    }

    // MARK: - Guard

    /// Keep the refit only if it rests on enough lines, beats the input fit, and is stable.
    static func guardRefit(
        _ h0: Matrix3,
        _ h: Matrix3,
        samples: Samples,
        prior: Samples,
        image: CourtLineImage
    ) -> CourtLineRefinement {
        let imageScale = Double(max(image.width, image.height)) / 1920
        let after = distances(h, samples)
        var counts: [Int: Int] = [:]
        for (index, feature) in samples.features.enumerated() where abs(after[index]) <= 1.5 * imageScale {
            counts[feature, default: 0] += 1
        }
        for feature in Set(samples.features) where counts[feature] == nil { counts[feature] = 0 }
        let used = CourtLineFeature.measured.indices.filter { (counts[$0] ?? 0) >= minSamplesPerLine }
        let across = Set(used.map { CourtLineFeature.measured[$0] }.filter { $0.axis == .y }.map(\.value))
        let along = Set(used.map { CourtLineFeature.measured[$0] }.filter { $0.axis == .x }.map(\.value))
        let before = median(distances(h0, samples).map(abs))
        let afterMedian = median(after.map(abs))
        let leaveOneOut = leaveOneLineOut(h, samples: samples, prior: prior, used: used)
        let shift = largestLandmarkShift(h0, h, image: image) / imageScale

        var report = CourtLineRefinement(
            input: CourtHomography(courtToPixel: h0.simd),
            homography: CourtHomography(courtToPixel: h0.simd),
            accepted: false,
            reason: "ok",
            samplesPerLine: Dictionary(uniqueKeysWithValues: counts.map { (CourtLineFeature.measured[$0.key].name, $0.value) }),
            medianResidualBeforePx: before,
            medianResidualAfterPx: afterMedian,
            leaveOneOutShiftM: Dictionary(uniqueKeysWithValues: leaveOneOut.map { (CourtLineFeature.measured[$0.key].name, $0.value) }),
            maxLandmarkShiftPx: shift
        )
        if across.count < 2 || along.count < 2 {
            report.reason = "lines in both directions: \(across.count) across, \(along.count) along"
        } else if afterMedian >= before {
            report.reason = "residual did not drop"
        } else if let worst = leaveOneOut.max(by: { $0.value < $1.value }), worst.value > maxLeaveOneOutShiftM {
            report.reason = String(format: "dropping %@ moves the floor %.1f cm",
                                   CourtLineFeature.measured[worst.key].name, worst.value * 100)
        } else if shift > maxShiftPx {
            report.reason = String(format: "a landmark moved %.1f px", shift)
        } else {
            report.accepted = true
        }
        return report
    }

    /// For each line, how far (m, mean over the landmarks) the floor moves when it is left out.
    static func leaveOneLineOut(_ h: Matrix3, samples: Samples, prior: Samples, used: [Int]) -> [Int: Double] {
        let probes = landmarksM
        let pixels = probes.map { h.project($0) }
        var moves: [Int: Double] = [:]
        for feature in used {
            guard let refit = fit(h, samples.dropping(feature: feature).stacked(with: prior)),
                  let inverse = refit.inverseOrNil else {
                moves[feature] = .infinity
                continue
            }
            let total = zip(pixels, probes).reduce(0.0) { $0 + simd_distance(inverse.project($1.0), $1.1) }
            moves[feature] = total / Double(probes.count)
        }
        return moves
    }

    // MARK: - Helpers

    static let landmarksM: [SIMD2<Double>] = CalibrationLandmark.allCases.compactMap { landmark in
        SquashCourtGeometry.courtMeters(for: landmark).map { SIMD2(Double($0.x), Double($0.y)) }
    }

    /// Each in-image landmark of the input fit, as two weak point-on-line rows (x and y).
    static func prior(_ h0: Matrix3, image: CourtLineImage) -> Samples {
        let sigma = priorPx * Double(max(image.width, image.height)) / 1920
        var prior = Samples()
        for m in landmarksM {
            let v = h0.apply(SIMD3(m.x, m.y, 1))
            let p = SIMD2(v.x / v.z, v.y / v.z)
            guard v.z > 0, p.x >= 0, p.x < Double(image.width), p.y >= 0, p.y < Double(image.height) else { continue }
            for line in [CourtLineFeature.courtLine(axis: .x, value: m.x), CourtLineFeature.courtLine(axis: .y, value: m.y)] {
                prior.points.append(p)
                prior.lines.append(line)
                prior.weights.append(1 / (sigma * sigma))
                prior.features.append(-1)
            }
        }
        return prior
    }

    /// Points along a court line whose projection is in the image, about `spacing` px apart.
    static func stations(
        _ h: Matrix3,
        _ line: CourtLineFeature,
        image: CourtLineImage,
        margin: Double,
        spacing: Double
    ) -> (positions: [Double], pixels: [SIMD2<Double>], direction: SIMD2<Double>?) {
        let w = Double(image.width), hgt = Double(image.height)
        var positions: [Double] = [], pixels: [SIMD2<Double>] = []
        var last: SIMD2<Double>?
        for i in 0..<600 {
            let s = line.start + (line.end - line.start) * Double(i) / 599
            let m = line.courtPoint(at: s)
            let v = h.apply(SIMD3(m.x, m.y, 1))
            let px = SIMD2(v.x / v.z, v.y / v.z)
            guard v.z > 0, px.x > margin, px.x < w - 1 - margin, px.y > margin, px.y < hgt - 1 - margin else { continue }
            if let last, simd_distance(px, last) < spacing { continue }
            positions.append(s); pixels.append(px); last = px
        }
        guard pixels.count >= 2 else { return (positions, pixels, nil) }
        return (positions, pixels, simd_normalize(pixels[pixels.count - 1] - pixels[0]))
    }

    /// Whether each station's profile stays clear of every crossing court line.
    static func clearOfOtherLines(
        _ line: CourtLineFeature,
        _ pixels: [SIMD2<Double>],
        normal: SIMD2<Double>,
        offsets: [Double],
        segments: [String: (SIMD2<Double>, SIMD2<Double>)],
        h: Matrix3
    ) -> [Bool] {
        let coarse = stride(from: 0, to: offsets.count, by: 4).map { offsets[$0] }
        var keep = [Bool](repeating: true, count: pixels.count)
        for other in CourtLineFeature.all {
            guard other.name != line.name, let (a, b) = segments[other.name],
                  !(other.axis == line.axis && other.value == line.value) else { continue }
            let clearance = other.kind == .painted
                ? stripeWidths(h, other, at: [(other.start + other.end) / 2], normal: unitNormal(b - a)).max() ?? 0
                : 2.0
            for (index, station) in pixels.enumerated() where keep[index] {
                let gap = coarse.map { segmentDistance(station + $0 * normal, a, b) }.min() ?? 0
                if !(gap > clearance / 2 + 4) { keep[index] = false }
            }
        }
        return keep
    }

    /// Image width, across the line, of a painted stripe 50 mm wide at the court positions `s`.
    static func stripeWidths(_ h: Matrix3, _ line: CourtLineFeature, at s: [Double], normal: SIMD2<Double>) -> [Double] {
        let half = Double(SquashCourtGeometry.lineWidthM) / 2
        return s.map { position in
            let lo = h.project(line.courtPoint(at: position, offset: -half))
            let hi = h.project(line.courtPoint(at: position, offset: half))
            return abs(simd_dot(hi - lo, normal))
        }
    }

    /// Signed pixel distance of each sample from its court line projected through `h`.
    static func distances(_ h: Matrix3, _ samples: Samples) -> [Double] {
        guard let inverse = h.inverseOrNil else { return samples.points.map { _ in .infinity } }
        return zip(samples.points, samples.lines).map { point, line in
            let imageLine = inverse.leftMultiply(line)
            return (imageLine.x * point.x + imageLine.y * point.y + imageLine.z)
                / (imageLine.x * imageLine.x + imageLine.y * imageLine.y).squareRoot()
        }
    }

    static func largestLandmarkShift(_ h0: Matrix3, _ h: Matrix3, image: CourtLineImage) -> Double {
        var largest: Double?
        for m in landmarksM {
            let before = h0.project(m)
            guard before.x >= 0, before.x < Double(image.width), before.y >= 0, before.y < Double(image.height) else { continue }
            largest = max(largest ?? 0, simd_distance(h.project(m), before))
        }
        return largest ?? 0
    }

    static func normalizer(_ points: [SIMD2<Double>]) -> Matrix3 {
        let centre = points.reduce(.zero, +) / Double(points.count)
        let spread = points.reduce(0.0) { $0 + simd_distance($1, centre) } / Double(points.count)
        let s = spread > 1e-9 ? 2.0.squareRoot() / spread : 1
        return Matrix3(rows: [s, 0, -s * centre.x, 0, s, -s * centre.y, 0, 0, 1])
    }

    static func unitNormal(_ d: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2(-d.y, d.x) / simd_length(d)
    }

    static func segmentDistance(_ point: SIMD2<Double>, _ a: SIMD2<Double>, _ b: SIMD2<Double>) -> Double {
        let d = b - a
        let t = min(max(simd_dot(point - a, d) / max(simd_dot(d, d), 1e-12), 0), 1)
        return simd_distance(point, a + t * d)
    }

    static func median(_ values: [Double]) -> Double {
        let sorted = values.sorted()
        guard !sorted.isEmpty else { return .nan }
        let mid = sorted.count / 2
        return sorted.count % 2 == 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid]
    }

    /// Solves a 9×9 row-major system by Gaussian elimination with partial pivoting.
    static func solve9(_ matrix: [Double], _ rhs: [Double]) -> [Double]? {
        var a = matrix, b = rhs
        for col in 0..<9 {
            var pivot = col
            for row in (col + 1)..<9 where abs(a[9 * row + col]) > abs(a[9 * pivot + col]) { pivot = row }
            guard a[9 * pivot + col] != 0, a[9 * pivot + col].isFinite else { return nil }
            if pivot != col {
                for c in 0..<9 { a.swapAt(9 * col + c, 9 * pivot + c) }
                b.swapAt(col, pivot)
            }
            for row in (col + 1)..<9 {
                let factor = a[9 * row + col] / a[9 * col + col]
                guard factor != 0 else { continue }
                for c in col..<9 { a[9 * row + c] -= factor * a[9 * col + c] }
                b[row] -= factor * b[col]
            }
        }
        var x = [Double](repeating: 0, count: 9)
        for row in stride(from: 8, through: 0, by: -1) {
            var total = b[row]
            for c in (row + 1)..<9 { total -= a[9 * row + c] * x[c] }
            x[row] = total / a[9 * row + row]
        }
        return x.allSatisfy(\.isFinite) ? x : nil
    }
}

/// A row-major 3×3 matrix, so the refiner's algebra reads like the reference's numpy.
struct Matrix3: Sendable, Equatable {
    var m: [Double]

    init(rows: [Double]) { m = rows }

    /// From a column-major `simd_double3x3`.
    init(_ s: simd_double3x3) {
        m = (0..<3).flatMap { row in (0..<3).map { col in s[col][row] } }
    }

    var simd: simd_double3x3 {
        simd_double3x3(rows: [SIMD3(m[0], m[1], m[2]), SIMD3(m[3], m[4], m[5]), SIMD3(m[6], m[7], m[8])])
    }

    subscript(row: Int, col: Int) -> Double {
        get { m[3 * row + col] }
        set { m[3 * row + col] = newValue }
    }

    static func * (a: Matrix3, b: Matrix3) -> Matrix3 {
        var out = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { for k in 0..<3 { out[3 * i + j] += a[i, k] * b[k, j] } } }
        return Matrix3(rows: out)
    }

    static func / (a: Matrix3, s: Double) -> Matrix3 { Matrix3(rows: a.m.map { $0 / s }) }

    var frobenius: Double { m.reduce(0) { $0 + $1 * $1 }.squareRoot() }

    func normalizedByLast() -> Matrix3 { self / m[8] }

    var inverse: Matrix3 { Matrix3(simd.inverse) }

    var inverseOrNil: Matrix3? {
        let s = simd
        let det = s.determinant
        guard det != 0, det.isFinite else { return nil }
        let inv = Matrix3(s.inverse)
        return inv.m.allSatisfy(\.isFinite) ? inv : nil
    }

    /// M · v (v a column vector).
    func apply(_ v: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(m[0] * v.x + m[1] * v.y + m[2] * v.z,
              m[3] * v.x + m[4] * v.y + m[5] * v.z,
              m[6] * v.x + m[7] * v.y + m[8] * v.z)
    }

    /// v · M (v a row vector), how a line transforms.
    func leftMultiply(_ v: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(v.x * m[0] + v.y * m[3] + v.z * m[6],
              v.x * m[1] + v.y * m[4] + v.z * m[7],
              v.x * m[2] + v.y * m[5] + v.z * m[8])
    }

    func project(_ p: SIMD2<Double>) -> SIMD2<Double> {
        let v = apply(SIMD3(p.x, p.y, 1))
        return SIMD2(v.x / v.z, v.y / v.z)
    }
}

extension CourtLineImage {
    /// Bilinear RGB sample at a pixel position (pixel centres at integer coordinates), clamped to
    /// the image as the reference clamps.
    func bilinear(_ p: SIMD2<Double>) -> SIMD3<Double> {
        let x = min(max(p.x, 0), Double(width) - 1.001)
        let y = min(max(p.y, 0), Double(height) - 1.001)
        let x0 = Int(x), y0 = Int(y)
        let fx = x - Double(x0), fy = y - Double(y0)
        func pixel(_ x: Int, _ y: Int) -> SIMD3<Double> {
            let i = 3 * (y * width + x)
            return SIMD3(Double(pixels[i]), Double(pixels[i + 1]), Double(pixels[i + 2]))
        }
        let top = pixel(x0, y0) * (1 - fx) + pixel(x0 + 1, y0) * fx
        let bottom = pixel(x0, y0 + 1) * (1 - fx) + pixel(x0 + 1, y0 + 1) * fx
        return top * (1 - fy) + bottom * fy
    }
}
