import XCTest
import simd
import CoreVideo
@testable import RallyIQ

/// Tests `CourtLineRefiner` on synthetic courts drawn through a known homography, the same cases as
/// `training/court/tests/test_refine_court.py`.
final class CourtLineRefinerTests: XCTestCase {
    private static let size = (width: 1280, height: 720)
    /// A real behind-the-back-wall calibration, scaled to 1280 × 720.
    private static let landmarksPx: [CalibrationLandmark: SIMD2<Double>] = [
        .frontLeft: SIMD2(371.4, 403.1), .frontRight: SIMD2(909.7, 412.3), .shortLeftWall: SIMD2(170.7, 505.8),
        .shortLeftOuter: SIMD2(415.8, 509.7), .tPoint: SIMD2(652.1, 513.5), .shortRightOuter: SIMD2(887.3, 517.3),
        .shortRightWall: SIMD2(1128.8, 521.1), .serviceLeftRear: SIMD2(350.4, 583.1),
        .serviceCenterRear: SIMD2(659.8, 587.8), .serviceRightRear: SIMD2(967.2, 592.5),
    ]
    private static let wood = SIMD3<Double>(205, 180, 140), red = SIMD3<Double>(170, 45, 45)
    private static let blue = SIMD3<Double>(60, 95, 150), white = SIMD3<Double>(245, 245, 245)
    private static let wall = SIMD3<Double>(235, 235, 230)

    func testRecoversTheTrueCourtFromAPerturbedFitRedOnWood() {
        assertRecovers(floor: Self.wood, paint: Self.red)
    }

    func testRecoversTheTrueCourtFromAPerturbedFitWhiteOnBlue() {
        assertRecovers(floor: Self.blue, paint: Self.white)
    }

    func testPlayersStandingOnLinesDoNotPullTheFit() {
        let truth = Self.trueHomography()
        // On the T and both box sides.
        let players = [(630, 430, 680, 540), (300, 470, 340, 600), (880, 480, 930, 610)]

        let refinement = CourtLineRefiner.refine(
            Self.perturbedHomography(seed: 2),
            in: Self.render(truth, occluders: players)
        )

        XCTAssertTrue(refinement.accepted, refinement.reason)
        XCTAssertLessThan(Self.worstLineGapPx(refinement.homography, truth), 0.15)
    }

    func testKeepsTheInputFitWhenTheImageHasNoLines() {
        let start = Self.perturbedHomography(seed: 1)
        var noise = Self.gaussian(seed: 3)
        let floorOnly = CourtLineImage(
            width: Self.size.width,
            height: Self.size.height,
            pixels: (0..<(Self.size.width * Self.size.height * 3)).map { _ in UInt8((150 + 2 * noise()).rounded()) }
        )

        let refinement = CourtLineRefiner.refine(start, in: floorOnly)

        XCTAssertFalse(refinement.accepted)
        XCTAssertEqual(refinement.homography, start)
    }

    func testKeepsTheInputFitWhenOnlyOneDirectionOfLineIsVisible() {
        let truth = Self.trueHomography()
        // Hide everything below the short line: the box and half lines, the only lines along the court.
        let image = Self.render(truth, walls: false, hideFromRow: 525)
        let start = Self.perturbedHomography(seed: 1)

        let refinement = CourtLineRefiner.refine(start, in: image)

        XCTAssertFalse(refinement.accepted)
        XCTAssertEqual(refinement.homography, start)
    }

    private func assertRecovers(floor: SIMD3<Double>, paint: SIMD3<Double>, file: StaticString = #filePath, line: UInt = #line) {
        let truth = Self.trueHomography()
        let start = Self.perturbedHomography(seed: 1)
        XCTAssertGreaterThan(Self.worstLineGapPx(start, truth), 3.0, file: file, line: line)

        let refinement = CourtLineRefiner.refine(start, in: Self.render(truth, floor: floor, paint: paint))

        XCTAssertTrue(refinement.accepted, refinement.reason, file: file, line: line)
        XCTAssertLessThan(Self.worstLineGapPx(refinement.homography, truth), 0.1, file: file, line: line)
    }

    // MARK: - Frame copies

    /// A 7 × 3 BGRA frame (63 RGB bytes: three 16-byte vectors and a tail) filled from `byte(index)`.
    private static func frame(time: TimeInterval, byte: (Int) -> UInt8) -> CameraFrame {
        let buffer = makeTestPixelBuffer(width: 7, height: 3)
        CVPixelBufferLockBaseAddress(buffer, [])
        let base = CVPixelBufferGetBaseAddress(buffer)!.assumingMemoryBound(to: UInt8.self)
        let rowBytes = CVPixelBufferGetBytesPerRow(buffer)
        for row in 0..<3 {
            for col in 0..<7 {
                let rgb = 3 * (row * 7 + col)
                base[row * rowBytes + 4 * col + 0] = byte(rgb + 2)
                base[row * rowBytes + 4 * col + 1] = byte(rgb + 1)
                base[row * rowBytes + 4 * col + 2] = byte(rgb)
                base[row * rowBytes + 4 * col + 3] = 255
            }
        }
        CVPixelBufferUnlockBaseAddress(buffer, [])
        return CameraFrame(pixelBuffer: buffer, time: time, orientation: .up)
    }

    func testMedianOfFrameCopiesMatchesAPerByteMedian() {
        for count in [5, 6] {
            var copies = CourtLineFrames()
            var random = Self.uniform(seed: UInt64(count))
            let values = (0..<count).map { _ in (0..<63).map { _ in UInt8(random() * 255) } }
            for (k, bytes) in values.enumerated() {
                copies.offer(Self.frame(time: Double(k), byte: { bytes[$0] }))
            }

            let median = copies.median()

            let expected = (0..<63).map { index -> UInt8 in
                let sorted = values.map { $0[index] }.sorted()
                return count % 2 == 1 ? sorted[count / 2]
                    : UInt8((Int(sorted[count / 2 - 1]) + Int(sorted[count / 2]) + 1) / 2)
            }
            XCTAssertEqual(median?.pixels, expected, "\(count) copies")
        }
    }

    func testFrameCopiesStayWithinCapacity() {
        var copies = CourtLineFrames()
        for k in 0..<40 { copies.offer(Self.frame(time: Double(k) * 0.18, byte: { _ in 0 })) }

        // 40 frames 0.18 s apart, about 20 of them due for a copy: the store keeps `capacity`.
        XCTAssertEqual(copies.count, CourtLineFrames.capacity)
        XCTAssertNil(CourtLineFrames().median(), "no median without copies")
    }

    // MARK: - Synthetic courts

    private static func trueHomography() -> CourtHomography {
        fit(landmarksPx)
    }

    /// The true court fitted to landmarks moved by up to `pixels`, like a network fit.
    private static func perturbedHomography(seed: UInt64, pixels: Double = 4) -> CourtHomography {
        var random = uniform(seed: seed)
        return fit(landmarksPx.mapValues { $0 + SIMD2(pixels * (2 * random() - 1), pixels * (2 * random() - 1)) })
    }

    private static func fit(_ landmarks: [CalibrationLandmark: SIMD2<Double>]) -> CourtHomography {
        let ordered = CalibrationLandmark.allCases.compactMap { landmark in landmarks[landmark].map { (landmark, $0) } }
        let court = ordered.map { landmark, _ in
            let m = SquashCourtGeometry.courtMeters(for: landmark)!
            return SIMD2(Double(m.x), Double(m.y))
        }
        return CourtHomography(courtToPixel: CourtHomographySolver.solve(court: court, pixel: ordered.map(\.1))!)
    }

    /// Largest pixel distance between two fits over the in-image points of the painted lines.
    private static func worstLineGapPx(_ a: CourtHomography, _ b: CourtHomography) -> Double {
        var worst = 0.0
        for line in CourtLineFeature.painted {
            for i in 0..<50 {
                let m = line.courtPoint(at: line.start + (line.end - line.start) * Double(i) / 49)
                let pa = a.pixel(forCourtMeters: m), pb = b.pixel(forCourtMeters: m)
                guard pb.x >= 0, pb.x < Double(size.width), pb.y >= 0, pb.y < Double(size.height) else { continue }
                worst = max(worst, ((pa.x - pb.x) * (pa.x - pb.x) + (pa.y - pb.y) * (pa.y - pb.y)).squareRoot())
            }
        }
        return worst
    }

    /// Court lines through `homography` on a plain floor, 4 × 4 supersampled where a pixel's corners
    /// disagree, with mild noise. With `walls`, everything off the floor is wall, and each floor/wall
    /// junction is a shadowed crease 2 px wide, about what a real corner shows.
    private static func render(
        _ homography: CourtHomography,
        floor: SIMD3<Double> = wood,
        paint: SIMD3<Double> = red,
        walls: Bool = true,
        occluders: [(Int, Int, Int, Int)] = [],
        hideFromRow: Int? = nil
    ) -> CourtLineImage {
        let (width, height) = size
        let g = homography.pixelToCourt
        let courtWidth = Double(SquashCourtGeometry.courtWidthM)
        let half = Double(SquashCourtGeometry.lineWidthM) / 2
        let junctionLines: [(line: SIMD3<Double>, axis: CourtLineFeature.Axis, start: Double, end: Double)] =
            walls ? CourtLineFeature.junctions.map { junction in
                let court = junction.courtLine
                // A court line transforms as a row vector: l_image = l_court · G.
                let image = SIMD3(simd_dot(court, g[0]), simd_dot(court, g[1]), simd_dot(court, g[2]))
                return (image, junction.axis, junction.start, junction.end)
            } : []

        func colour(_ u: Double, _ v: Double) -> SIMD3<Double> {
            let w = g[0][2] * u + g[1][2] * v + g[2][2]
            let x = (g[0][0] * u + g[1][0] * v + g[2][0]) / w
            let y = (g[0][1] * u + g[1][1] * v + g[2][1]) / w
            for junction in junctionLines {
                let l = junction.line
                let pixels = abs(l.x * u + l.y * v + l.z) / (l.x * l.x + l.y * l.y).squareRoot()
                let along = junction.axis == .x ? y : x
                if w > 0, pixels <= 1, along >= junction.start - 0.1, along <= junction.end + 0.1 { return 0.5 * floor }
            }
            let onFloor = walls ? (w > 0 && x >= 0 && x <= courtWidth && y >= 0) : true
            guard onFloor else { return wall }
            for line in CourtLineFeature.painted {
                let (across, along) = line.axis == .x ? (x, y) : (y, x)
                if abs(across - line.value) <= half, along >= line.start - half, along <= line.end + half { return paint }
            }
            return floor
        }

        // Colours at pixel corners; a pixel whose four corners agree needs no supersampling.
        var corners = [SIMD3<Double>](repeating: .zero, count: (width + 1) * (height + 1))
        for row in 0...height {
            for col in 0...width { corners[row * (width + 1) + col] = colour(Double(col) - 0.5, Double(row) - 0.5) }
        }
        var noise = gaussian(seed: 0)
        var pixels = [UInt8](repeating: 0, count: width * height * 3)
        for row in 0..<height {
            for col in 0..<width {
                let c = corners[row * (width + 1) + col]
                var value: SIMD3<Double>
                if c == corners[row * (width + 1) + col + 1], c == corners[(row + 1) * (width + 1) + col],
                   c == corners[(row + 1) * (width + 1) + col + 1] {
                    value = c
                } else {
                    value = .zero
                    for sy in 0..<4 {
                        for sx in 0..<4 {
                            value += colour(Double(col) - 0.5 + (Double(sx) + 0.5) / 4, Double(row) - 0.5 + (Double(sy) + 0.5) / 4)
                        }
                    }
                    value /= 16
                }
                if let hideFromRow, row >= hideFromRow { value = floor }
                for (x0, y0, x1, y1) in occluders where col >= x0 && col < x1 && row >= y0 && row < y1 {
                    value = SIMD3(40, 40, 60)
                }
                for channel in 0..<3 {
                    pixels[3 * (row * width + col) + channel] = UInt8(min(max(value[channel] + 2 * noise(), 0), 255).rounded())
                }
            }
        }
        return CourtLineImage(width: width, height: height, pixels: pixels)
    }

    // MARK: - Deterministic randomness

    private static func uniform(seed: UInt64) -> () -> Double {
        var state = seed &* 0x9E3779B97F4A7C15 | 1
        return {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return Double(state >> 11) / Double(1 << 53)
        }
    }

    /// Standard normal samples (Box-Muller).
    private static func gaussian(seed: UInt64) -> () -> Double {
        var random = uniform(seed: seed)
        return {
            let u = max(random(), 1e-12), v = random()
            return (-2 * log(u)).squareRoot() * cos(2 * .pi * v)
        }
    }
}
