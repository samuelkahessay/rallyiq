import CoreGraphics
import CoreVideo
import XCTest
@testable import RallyIQ

final class PlayerAppearanceTests: XCTestCase {
    // MARK: Signature stability and separation

    func testSignatureIsStableUnderBrightnessAndWhiteBalanceShiftButSeparatesPlayers() throws {
        let base = try signatures(Lighting.neutral)
        let dim = try signatures(Lighting(brightness: 0.55))
        let bright = try signatures(Lighting(brightness: 1.3))
        let warm = try signatures(Lighting(redGain: 1.2, blueGain: 0.8))
        let cool = try signatures(Lighting(redGain: 0.8, blueGain: 1.2))
        let glassDim = try signatures(Lighting(brightness: 0.7, redGain: 1.15, blueGain: 0.85))

        let betweenPlayers = try XCTUnwrap(base.red.distance(to: base.blue))
        XCTAssertGreaterThan(betweenPlayers, 0.5, "two differently dressed Players must be far apart")

        for (name, shifted) in [("dim", dim), ("bright", bright), ("warm", warm), ("cool", cool), ("glassDim", glassDim)] {
            let sameRed = try XCTUnwrap(base.red.distance(to: shifted.red))
            let sameBlue = try XCTUnwrap(base.blue.distance(to: shifted.blue))
            XCTAssertLessThan(sameRed, 0.12, "\(name): same Player must stay close")
            XCTAssertLessThan(sameBlue, 0.12, "\(name): same Player must stay close")
            XCTAssertLessThan(sameRed * 3, betweenPlayers, "\(name): lighting moves a Player far less than the other Player does")
            // A shifted frame still tells the Players apart: each is nearer to itself.
            XCTAssertLessThan(sameRed, try XCTUnwrap(base.blue.distance(to: shifted.red)))
            XCTAssertLessThan(sameBlue, try XCTUnwrap(base.red.distance(to: shifted.blue)))
        }
    }

    func testSignatureNeverReadsAboveTheShoulderLine() throws {
        let plain = try signatures(Lighting.neutral)
        let repaintedHead = try signatures(Lighting.neutral, headColor: (0.1, 0.9, 0.2))

        XCTAssertEqual(plain.red, repaintedHead.red, "the head and face region must not influence the signature")
        XCTAssertEqual(plain.blue, repaintedHead.blue)
    }

    func testRegionsLieBelowShoulderAndHipLines() throws {
        let regions = PlayerAppearanceRegions(pose: Self.pose(centerX: 0.25))

        let torso = try XCTUnwrap(regions.torso)
        let legs = try XCTUnwrap(regions.legs)
        XCTAssertGreaterThan(torso.minY, Self.shoulderY)
        XCTAssertLessThan(torso.maxY, Self.hipY)
        XCTAssertGreaterThan(legs.minY, Self.hipY)
        XCTAssertLessThan(legs.maxY, Self.kneeY)
    }

    func testRegionsAreOmittedWhenTheirJointsAreNotConfident() {
        var pose = Self.pose(centerX: 0.25)
        pose.joints[.leftKnee] = JointPoint(x: 0.23, y: Self.kneeY, confidence: 0.1)
        pose.joints[.rightKnee] = JointPoint(x: 0.27, y: Self.kneeY, confidence: 0.1)
        XCTAssertNil(PlayerAppearanceRegions(pose: pose).legs)
        XCTAssertNotNil(PlayerAppearanceRegions(pose: pose).torso)

        pose.joints[.leftShoulder] = nil
        pose.joints[.rightShoulder] = nil
        XCTAssertNil(PlayerAppearanceRegions(pose: pose).torso)
    }

    func testExtractorReturnsNoSignatureForAnUnsupportedPixelFormat() throws {
        var buffer: CVPixelBuffer?
        CVPixelBufferCreate(nil, 64, 36, kCVPixelFormatType_32ARGB, nil, &buffer)
        let pixelBuffer = try XCTUnwrap(buffer)

        let result = PlayerAppearanceExtractor.signatures(for: [Self.pose(centerX: 0.25)], in: pixelBuffer)

        XCTAssertEqual(result.count, 1)
        XCTAssertNil(result[0])
    }

    // MARK: Memory

    func testMemoryGivesAppearanceNoWeightWhenPlayersDressAlike() throws {
        var memory = PlayerAppearanceMemory()
        let shirt = AppearanceColorSample(red: 0.85, green: 0.12, blue: 0.12)
        let nearlyTheSame = AppearanceColorSample(red: 0.85, green: 0.16, blue: 0.12)
        let shorts = AppearanceColorSample(red: 0.1, green: 0.1, blue: 0.3)
        memory.observe(signature(shirt: shirt, shorts: shorts), in: .player1)
        memory.observe(signature(shirt: nearlyTheSame, shorts: shorts), in: .player2)

        XCTAssertEqual(memory.discriminability, 0, accuracy: 0.001)
        XCTAssertEqual(memory.cost(of: signature(shirt: shirt, shorts: shorts), in: .player2), 0, accuracy: 0.0001)
    }

    func testMemoryWeighsAppearanceWhenPlayersDressDifferently() throws {
        var memory = PlayerAppearanceMemory()
        let red = signature(shirt: AppearanceColorSample(red: 0.85, green: 0.15, blue: 0.15), shorts: AppearanceColorSample(red: 0.1, green: 0.1, blue: 0.3))
        let blue = signature(shirt: AppearanceColorSample(red: 0.15, green: 0.25, blue: 0.85), shorts: AppearanceColorSample(red: 0.9, green: 0.9, blue: 0.9))
        memory.observe(red, in: .player1)
        memory.observe(blue, in: .player2)

        XCTAssertEqual(memory.discriminability, 1, accuracy: 0.001)
        XCTAssertLessThan(memory.cost(of: red, in: .player1), 0.01)
        XCTAssertGreaterThan(memory.cost(of: red, in: .player2), 1.0)
    }

    func testMemoryReferenceFollowsLightingDriftSlowly() throws {
        var memory = PlayerAppearanceMemory()
        let before = signature(shirt: AppearanceColorSample(red: 0.85, green: 0.15, blue: 0.15), shorts: AppearanceColorSample(red: 0.1, green: 0.1, blue: 0.3))
        let after = signature(shirt: AppearanceColorSample(red: 0.15, green: 0.25, blue: 0.85), shorts: AppearanceColorSample(red: 0.9, green: 0.9, blue: 0.9))
        memory.observe(before, in: .player1)
        let start = try XCTUnwrap(memory.mismatch(of: after, with: .player1))

        memory.observe(after, in: .player1)
        let oneTick = try XCTUnwrap(memory.mismatch(of: after, with: .player1))
        for _ in 0..<60 { memory.observe(after, in: .player1) }
        let settled = try XCTUnwrap(memory.mismatch(of: after, with: .player1))

        XCTAssertLessThan(oneTick, start)
        XCTAssertGreaterThan(oneTick, start * 0.7, "one frame must not rewrite the reference")
        XCTAssertLessThan(settled, 0.1, "a sustained change is followed")
    }

    // MARK: Synthetic frames

    private struct Lighting {
        var brightness: Float = 1
        var redGain: Float = 1
        var blueGain: Float = 1
        static let neutral = Lighting()

        func apply(_ color: (Float, Float, Float)) -> (Float, Float, Float) {
            (min(color.0 * redGain * brightness, 1), min(color.1 * brightness, 1), min(color.2 * blueGain * brightness, 1))
        }
    }

    private static let shoulderY = 0.30
    private static let hipY = 0.55
    private static let kneeY = 0.75

    private static func pose(centerX x: Double) -> CourtPlayerPose {
        func joint(_ dx: Double, _ y: Double) -> JointPoint { JointPoint(x: x + dx, y: y, confidence: 0.9) }
        return CourtPlayerPose(joints: [
            .nose: joint(0, 0.20), .neck: joint(0, 0.27),
            .leftShoulder: joint(-0.03, shoulderY), .rightShoulder: joint(0.03, shoulderY),
            .leftHip: joint(-0.02, hipY), .rightHip: joint(0.02, hipY),
            .leftKnee: joint(-0.02, kneeY), .rightKnee: joint(0.02, kneeY),
            .leftAnkle: joint(-0.02, 0.95), .rightAnkle: joint(0.02, 0.95)
        ])
    }

    /// Red shirt over navy shorts at the left of the frame; blue shirt over white shorts at the
    /// right, on a wood-coloured floor with a pale wall.
    private func signatures(
        _ lighting: Lighting,
        headColor: (Float, Float, Float) = (0.85, 0.65, 0.55)
    ) throws -> (red: PlayerAppearanceSignature, blue: PlayerAppearanceSignature) {
        let buffer = try makeBuffer(width: 320, height: 180, lighting: lighting) { paint in
            paint(CGRect(x: 0, y: 0, width: 1, height: 0.6), (0.60, 0.58, 0.55))
            paint(CGRect(x: 0, y: 0.6, width: 1, height: 0.4), (0.55, 0.40, 0.28))
            for (centerX, shirt, shorts) in [
                (0.25, (Float(0.65), Float(0.10), Float(0.10)), (Float(0.08), Float(0.08), Float(0.30))),
                (0.75, (Float(0.10), Float(0.20), Float(0.65)), (Float(0.78), Float(0.78), Float(0.78)))
            ] {
                paint(CGRect(x: centerX - 0.035, y: 0.14, width: 0.07, height: 0.14), headColor)
                paint(CGRect(x: centerX - 0.06, y: 0.29, width: 0.12, height: 0.26), shirt)
                paint(CGRect(x: centerX - 0.06, y: 0.55, width: 0.12, height: 0.2), shorts)
                paint(CGRect(x: centerX - 0.05, y: 0.75, width: 0.1, height: 0.22), (0.85, 0.65, 0.55))
            }
        }
        let result = PlayerAppearanceExtractor.signatures(
            for: [Self.pose(centerX: 0.25), Self.pose(centerX: 0.75)],
            in: buffer
        )
        return (try XCTUnwrap(result[0]), try XCTUnwrap(result[1]))
    }

    private func makeBuffer(
        width: Int,
        height: Int,
        lighting: Lighting,
        scene: ((CGRect, (Float, Float, Float)) -> Void) -> Void
    ) throws -> CVPixelBuffer {
        var created: CVPixelBuffer?
        CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &created)
        let buffer = try XCTUnwrap(created)
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        let base = try XCTUnwrap(CVPixelBufferGetBaseAddress(buffer)).assumingMemoryBound(to: UInt8.self)
        let bytesPerRow = CVPixelBufferGetBytesPerRow(buffer)

        scene { rect, color in
            let lit = lighting.apply(color)
            let x0 = Int((rect.minX * Double(width)).rounded()), x1 = Int((rect.maxX * Double(width)).rounded())
            let y0 = Int((rect.minY * Double(height)).rounded()), y1 = Int((rect.maxY * Double(height)).rounded())
            for y in max(y0, 0)..<min(y1, height) {
                for x in max(x0, 0)..<min(x1, width) {
                    // Deterministic sensor-like noise of about +/-2%.
                    let noise = Float((x &* 31 &+ y &* 17) % 9) / 8 * 0.04 - 0.02
                    let pixel = base + y * bytesPerRow + x * 4
                    pixel[2] = UInt8(max(0, min(255, (lit.0 + noise) * 255)))
                    pixel[1] = UInt8(max(0, min(255, (lit.1 + noise) * 255)))
                    pixel[0] = UInt8(max(0, min(255, (lit.2 + noise) * 255)))
                    pixel[3] = 255
                }
            }
        }
        return buffer
    }

    private func signature(shirt: AppearanceColorSample, shorts: AppearanceColorSample) -> PlayerAppearanceSignature {
        PlayerAppearanceSignature(
            torsoSamples: Array(repeating: shirt, count: 100),
            legSamples: Array(repeating: shorts, count: 100),
            reference: FrameColorReference(samples: [
                AppearanceColorSample(red: 0.78, green: 0.76, blue: 0.72),
                AppearanceColorSample(red: 0.55, green: 0.40, blue: 0.28)
            ])
        )
    }
}
