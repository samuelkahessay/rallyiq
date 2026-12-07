import CoreGraphics
import CoreVideo
import Foundation
import simd
import XCTest
@testable import RallyIQ

/// Replays recorded match frames through the app's own player pipeline and scores whether each slot
/// keeps following the same Player, with the clothing signature as shipped and with it removed.
///
/// Each frame is one court tick. Its cached body poses go through
/// `VisionCourtPlayerDetector.detections(from:in:sourceSize:)`, which samples each Player's clothing
/// from the frame, and then through `CourtPlayerTracker`. Only the body-pose request itself is not
/// replayed: the iOS Simulator cannot run it, so `training/identity/cache_poses.swift` runs it on a
/// Mac. The court comes from the clip's hand-measured `cal.json`, not from Court Lock, so the result
/// depends on the tracker alone. The second run strips `appearance` from the same detections.
///
/// Skipped unless `RALLYIQ_IDENTITY_CLIPS` names a directory of clips; pass it with the
/// `TEST_RUNNER_` prefix. `training/identity/README.md` describes the clips, the labels and the
/// scoring. The test prints one `IDENTITY-REPLAY` line per clip and setting, and writes every tick's
/// detections and slots to a JSON report in `RALLYIQ_IDENTITY_REPLAY_OUT`, else the test's temporary
/// directory.
final class PlayerIdentityReplayTests: XCTestCase {
    private enum Setting: String, CaseIterable, Encodable {
        case appearance = "appearance-on"
        case positionOnly = "appearance-off"
    }

    func testPlayerIdentityOnRecordedClips() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let rootPath = environment["RALLYIQ_IDENTITY_CLIPS"], !rootPath.isEmpty else {
            throw XCTSkip("Set RALLYIQ_IDENTITY_CLIPS to a directory of labeled match clips to run the replay.")
        }
        let tickSeconds = LiveVisionEngine.courtDetectionInterval(for: ThermalCadence(tier: .nominal))
        let clips = try IdentityClip.load(root: URL(fileURLWithPath: rootPath))
        XCTAssertFalse(clips.isEmpty, "No clips with a cal.json under \(rootPath)")

        var outputs: [ClipOutput] = []
        var totals: [Setting: IdentityScore] = [:]
        for clip in clips {
            let output = try await replay(clip, tickSeconds: tickSeconds)
            print(String(format: "IDENTITY-REPLAY %@ clothing distance median=%.2f over %d ticks",
                         clip.name, output.clothingDistanceMedian ?? -1, output.clothingDistances.count))
            for setting in Setting.allCases {
                let score = try XCTUnwrap(output.scores[setting.rawValue])
                let swapFrames = score.swapFrameIndices.map { clip.frames[$0].deletingPathExtension().lastPathComponent }
                print("IDENTITY-REPLAY " + Self.line(clip.name, setting, score, swapFrames: swapFrames))
                totals[setting] = totals[setting].map { $0 + score } ?? score
            }
            outputs.append(output)
        }
        for setting in Setting.allCases {
            if let total = totals[setting] { print("IDENTITY-REPLAY " + Self.line("TOTAL", setting, total, swapFrames: [])) }
        }

        let outputDirectory = environment["RALLYIQ_IDENTITY_REPLAY_OUT"].flatMap { $0.isEmpty ? nil : URL(fileURLWithPath: $0) }
            ?? FileManager.default.temporaryDirectory
        let outputURL = outputDirectory.appendingPathComponent("identity-replay-\(URL(fileURLWithPath: rootPath).lastPathComponent).json")
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(outputs).write(to: outputURL)
        print("IDENTITY-REPLAY report: \(outputURL.path)")
    }

    private func replay(_ clip: IdentityClip, tickSeconds: TimeInterval) async throws -> ClipOutput {
        let fit = try XCTUnwrap(CourtHomographySolver.fit(landmarksPx: clip.landmarksPx), "\(clip.name) cal.json")
        var trackers = Dictionary(uniqueKeysWithValues: Setting.allCases.map { ($0, CourtPlayerTracker()) })
        var ticks: [Setting: [IdentityReplayTick]] = [:]
        var tickOutputs: [TickOutput] = []
        var clothingDistances: [Double] = []

        for (index, url) in clip.frames.enumerated() {
            let buffer = try ReplayFrames.cameraPixelBuffer(contentsOf: url, colour: .rec709)
            let frame = CameraFrame(pixelBuffer: buffer, time: Double(index) * tickSeconds, orientation: .up)
            let sourceSize = CGSize(width: CVPixelBufferGetWidth(buffer), height: CVPixelBufferGetHeight(buffer))
            let poses = try XCTUnwrap(clip.poses[url.lastPathComponent], "\(clip.name) has no poses for \(url.lastPathComponent)")
            let detections = VisionCourtPlayerDetector.detections(from: poses, in: frame, sourceSize: sourceSize)
            if let distance = Self.clothingDistance(detections, homography: fit.homography) {
                clothingDistances.append(distance)
            }
            var tickOutput = TickOutput(
                frame: url.lastPathComponent,
                detections: detections.map { DetectionOutput($0, homography: fit.homography) },
                slots: [:],
                identityUncertain: [:]
            )
            for setting in Setting.allCases {
                let fed = setting == .appearance ? detections : detections.map { detection in
                    var stripped = detection
                    stripped.appearance = nil
                    return stripped
                }
                let snapshot = trackers[setting]!.update(
                    detections: fed,
                    time: frame.time,
                    homography: fit.homography,
                    calibrationQuality: fit.quality
                )
                let slots = Dictionary(uniqueKeysWithValues: snapshot.players.map { ($0.slot, $0.courtPositionM) })
                ticks[setting, default: []].append(IdentityReplayTick(
                    index: index,
                    slots: slots,
                    coasting: Set(snapshot.players.filter(\.isCoasting).map(\.slot)),
                    identityUncertain: snapshot.diagnostics.identityUncertain
                ))
                tickOutput.slots[setting.rawValue] = Dictionary(uniqueKeysWithValues: snapshot.players.map {
                    ($0.slot.rawValue, [$0.courtPositionM.x, $0.courtPositionM.y, $0.isCoasting ? 1 : 0])
                })
                tickOutput.identityUncertain[setting.rawValue] = snapshot.diagnostics.identityUncertain
            }
            tickOutputs.append(tickOutput)
        }

        let labels = clip.labels.mapValues { players in
            players.filter { !$0.uncertain }.map {
                IdentityLabel(identity: $0.id, positionM: fit.homography.courtMeters(forPixel: CourtPoint(x: $0.feet[0], y: $0.feet[1])))
            }
        }
        let indexedLabels = Dictionary(uniqueKeysWithValues: clip.frames.enumerated().compactMap { index, url in
            labels[url.lastPathComponent].map { (index, $0) }
        })
        var scores: [String: IdentityScore] = [:]
        for setting in Setting.allCases {
            scores[setting.rawValue] = PlayerIdentityScorer.score(
                ticks: ticks[setting] ?? [],
                labels: indexedLabels,
                tickSeconds: tickSeconds
            )
        }
        return ClipOutput(
            clip: clip.name,
            tickSeconds: tickSeconds,
            scores: scores,
            clothingDistances: clothingDistances,
            ticks: tickOutputs
        )
    }

    /// How differently the two Players are dressed on this tick, as the tracker measures it: the
    /// distance between their signatures when both are sampled and they stand well apart, so neither
    /// crop holds the other's clothes. The tracker gives appearance no weight below
    /// `minimumSeparation` (0.25) and full weight from `fullSeparation` (0.5).
    private static func clothingDistance(_ detections: [CourtPlayerDetection], homography: CourtHomography) -> Double? {
        guard detections.count == 2,
              let first = detections[0].appearance, let second = detections[1].appearance,
              simd_distance(homography.courtMeters(forPixel: detections[0].footpoint),
                            homography.courtMeters(forPixel: detections[1].footpoint)) > 1.5 else { return nil }
        return first.distance(to: second)
    }

    private static func line(_ name: String, _ setting: Setting, _ score: IdentityScore, swapFrames: [String]) -> String {
        String(
            format: "%@ %@ minutes=%.2f labeled=%d swaps=%d (%.2f/min, %d flagged) missing=%d uncertain=%d%@",
            name, setting.rawValue, score.minutes, score.labeledFrames, score.swaps, score.swapsPerMinute,
            score.flaggedSwaps, score.missingFrames, score.uncertainTicks,
            swapFrames.isEmpty ? "" : " swaps at " + swapFrames.joined(separator: " ")
        )
    }
}

/// One clip on disk: consecutive frames one court tick apart, its court landmarks and its labels.
private struct IdentityClip {
    struct Player: Decodable {
        var id: LabeledIdentity
        var feet: [Double]
        var uncertain = false

        private enum CodingKeys: String, CodingKey { case id, feet, uncertain }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            id = try container.decode(LabeledIdentity.self, forKey: .id)
            feet = try container.decode([Double].self, forKey: .feet)
            uncertain = try container.decodeIfPresent(Bool.self, forKey: .uncertain) ?? false
        }
    }

    private struct LabelsFile: Decodable {
        var frames: [String: [Player]]
    }

    var name: String
    var frames: [URL]
    var landmarksPx: [CalibrationLandmark: CourtPoint]
    /// Frame file name to the body poses Vision found on it.
    var poses: [String: [CourtPlayerPose]]
    /// Frame file name to the Players visible on it.
    var labels: [String: [Player]]

    static func load(root: URL) throws -> [IdentityClip] {
        let directories = try FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: nil)
            .filter { FileManager.default.fileExists(atPath: $0.appendingPathComponent("cal.json").path) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
        return try directories.map { entry in
            // A clip may be a symbolic link, so one root can pick clips from several places.
            let directory = entry.resolvingSymlinksInPath()
            let frames = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
                .filter { $0.pathExtension.lowercased() == "jpg" }
                .sorted { $0.lastPathComponent < $1.lastPathComponent }
            let labelsURL = directory.appendingPathComponent("labels.json")
            let labels = FileManager.default.fileExists(atPath: labelsURL.path)
                ? try JSONDecoder().decode(LabelsFile.self, from: Data(contentsOf: labelsURL)).frames
                : [:]
            let cachedPoses = try JSONDecoder().decode(
                [String: [[String: JointPoint]]].self,
                from: Data(contentsOf: directory.appendingPathComponent("poses.json"))
            )
            let poses = cachedPoses.mapValues { frame in
                frame.map { joints in
                    CourtPlayerPose(joints: Dictionary(uniqueKeysWithValues: joints.compactMap { name, point in
                        SwingBodyJoint(rawValue: name).map { ($0, point) }
                    }))
                }
            }
            return IdentityClip(
                name: entry.lastPathComponent,
                frames: frames,
                landmarksPx: try ReplayFrames.landmarks(inCalibrationAt: directory.appendingPathComponent("cal.json")),
                poses: poses,
                labels: labels
            )
        }
    }
}

private struct ClipOutput: Encodable {
    var clip: String
    var tickSeconds: Double
    var scores: [String: IdentityScore]
    var clothingDistances: [Double]
    var ticks: [TickOutput]

    var clothingDistanceMedian: Double? {
        let sorted = clothingDistances.sorted()
        return sorted.isEmpty ? nil : sorted[sorted.count / 2]
    }
}

private struct TickOutput: Encodable {
    var frame: String
    var detections: [DetectionOutput]
    /// Setting → slot → `[x, y, coasting]` in court metres.
    var slots: [String: [String: [Double]]]
    var identityUncertain: [String: Bool]
}

private struct DetectionOutput: Encodable {
    var feetPx: [Double]
    var courtM: [Double]
    var confidence: Double
    var hasAppearance: Bool

    init(_ detection: CourtPlayerDetection, homography: CourtHomography) {
        let court = homography.courtMeters(forPixel: detection.footpoint)
        feetPx = [detection.footpoint.x, detection.footpoint.y]
        courtM = [court.x, court.y]
        confidence = detection.confidence
        hasAppearance = detection.appearance != nil
    }
}
