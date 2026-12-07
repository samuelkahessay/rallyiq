// Runs Vision's body-pose request on every frame of each replay clip and writes the joints to
// `poses.json` in the clip, for `PlayerIdentityReplayTests`. The iOS Simulator cannot run this
// request, so the test reads the cache instead of calling Vision.
//
// It makes the same request as `VisionCourtPlayerDetector` and converts joints the same way:
// normalised coordinates with the origin at the top left, keyed by `SwingBodyJoint` names.
//
//     swift training/identity/cache_poses.swift <clip directory>...

import Foundation
import ImageIO
import Vision

let jointNames: [String: HumanBodyPoseObservation.JointName] = [
    "nose": .nose, "neck": .neck,
    "leftShoulder": .leftShoulder, "rightShoulder": .rightShoulder,
    "leftElbow": .leftElbow, "rightElbow": .rightElbow,
    "leftWrist": .leftWrist, "rightWrist": .rightWrist,
    "leftHip": .leftHip, "rightHip": .rightHip,
    "leftKnee": .leftKnee, "rightKnee": .rightKnee,
    "leftAnkle": .leftAnkle, "rightAnkle": .rightAnkle,
    "root": .root
]

struct Joint: Encodable {
    var x: Double
    var y: Double
    var confidence: Double
}

func poses(in url: URL) async throws -> [[String: Joint]] {
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: url.path])
    }
    let observations = try await DetectHumanBodyPoseRequest().perform(on: image, orientation: .up)
    return observations.compactMap { observation in
        var joints: [String: Joint] = [:]
        for (name, jointName) in jointNames {
            if let joint = observation.joint(for: jointName) {
                joints[name] = Joint(x: Double(joint.location.x), y: 1 - Double(joint.location.y), confidence: Double(joint.confidence))
            }
        }
        return joints.isEmpty ? nil : joints
    }
}

let encoder = JSONEncoder()
encoder.outputFormatting = [.sortedKeys]
for path in CommandLine.arguments.dropFirst() {
    let directory = URL(fileURLWithPath: path)
    let frames = try FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: nil)
        .filter { $0.pathExtension.lowercased() == "jpg" }
        .sorted { $0.lastPathComponent < $1.lastPathComponent }
    var cache: [String: [[String: Joint]]] = [:]
    for frame in frames {
        cache[frame.lastPathComponent] = try await poses(in: frame)
    }
    try encoder.encode(cache).write(to: directory.appendingPathComponent("poses.json"))
    print("\(directory.lastPathComponent): \(frames.count) frames, \(cache.values.map(\.count).reduce(0, +)) poses")
}
