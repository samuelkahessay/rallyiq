import Foundation

enum RallySessionStatus: String, Codable, CaseIterable, Hashable {
    case needsCalibration
    case calibrated

    /// Builds before the on-device rewrite also stored upload and analysis statuses, which all
    /// came after calibration. Reading them as `calibrated` keeps those recordings in the library.
    init(from decoder: Decoder) throws {
        let raw = try decoder.singleValueContainer().decode(String.self)
        self = raw == Self.needsCalibration.rawValue ? .needsCalibration : .calibrated
    }

    var displayName: String {
        switch self {
        case .needsCalibration:
            return "Needs calibration"
        case .calibrated:
            return "Calibrated"
        }
    }
}

struct RallySession: Identifiable, Codable, Equatable, Hashable {
    var id: UUID
    var originalFilename: String
    var videoRelativePath: String
    var createdAt: Date
    var updatedAt: Date
    var status: RallySessionStatus
    var durationSeconds: Double?
    var calibrationDraft: CalibrationDraft?
    var courtReviewFilename: String? = nil

    var videoFileExtension: String {
        URL(fileURLWithPath: videoRelativePath).pathExtension
    }
}
