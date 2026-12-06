import Foundation

enum CalibrationQuality: String, Codable, CaseIterable, Hashable {
    case full
    case degraded
    case insufficient

    var displayName: String {
        switch self {
        case .full:
            return "Full"
        case .degraded:
            return "Reduced"
        case .insufficient:
            return "Setup guidance"
        }
    }
}

/// Which of the two tracked slots is You (the player who owns the phone).
enum UserPlayerID: String, Codable, CaseIterable, Identifiable, Hashable {
    case player1 = "player_1"
    case player2 = "player_2"

    var id: String { rawValue }
}

enum CalibrationLandmark: String, Codable, CaseIterable, Identifiable, Hashable {
    case frontLeft = "front_left"
    case frontRight = "front_right"
    case serviceCenterRear = "service_center_rear"
    case serviceLeftRear = "service_left_rear"
    case serviceRightRear = "service_right_rear"
    case shortLeftOuter = "short_left_outer"
    case shortLeftWall = "short_left_wall"
    case shortRightOuter = "short_right_outer"
    case shortRightWall = "short_right_wall"
    case tPoint = "t_point"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .frontLeft:
            return "Front left"
        case .frontRight:
            return "Front right"
        case .serviceCenterRear:
            return "Service center rear"
        case .serviceLeftRear:
            return "Service left rear"
        case .serviceRightRear:
            return "Service right rear"
        case .shortLeftOuter:
            return "Short left outer"
        case .shortLeftWall:
            return "Short left wall"
        case .shortRightOuter:
            return "Short right outer"
        case .shortRightWall:
            return "Short right wall"
        case .tPoint:
            return "T point"
        }
    }
}

enum CalibrationSource: String, Codable, Hashable {
    case manualTap = "manual_tap"
    case arAnchored = "ar_anchored"
    /// Landmarks projected from the on-device auto-calibration fit. It tells
    /// `export_calibrations.py` these are model-predicted, not human labels.
    case autoDetected = "auto_detected"
}

struct CalibrationDraft: Codable, Equatable, Hashable {
    static let minimumVisibleLandmarks = CalibrationData.minimumVisibleLandmarks
    static let maximumSkippedLandmarks = CalibrationData.maximumSkippedLandmarks
    static let maximumReprojectionErrorPx = CalibrationData.maximumReprojectionErrorPx

    var landmarksPx: [String: CourtPoint?]
    var player1InitialPx: CourtPoint?
    var player2InitialPx: CourtPoint?
    var calibrationFrameNumber: Int
    var calibrationTimestampMs: Int
    var player1DisplayName: String
    var player2DisplayName: String
    var userPlayerID: UserPlayerID
    var calibrationSource: CalibrationSource

    enum CodingKeys: String, CodingKey {
        case landmarksPx
        case player1InitialPx
        case player2InitialPx
        case calibrationFrameNumber
        case calibrationTimestampMs
        case player1DisplayName
        case player2DisplayName
        case userPlayerID
        case calibrationSource
    }

    init(
        landmarksPx: [String: CourtPoint?] = CalibrationDraft.emptyLandmarks(),
        player1InitialPx: CourtPoint? = nil,
        player2InitialPx: CourtPoint? = nil,
        calibrationFrameNumber: Int = 0,
        calibrationTimestampMs: Int = 0,
        player1DisplayName: String = "Player 1",
        player2DisplayName: String = "Player 2",
        userPlayerID: UserPlayerID = .player1,
        calibrationSource: CalibrationSource = .manualTap
    ) {
        self.landmarksPx = CalibrationDraft.normalizedLandmarks(from: landmarksPx)
        self.player1InitialPx = player1InitialPx
        self.player2InitialPx = player2InitialPx
        self.calibrationFrameNumber = calibrationFrameNumber
        self.calibrationTimestampMs = calibrationTimestampMs
        self.player1DisplayName = player1DisplayName
        self.player2DisplayName = player2DisplayName
        self.userPlayerID = userPlayerID
        self.calibrationSource = calibrationSource
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.init(
            landmarksPx: try container.decodeIfPresent([String: CourtPoint?].self, forKey: .landmarksPx) ?? Self.emptyLandmarks(),
            player1InitialPx: try container.decodeIfPresent(CourtPoint.self, forKey: .player1InitialPx),
            player2InitialPx: try container.decodeIfPresent(CourtPoint.self, forKey: .player2InitialPx),
            calibrationFrameNumber: try container.decodeIfPresent(Int.self, forKey: .calibrationFrameNumber) ?? 0,
            calibrationTimestampMs: try container.decodeIfPresent(Int.self, forKey: .calibrationTimestampMs) ?? 0,
            player1DisplayName: try container.decodeIfPresent(String.self, forKey: .player1DisplayName) ?? "Player 1",
            player2DisplayName: try container.decodeIfPresent(String.self, forKey: .player2DisplayName) ?? "Player 2",
            userPlayerID: try container.decodeIfPresent(UserPlayerID.self, forKey: .userPlayerID) ?? .player1,
            calibrationSource: try container.decodeIfPresent(CalibrationSource.self, forKey: .calibrationSource) ?? .manualTap
        )
    }

    var normalizedLandmarksPx: [String: CourtPoint?] {
        CalibrationDraft.normalizedLandmarks(from: landmarksPx)
    }

    var visibleLandmarkCount: Int {
        normalizedLandmarksPx.values.reduce(0) { count, point in
            point == nil ? count : count + 1
        }
    }

    var skippedLandmarkCount: Int {
        CalibrationLandmark.allCases.count - visibleLandmarkCount
    }

    var hasPlayerPoints: Bool {
        player1InitialPx != nil && player2InitialPx != nil
    }

    var isReadyForFit: Bool {
        visibleLandmarkCount >= Self.minimumVisibleLandmarks &&
            skippedLandmarkCount <= Self.maximumSkippedLandmarks &&
            hasPlayerPoints
    }

    var calibrationQuality: CalibrationQuality {
        if visibleLandmarkCount >= Self.minimumVisibleLandmarks {
            return .full
        }
        if visibleLandmarkCount >= CalibrationData.minimumDegradedVisibleLandmarks {
            return .degraded
        }
        return .insufficient
    }

    func point(for landmark: CalibrationLandmark) -> CourtPoint? {
        normalizedLandmarksPx[landmark.rawValue] ?? nil
    }

    mutating func setPoint(_ point: CourtPoint, for landmark: CalibrationLandmark) {
        landmarksPx[landmark.rawValue] = point
    }

    mutating func skipLandmark(_ landmark: CalibrationLandmark) {
        landmarksPx[landmark.rawValue] = nil
    }

    /// Fills unset landmarks by projecting the auto-calibration fit's inliers through its
    /// homography. Manually placed points win; seeding any point tags the draft
    /// `.autoDetected` so downstream consumers know these came from the model.
    mutating func seedAutoDetectedLandmarks(from fit: CourtCalibrationFit) {
        var didSeed = false
        for landmark in fit.inliers where point(for: landmark) == nil {
            guard let meters = SquashCourtGeometry.courtMeters(for: landmark) else { continue }
            let pixel = fit.homography.pixel(forCourtMeters: SIMD2(Double(meters.x), Double(meters.y)))
            setPoint(pixel, for: landmark)
            didSeed = true
        }
        if didSeed {
            calibrationSource = .autoDetected
        }
    }

    static func emptyLandmarks() -> [String: CourtPoint?] {
        Dictionary(uniqueKeysWithValues: CalibrationLandmark.allCases.map { ($0.rawValue, nil) })
    }

    private static func normalizedLandmarks(from landmarks: [String: CourtPoint?]) -> [String: CourtPoint?] {
        Dictionary(uniqueKeysWithValues: CalibrationLandmark.allCases.map { landmark in
            (landmark.rawValue, landmarks[landmark.rawValue] ?? nil)
        })
    }
}
