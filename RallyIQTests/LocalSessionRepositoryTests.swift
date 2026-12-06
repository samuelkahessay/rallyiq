import XCTest
@testable import RallyIQ

final class LocalSessionRepositoryTests: XCTestCase {
    func testImportVideoCopiesFileAndPersistsManifest() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "source match.mov")
        try Data("fake movie bytes".utf8).write(to: sourceURL)
        let repository = LocalSessionRepository(rootDirectory: rootURL)

        let session = try repository.importVideo(from: sourceURL, importedAt: Date(timeIntervalSince1970: 1_800_000_000))

        XCTAssertEqual(session.originalFilename, "source match.mov")
        XCTAssertEqual(session.status, .needsCalibration)
        XCTAssertEqual(session.createdAt, Date(timeIntervalSince1970: 1_800_000_000))
        XCTAssertEqual(session.videoFileExtension, "mov")
        XCTAssertTrue(FileManager.default.fileExists(atPath: repository.videoURL(for: session).path))
        XCTAssertEqual(try Data(contentsOf: repository.videoURL(for: session)), Data("fake movie bytes".utf8))

        let reloaded = try repository.loadSessions()
        XCTAssertEqual(reloaded, [session])
    }

    func testImportVideoUsesStableSessionOwnedFilenamesForDuplicateNames() throws {
        let rootURL = makeTemporaryDirectory()
        let firstSource = rootURL.appending(path: "match.mov")
        let secondSource = rootURL.appending(path: "nested").appending(path: "match.mov")
        try FileManager.default.createDirectory(at: secondSource.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data("one".utf8).write(to: firstSource)
        try Data("two".utf8).write(to: secondSource)
        let repository = LocalSessionRepository(rootDirectory: rootURL)

        let first = try repository.importVideo(from: firstSource, importedAt: Date(timeIntervalSince1970: 1))
        let second = try repository.importVideo(from: secondSource, importedAt: Date(timeIntervalSince1970: 2))

        XCTAssertNotEqual(first.id, second.id)
        XCTAssertNotEqual(first.videoRelativePath, second.videoRelativePath)
        XCTAssertEqual(try Data(contentsOf: repository.videoURL(for: first)), Data("one".utf8))
        XCTAssertEqual(try Data(contentsOf: repository.videoURL(for: second)), Data("two".utf8))
        XCTAssertEqual(try repository.loadSessions().map(\.id), [second.id, first.id])
    }

    func testLoadSessionsSkipsAnUnreadableStoredSessionInsteadOfFailingTheLibrary() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "match.mov")
        try Data("video".utf8).write(to: sourceURL)
        let repository = LocalSessionRepository(rootDirectory: rootURL)
        let good = try repository.importVideo(from: sourceURL, importedAt: Date(timeIntervalSince1970: 100))

        let manifestURL = rootURL.appending(path: "sessions.json")
        var manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [[String: Any]])
        var broken = try XCTUnwrap(manifest.first)
        broken["id"] = "not-a-uuid"
        manifest.append(broken)
        try JSONSerialization.data(withJSONObject: manifest).write(to: manifestURL)

        XCTAssertEqual(try repository.loadSessions().map(\.id), [good.id])
    }

    func testLoadSessionsKeepsSessionsWithStatusesFromOlderBuildsAsCalibrated() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "match.mov")
        try Data("video".utf8).write(to: sourceURL)
        let repository = LocalSessionRepository(rootDirectory: rootURL)
        let good = try repository.importVideo(from: sourceURL, importedAt: Date(timeIntervalSince1970: 100))

        let manifestURL = rootURL.appending(path: "sessions.json")
        var manifest = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as? [[String: Any]])
        var legacy = try XCTUnwrap(manifest.first)
        let legacyID = UUID()
        legacy["id"] = legacyID.uuidString
        legacy["status"] = "analyzed"
        manifest.append(legacy)
        try JSONSerialization.data(withJSONObject: manifest).write(to: manifestURL)

        let sessions = try repository.loadSessions()
        XCTAssertEqual(Set(sessions.map(\.id)), [good.id, legacyID])
        XCTAssertEqual(sessions.first { $0.id == legacyID }?.status, .calibrated)
    }

    func testSaveCapturedVideoPersistsCompleteDraftAndMarksSessionCalibrated() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "capture.mov")
        try Data("recorded movie bytes".utf8).write(to: sourceURL)
        let repository = LocalSessionRepository(rootDirectory: rootURL)
        let capturedAt = Date(timeIntervalSince1970: 1_800_000_400)
        let draft = makeCompleteCalibrationDraft()

        let session = try repository.saveCapturedVideo(
            from: sourceURL,
            calibrationDraft: draft,
            capturedAt: capturedAt
        )

        XCTAssertEqual(session.originalFilename, "Live court capture.mov")
        XCTAssertEqual(session.status, .calibrated)
        XCTAssertEqual(session.createdAt, capturedAt)
        XCTAssertEqual(session.updatedAt, capturedAt)
        XCTAssertEqual(session.calibrationDraft, draft)
        XCTAssertEqual(session.videoFileExtension, "mov")
        XCTAssertTrue(FileManager.default.fileExists(atPath: repository.videoURL(for: session).path))
        XCTAssertEqual(try Data(contentsOf: repository.videoURL(for: session)), Data("recorded movie bytes".utf8))
        XCTAssertEqual(try repository.loadSessions(), [session])
    }

    func testSaveCapturedVideoPersistsIncompleteDraftAndMarksSessionNeedsCalibration() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "capture.mov")
        try Data("recorded movie bytes".utf8).write(to: sourceURL)
        let repository = LocalSessionRepository(rootDirectory: rootURL)
        var draft = CalibrationDraft(calibrationFrameNumber: 12, calibrationTimestampMs: 400)
        draft.setPoint(CourtPoint(x: 100, y: 200), for: .frontLeft)

        let session = try repository.saveCapturedVideo(
            from: sourceURL,
            calibrationDraft: draft,
            capturedAt: Date(timeIntervalSince1970: 1_800_000_500)
        )

        XCTAssertEqual(session.status, .needsCalibration)
        XCTAssertEqual(session.calibrationDraft, draft)
        XCTAssertEqual(try repository.loadSessions(), [session])
    }

    func testSaveCalibrationDraftPersistsDraftAndMarksCompleteSessionCalibrated() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "match.mov")
        try Data("video".utf8).write(to: sourceURL)
        let repository = LocalSessionRepository(rootDirectory: rootURL)
        let session = try repository.importVideo(from: sourceURL, importedAt: Date(timeIntervalSince1970: 100))
        let savedAt = Date(timeIntervalSince1970: 200)
        var draft = CalibrationDraft(calibrationFrameNumber: 300, calibrationTimestampMs: 10_000)

        draft.player1InitialPx = CourtPoint(x: 420, y: 710)
        draft.player2InitialPx = CourtPoint(x: 760, y: 700)
        for (index, landmark) in CalibrationLandmark.allCases.prefix(8).enumerated() {
            draft.setPoint(CourtPoint(x: Double(index), y: Double(index + 1)), for: landmark)
        }

        let saved = try repository.saveCalibrationDraft(draft, for: session, savedAt: savedAt)

        XCTAssertEqual(saved.status, .calibrated)
        XCTAssertEqual(saved.updatedAt, savedAt)
        XCTAssertEqual(saved.calibrationDraft, draft)
        XCTAssertEqual(try repository.loadSessions(), [saved])
    }

    func testExportBundleZipsTheRootDirectory() throws {
        let root = FileManager.default.temporaryDirectory
            .appending(path: "export-test-\(UUID().uuidString)", directoryHint: .isDirectory)
        let videos = root.appending(path: "Videos", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: videos, withIntermediateDirectories: true)
        try Data("[]".utf8).write(to: root.appending(path: "sessions.json"))
        // Incompressible bytes: a zip that dropped the Videos/ subtree (or archived an empty
        // handle) would shrink well below this, so the size check below actually proves the
        // video made it into the bundle rather than just sessions.json.
        let videoBytes = Data((0..<65_536).map { _ in UInt8.random(in: 0...255) })
        try videoBytes.write(to: videos.appending(path: "clip.mov"))
        defer { try? FileManager.default.removeItem(at: root) }

        let repository = LocalSessionRepository(rootDirectory: root)
        let bundleURL = try repository.exportBundle()
        defer { try? FileManager.default.removeItem(at: bundleURL) }

        XCTAssertEqual(bundleURL.pathExtension, "zip")
        XCTAssertTrue(
            bundleURL.lastPathComponent.hasPrefix("RallyIQ-export-"),
            "export bundle should carry the stable RallyIQ-export- filename prefix"
        )
        let size = try FileManager.default.attributesOfItem(atPath: bundleURL.path)[.size] as? Int ?? 0
        XCTAssertGreaterThan(size, 60_000)
    }

    func testCourtReviewReportCodableRoundTrip() throws {
        let report = CourtReviewReport(
            recordedAt: Date(timeIntervalSince1970: 100),
            durationSeconds: 47,
            players: [
                CourtReviewPlayer(slot: .player1, displayName: "You", distanceM: 12.3,
                                  tControlShare: 0.41, averageReturnToTSeconds: 1.2, returnToTCount: 3)
            ],
            cues: [
                CourtReviewCue(videoTimeSeconds: 4.5, spokenText: "Recover to the T quicker after your shot.",
                               conceptID: "return_to_t", focusArea: "movement", isReinforcing: false)
            ]
        )
        let data = try JSONEncoder().encode(report)
        let decoded = try JSONDecoder().decode(CourtReviewReport.self, from: data)
        XCTAssertEqual(decoded, report)
    }

    func testCourtReviewMakeReturnsNilWhenEmpty() {
        XCTAssertNil(CourtReviewReport.make(
            recordedAt: Date(timeIntervalSince1970: 0), durationSeconds: 10,
            mobility: CourtMobilitySnapshot(), cues: [],
            player1DisplayName: "Player 1", player2DisplayName: "Player 2"
        ))
    }

    func testCourtReviewMakeMapsMobilityAndNames() throws {
        let mobility = CourtMobilitySnapshot(players: [
            CourtPlayerMobility(slot: .player1, distanceM: 12.3, observedTimeSeconds: 60,
                                tControlSeconds: 24, tControlShare: 0.4, latestReturnToTSeconds: 1.1,
                                averageReturnToTSeconds: 1.2, returnToTCount: 3, validSampleCount: 30)
        ])
        let report = try XCTUnwrap(CourtReviewReport.make(
            recordedAt: Date(timeIntervalSince1970: 0), durationSeconds: 60,
            mobility: mobility, cues: [],
            player1DisplayName: "You", player2DisplayName: "Opponent"
        ))
        XCTAssertEqual(report.players.count, 1)
        XCTAssertEqual(report.players[0].slot, .player1)
        XCTAssertEqual(report.players[0].displayName, "You")
        XCTAssertEqual(report.players[0].distanceM, 12.3)
        XCTAssertEqual(report.players[0].returnToTCount, 3)
    }

    func testSaveAndLoadCourtReviewRoundTrips() throws {
        let root = makeTemporaryDirectory()
        let source = root.appending(path: "src.mov")
        try Data("video".utf8).write(to: source)
        let repository = LocalSessionRepository(rootDirectory: root)
        let session = try repository.saveCapturedVideo(from: source, calibrationDraft: CalibrationDraft())
        let report = CourtReviewReport(
            recordedAt: Date(timeIntervalSince1970: 0), durationSeconds: 30, players: [],
            cues: [CourtReviewCue(videoTimeSeconds: 2, spokenText: "cue",
                                  conceptID: nil, focusArea: nil, isReinforcing: nil)])

        let updated = try repository.saveCourtReview(report, for: session)
        XCTAssertNotNil(updated.courtReviewFilename)
        XCTAssertEqual(try repository.courtReview(for: updated), report)
        XCTAssertEqual(try repository.loadSessions().first?.courtReviewFilename, updated.courtReviewFilename)
    }

    func testCourtReviewNilWhenNoneSaved() throws {
        let root = makeTemporaryDirectory()
        let source = root.appending(path: "src.mov")
        try Data("video".utf8).write(to: source)
        let repository = LocalSessionRepository(rootDirectory: root)
        let session = try repository.saveCapturedVideo(from: source, calibrationDraft: CalibrationDraft())
        XCTAssertNil(try repository.courtReview(for: session))
    }

    func testCourtReviewVideoTimeIsRecordRelativeAndClamped() {
        XCTAssertEqual(LiveVisionEngine.courtReviewVideoTime(frameTime: 12.5, recordStart: 8.0), 4.5, accuracy: 0.0001)
        XCTAssertEqual(LiveVisionEngine.courtReviewVideoTime(frameTime: 3.0, recordStart: 8.0), 0.0, accuracy: 0.0001)
    }
}
