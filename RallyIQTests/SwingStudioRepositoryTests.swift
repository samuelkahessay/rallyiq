import XCTest
@testable import RallyIQ

final class SwingStudioRepositoryTests: XCTestCase {
    func testSaveAndLoadRoundTripsSessionVideoAndSwings() throws {
        let root = makeTemporaryDirectory()
        let repository = SwingStudioRepository(rootDirectory: root)
        let videoURL = root.appending(path: "capture.mov")
        try Data("recorded swing video".utf8).write(to: videoURL)

        let session = makeSession()
        let swings = [makeRecord(index: 0), makeRecord(index: 1)]

        let stored = try repository.saveSession(temporaryVideoURL: videoURL, swings: swings, session: session)

        XCTAssertEqual(stored.swingCount, 2)
        XCTAssertEqual(stored.videoRelativePath, "SwingStudio/Videos/\(session.id.uuidString).mov")
        XCTAssertFalse(FileManager.default.fileExists(atPath: videoURL.path), "temp video should be moved in")
        XCTAssertEqual(try Data(contentsOf: repository.videoURL(for: stored)), Data("recorded swing video".utf8))

        let reloaded = repository.loadSessions()
        XCTAssertEqual(reloaded.map(\.id), [stored.id])

        let reloadedSwings = repository.swings(for: stored)
        XCTAssertEqual(reloadedSwings.map(\.event.index), [0, 1])
    }

    func testLoadSessionsReturnsNewestFirst() throws {
        let root = makeTemporaryDirectory()
        let repository = SwingStudioRepository(rootDirectory: root)

        let older = makeSession(createdAt: Date(timeIntervalSince1970: 1_000))
        let newer = makeSession(createdAt: Date(timeIntervalSince1970: 5_000))
        try save(older, in: repository, root: root)
        try save(newer, in: repository, root: root)

        XCTAssertEqual(repository.loadSessions().map(\.id), [newer.id, older.id])
    }

    func testDeleteRemovesSessionAndArtifacts() throws {
        let root = makeTemporaryDirectory()
        let repository = SwingStudioRepository(rootDirectory: root)
        let session = makeSession()
        let stored = try save(session, in: repository, root: root)

        try repository.deleteSession(stored)

        XCTAssertTrue(repository.loadSessions().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: repository.videoURL(for: stored).path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: repository.swingsURL(for: stored).path))
    }

    func testCorruptManifestYieldsEmptyLibrary() throws {
        let root = makeTemporaryDirectory()
        let studio = root.appending(path: "SwingStudio", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: studio, withIntermediateDirectories: true)
        try Data("not json".utf8).write(to: studio.appending(path: "swing-sessions.json"))

        let repository = SwingStudioRepository(rootDirectory: root)
        XCTAssertEqual(repository.loadSessions(), [])
    }

    // MARK: - Helpers

    @discardableResult
    private func save(
        _ session: SwingPracticeSession,
        in repository: SwingStudioRepository,
        root: URL
    ) throws -> SwingPracticeSession {
        let videoURL = root.appending(path: "tmp-\(session.id.uuidString).mov")
        try Data("video".utf8).write(to: videoURL)
        return try repository.saveSession(temporaryVideoURL: videoURL, swings: [makeRecord(index: 0)], session: session)
    }

    private func makeSession(createdAt: Date = Date()) -> SwingPracticeSession {
        SwingPracticeSession(
            createdAt: createdAt,
            durationSeconds: 42,
            videoRelativePath: "",
            swingsRelativePath: "",
            swingCount: 0,
            mountPitch: .level,
            handedness: .right
        )
    }

    private func makeRecord(index: Int) -> SwingRecord {
        let metrics = SwingMetrics(
            prepHeight: 0.5, prepEarliness: 0.4, elbowPrepAngle: 120, wristCockAngle: 60,
            shoulderRotationProxy: 30, swingPlaneFlatness: 0.05, pathSmoothness: 0.8,
            followThroughExtension: 1.2, lungeDepth: 0.2,
            contactPoint: ContactPointEstimate(lateralOffset: 0.3, height: -0.1), peakWristSpeed: 6
        )
        let event = SwingEvent(
            index: index,
            phaseTimes: [.contact: 1.0],
            timeRange: 0...2,
            shotType: .forehand,
            metrics: metrics
        )
        let pose = PoseFrame(time: 1.0, joints: [.rightWrist: JointPoint(x: 0.6, y: 0.5, confidence: 0.9)])
        return SwingRecord(event: event, poses: [pose])
    }
}
