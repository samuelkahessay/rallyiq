import XCTest
@testable import RallyIQ

@MainActor
final class SwingStudioStoreTests: XCTestCase {
    func testSaveSessionPersistsAndRefreshesLibrary() throws {
        let root = makeTemporaryDirectory()
        let store = SwingStudioStore(repository: SwingStudioRepository(rootDirectory: root))
        let videoURL = root.appending(path: "capture.mov")
        try Data("video".utf8).write(to: videoURL)

        let stored = store.saveSession(
            temporaryVideoURL: videoURL,
            swings: [makeRecord(index: 0)],
            session: makeSession()
        )

        let saved = try XCTUnwrap(stored)
        XCTAssertEqual(store.sessions.map(\.id), [saved.id])
        XCTAssertEqual(store.sessions.first?.swingCount, 1)
        XCTAssertNil(store.errorMessage)
    }

    func testLoadReadsPersistedSessions() throws {
        let root = makeTemporaryDirectory()
        let repository = SwingStudioRepository(rootDirectory: root)
        let videoURL = root.appending(path: "capture.mov")
        try Data("video".utf8).write(to: videoURL)
        let stored = try repository.saveSession(temporaryVideoURL: videoURL, swings: [], session: makeSession())

        let store = SwingStudioStore(repository: repository)
        store.load()

        XCTAssertEqual(store.sessions.map(\.id), [stored.id])
    }

    func testDeleteSessionRemovesFromLibrary() throws {
        let root = makeTemporaryDirectory()
        let store = SwingStudioStore(repository: SwingStudioRepository(rootDirectory: root))
        let videoURL = root.appending(path: "capture.mov")
        try Data("video".utf8).write(to: videoURL)
        let saved = try XCTUnwrap(store.saveSession(temporaryVideoURL: videoURL, swings: [], session: makeSession()))

        store.deleteSession(saved)

        XCTAssertTrue(store.sessions.isEmpty)
        XCTAssertNil(store.errorMessage)
    }

    // MARK: - Helpers

    private func makeSession() -> SwingPracticeSession {
        SwingPracticeSession(
            durationSeconds: 30,
            videoRelativePath: "",
            swingsRelativePath: "",
            swingCount: 0,
            mountPitch: .angledUp,
            handedness: .right
        )
    }

    private func makeRecord(index: Int) -> SwingRecord {
        let metrics = SwingMetrics(
            prepHeight: 0.5, prepEarliness: 0.4, elbowPrepAngle: 120, wristCockAngle: nil,
            shoulderRotationProxy: 30, swingPlaneFlatness: 0.05, pathSmoothness: 0.8,
            followThroughExtension: 1.2, lungeDepth: nil, contactPoint: nil, peakWristSpeed: 6
        )
        let event = SwingEvent(index: index, phaseTimes: [.contact: 1.0], timeRange: 0...2,
                               shotType: .backhand, metrics: metrics)
        return SwingRecord(event: event, poses: [])
    }
}
