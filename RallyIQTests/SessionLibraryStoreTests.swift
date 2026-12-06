import XCTest
@testable import RallyIQ

@MainActor
final class SessionLibraryStoreTests: XCTestCase {
    func testSaveCapturedVideoPersistsSessionAndRefreshesLibraryState() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "capture.mov")
        try Data("recorded movie bytes".utf8).write(to: sourceURL)
        let repository = LocalSessionRepository(rootDirectory: rootURL)
        let store = SessionLibraryStore(repository: repository)
        let draft = makeCompleteCalibrationDraft()

        let session = store.saveCapturedVideo(from: sourceURL, calibrationDraft: draft)

        let saved = try XCTUnwrap(session)
        XCTAssertEqual(saved.status, .calibrated)
        XCTAssertEqual(saved.calibrationDraft, draft)
        XCTAssertEqual(store.sessions.map(\.id), [saved.id])
        XCTAssertEqual(try Data(contentsOf: repository.videoURL(for: saved)), Data("recorded movie bytes".utf8))
        XCTAssertNil(store.errorMessage)
    }

    func testSaveCapturedVideoPersistsCourtReviewWhenPresent() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "capture.mov")
        try Data("recorded".utf8).write(to: sourceURL)
        let store = SessionLibraryStore(repository: LocalSessionRepository(rootDirectory: rootURL))
        let report = CourtReviewReport(
            recordedAt: Date(timeIntervalSince1970: 0), durationSeconds: 20, players: [],
            cues: [CourtReviewCue(videoTimeSeconds: 1, spokenText: "cue",
                                  conceptID: nil, focusArea: nil, isReinforcing: nil)])

        let saved = try XCTUnwrap(store.saveCapturedVideo(
            from: sourceURL, calibrationDraft: CalibrationDraft(), courtReview: report))
        XCTAssertNotNil(saved.courtReviewFilename)
        XCTAssertEqual(store.courtReview(for: saved), report)
    }

    func testSaveCapturedVideoWithoutCourtReviewLeavesItNil() throws {
        let rootURL = makeTemporaryDirectory()
        let sourceURL = rootURL.appending(path: "capture.mov")
        try Data("recorded".utf8).write(to: sourceURL)
        let store = SessionLibraryStore(repository: LocalSessionRepository(rootDirectory: rootURL))
        let saved = try XCTUnwrap(store.saveCapturedVideo(
            from: sourceURL, calibrationDraft: CalibrationDraft(), courtReview: nil))
        XCTAssertNil(saved.courtReviewFilename)
    }

    func testCourtReviewTeaserSummarizesReport() {
        let report = CourtReviewReport(
            recordedAt: Date(timeIntervalSince1970: 0), durationSeconds: 47,
            players: [CourtReviewPlayer(slot: .player1, displayName: "You", distanceM: 12.34,
                                        tControlShare: 0.41, averageReturnToTSeconds: 1.2, returnToTCount: 3)],
            cues: [CourtReviewCue(videoTimeSeconds: 1, spokenText: "a", conceptID: nil, focusArea: nil, isReinforcing: nil),
                   CourtReviewCue(videoTimeSeconds: 2, spokenText: "b", conceptID: nil, focusArea: nil, isReinforcing: nil)])
        XCTAssertEqual(report.teaser, "0:47 · 12.3m · T 41% · 2 cues")
    }
}
