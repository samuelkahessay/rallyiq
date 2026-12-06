import SyncKit
@testable import RallyIQ
import XCTest

/// Proves the Task-5 wiring's critical invariant at the store boundary: local user actions on
/// the stores mark the RIGHT `SyncID` pending (and deletions journal a pending DELETION before
/// the repo delete), while lifecycle/reconcile paths mark nothing. These assertions are what
/// stop the two failure modes the plan warns about -- a missed write site (data silently never
/// syncs) and a wrongly-marked apply/lifecycle path (echo loops / LWW poisoning).
///
/// The stores are driven with a recording `SyncMarker` built via its test seam, so no live
/// `CKSyncEngine`/CloudKit is involved (SyncKit itself avoids constructing a real engine in
/// unit tests).
@MainActor
final class StoreSyncMarkingTests: XCTestCase {

    /// Captures every `markPending` / `markPendingDeletion` a store routes through its marker.
    @MainActor
    private final class MarkerSpy {
        private(set) var marked: [SyncID] = []
        private(set) var markedModifiedAt: [SyncID: Date] = [:]
        private(set) var deleted: [SyncID] = []

        func makeMarker() -> SyncMarker {
            SyncMarker(
                markPending: { [weak self] id, date in
                    self?.marked.append(id)
                    self?.markedModifiedAt[id] = date
                },
                markPendingDeletion: { [weak self] id in
                    self?.deleted.append(id)
                }
            )
        }
    }

    // MARK: - SwingStudioStore

    func testSwingStudioSaveMarksSessionPending() throws {
        let spy = MarkerSpy()
        let root = makeTemporaryDirectory()
        let store = SwingStudioStore(
            repository: SwingStudioRepository(rootDirectory: root),
            syncMarker: spy.makeMarker()
        )
        let videoURL = root.appending(path: "capture.mov")
        try Data("video".utf8).write(to: videoURL)

        let saved = try XCTUnwrap(store.saveSession(
            temporaryVideoURL: videoURL,
            swings: [],
            session: makeSwingSession()
        ))

        XCTAssertEqual(spy.marked, [saved.syncID], "a saved swing session must mark exactly its own syncID pending")
        XCTAssertEqual(saved.syncID.recordType, "SwingSession")
        XCTAssertTrue(spy.deleted.isEmpty)
    }

    func testSwingStudioDeleteMarksPendingDeletionAndNotASave() throws {
        let spy = MarkerSpy()
        let root = makeTemporaryDirectory()
        let store = SwingStudioStore(
            repository: SwingStudioRepository(rootDirectory: root),
            syncMarker: spy.makeMarker()
        )
        let videoURL = root.appending(path: "capture.mov")
        try Data("video".utf8).write(to: videoURL)
        let saved = try XCTUnwrap(store.saveSession(temporaryVideoURL: videoURL, swings: [], session: makeSwingSession()))

        store.deleteSession(saved)

        XCTAssertTrue(store.sessions.isEmpty, "delete must actually remove the session")
        XCTAssertEqual(spy.deleted, [saved.syncID], "delete must journal a pending DELETION for the session's syncID")
        // The save produced exactly one mark; the delete must not add another save mark.
        XCTAssertEqual(spy.marked, [saved.syncID])
    }

    // MARK: - SessionLibraryStore

    /// The Important-finding fix: `importVideo` is a user-create site (driven by
    /// `SessionTabView`'s `.fileImporter`) and must mark its newly-created session pending
    /// exactly like `saveCapturedVideo` does, so an imported session syncs at import time rather
    /// than waiting for the user to calibrate.
    func testSessionImportVideoMarksImportedSessionPending() throws {
        let spy = MarkerSpy()
        let root = makeTemporaryDirectory()
        let sourceURL = root.appending(path: "imported-match.mov")
        try Data("video".utf8).write(to: sourceURL)
        let store = SessionLibraryStore(
            repository: LocalSessionRepository(rootDirectory: root),
            syncMarker: spy.makeMarker()
        )

        store.importVideo(from: sourceURL)

        let imported = try XCTUnwrap(store.sessions.first)
        XCTAssertEqual(spy.marked, [imported.syncID], "an imported session must mark exactly its own syncID pending")
        XCTAssertEqual(imported.syncID.recordType, "RallySession")
        XCTAssertTrue(spy.deleted.isEmpty)
    }

    // MARK: - Helpers

    private func makeSwingSession() -> SwingPracticeSession {
        SwingPracticeSession(
            durationSeconds: 30,
            videoRelativePath: "",
            swingsRelativePath: "",
            swingCount: 0,
            mountPitch: .angledUp,
            handedness: .right
        )
    }
}
