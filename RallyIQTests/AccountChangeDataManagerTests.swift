import XCTest
@testable import RallyIQ

/// Exercises `AccountChangeDataManager`, the filesystem side of the destructive "start fresh
/// from iCloud" resolution in `ContentView`'s `AccountChangeSheet`. Every repo/store is rooted
/// at a fresh temporary directory (via `makeTemporaryDirectory()`, matching
/// `RallyIQSyncStoreTests`'s isolation style) so these tests exercise real files on disk, not
/// mocks -- the whole point of this manager is precise filesystem behavior (what gets archived,
/// what gets deleted, what NEVER gets deleted).
@MainActor
final class AccountChangeDataManagerTests: XCTestCase {

    // MARK: - wipeSyncedStores: deletes synced JSON, preserves videos

    /// The central guarantee this task adds: after the destructive wipe, every synced JSON
    /// record is gone (a session and a Swing Studio session), but BOTH video directories --
    /// `Videos/` (RallySession) and `SwingStudio/Videos/` (SwingPracticeSession) -- still have
    /// their files on disk, orphaned but recoverable, exactly as the plan requires.
    func testWipeSyncedStoresDeletesEverySyncedRecordButLeavesVideoFilesOnDisk() throws {
        let root = makeTemporaryDirectory()

        let sessionRepo = LocalSessionRepository(rootDirectory: root)
        let sessionVideoSource = root.appending(path: "match.mov")
        try Data("match video bytes".utf8).write(to: sessionVideoSource)
        let session = try sessionRepo.importVideo(from: sessionVideoSource, importedAt: Date(timeIntervalSince1970: 1_000))
        let sessionVideoURL = sessionRepo.videoURL(for: session)
        XCTAssertTrue(FileManager.default.fileExists(atPath: sessionVideoURL.path), "precondition: session video exists")

        let swingRepo = SwingStudioRepository(rootDirectory: root)
        let swingVideoSource = root.appending(path: "swing-capture.mov")
        try Data("swing video bytes".utf8).write(to: swingVideoSource)
        let swingSession = SwingPracticeSession(
            durationSeconds: 12, videoRelativePath: "", swingsRelativePath: "",
            swingCount: 0, mountPitch: .level, handedness: .right
        )
        let storedSwingSession = try swingRepo.saveSession(
            temporaryVideoURL: swingVideoSource, swings: [], session: swingSession
        )
        let swingVideoURL = swingRepo.videoURL(for: storedSwingSession)
        XCTAssertTrue(FileManager.default.fileExists(atPath: swingVideoURL.path), "precondition: swing video exists")

        let sidecar = SyncSidecar(rootDirectory: root)
        sidecar.setModifiedAt(.now, for: session.syncID.recordName)
        XCTAssertFalse(sidecar.allRecordNames().isEmpty, "precondition: sidecar has entries")

        // Pass the SAME live `sidecar` instance constructed above (as production code must --
        // see `AccountChangeDataManager.wipeSyncedStores`'s doc comment) rather than letting the
        // manager construct a disposable one: that in-memory object, not just its backing
        // file, must reflect the wipe.
        let manager = AccountChangeDataManager(rootDirectory: root)
        manager.wipeSyncedStores(sidecar: sidecar)

        // Every synced JSON record is gone.
        XCTAssertTrue(try sessionRepo.loadSessions().isEmpty, "sessions manifest should be empty")
        XCTAssertTrue(swingRepo.loadSessions().isEmpty, "swing studio sessions should be empty")

        // The sidecar is cleared outright (not reset-with-fresh-timestamp) so a subsequent
        // fresh fetch isn't shadowed by stale local metadata.
        XCTAssertTrue(sidecar.allRecordNames().isEmpty, "sidecar should have no entries left")

        // The videos -- the entire point of the video-preserving delete methods -- are
        // untouched.
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: sessionVideoURL.path),
            "session video file must survive the wipe (orphaned but recoverable)"
        )
        XCTAssertEqual(try Data(contentsOf: sessionVideoURL), Data("match video bytes".utf8))
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: swingVideoURL.path),
            "swing studio video file must survive the wipe (orphaned but recoverable)"
        )
        XCTAssertEqual(try Data(contentsOf: swingVideoURL), Data("swing video bytes".utf8))
    }

    /// An empty local store (nothing ever synced) must not throw or misbehave -- every delete
    /// call below hits an absent manifest, which every repo already treats as a tolerant no-op.
    func testWipeSyncedStoresOnEmptyStoreDoesNotThrow() {
        let root = makeTemporaryDirectory()
        let manager = AccountChangeDataManager(rootDirectory: root)
        manager.wipeSyncedStores()
        // No assertion beyond "didn't crash" -- this exercises the guard-empty-manifest paths.
    }

    // MARK: - archiveLocalData: copies the tree, excluding Videos/ and SwingStudio/Videos/

    /// The archive step's exclusion contract: it copies the manifest and court review
    /// trees in full, but the two video directories are never copied at all -- archiving is
    /// meant to be a cheap, small-JSON-only safety net, not a duplicate of the (potentially
    /// large) video library.
    func testArchiveLocalDataCopiesTreeExcludingVideoDirectories() throws {
        let root = makeTemporaryDirectory()

        let sessionRepo = LocalSessionRepository(rootDirectory: root)
        let sessionVideoSource = root.appending(path: "match.mov")
        try Data("match video bytes".utf8).write(to: sessionVideoSource)
        let session = try sessionRepo.importVideo(from: sessionVideoSource, importedAt: Date(timeIntervalSince1970: 1_000))

        _ = try sessionRepo.saveCourtReview(
            CourtReviewReport(recordedAt: Date(timeIntervalSince1970: 1_000), durationSeconds: 30, players: [], cues: []),
            for: session
        )

        let swingRepo = SwingStudioRepository(rootDirectory: root)
        let swingVideoSource = root.appending(path: "swing-capture.mov")
        try Data("swing video bytes".utf8).write(to: swingVideoSource)
        _ = try swingRepo.saveSession(
            temporaryVideoURL: swingVideoSource,
            swings: [],
            session: SwingPracticeSession(
                durationSeconds: 12, videoRelativePath: "", swingsRelativePath: "",
                swingCount: 0, mountPitch: .level, handedness: .right
            )
        )

        let manager = AccountChangeDataManager(rootDirectory: root)
        let fixedNow = Date(timeIntervalSince1970: 1_700_000_000)
        XCTAssertTrue(manager.archiveLocalData(now: fixedNow))

        let expectedStamp = ISO8601DateFormatter().string(from: fixedNow)
        let archiveRoot = root.appendingPathComponent("Archive-\(expectedStamp)", isDirectory: true)
        XCTAssertTrue(FileManager.default.fileExists(atPath: archiveRoot.path), "archive directory should exist")

        // Copied: the session manifest and the court review files.
        XCTAssertTrue(FileManager.default.fileExists(atPath: archiveRoot.appendingPathComponent("sessions.json").path))
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: archiveRoot.appendingPathComponent("CourtReviews/\(session.id.uuidString).json").path
            )
        )
        // SwingStudio's own manifest is copied...
        XCTAssertTrue(
            FileManager.default.fileExists(
                atPath: archiveRoot.appendingPathComponent("SwingStudio/swing-sessions.json").path
            )
        )

        // ...but NEITHER video directory is copied into the archive at all.
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: archiveRoot.appendingPathComponent("Videos").path),
            "Videos/ must be excluded from the archive"
        )
        XCTAssertFalse(
            FileManager.default.fileExists(atPath: archiveRoot.appendingPathComponent("SwingStudio/Videos").path),
            "SwingStudio/Videos/ must be excluded from the archive"
        )

        // The real video files are, of course, still on disk at their original (non-archive)
        // location -- archiving never moves or deletes anything from the live tree.
        XCTAssertTrue(FileManager.default.fileExists(atPath: sessionRepo.videoURL(for: session).path))
    }

    /// A brand-new install (nothing under Application Support yet) should still produce an
    /// (empty) archive directory and report success -- there's nothing to fail on.
    func testArchiveLocalDataOnEmptyStoreSucceedsWithEmptyArchive() throws {
        let root = makeTemporaryDirectory()
        let manager = AccountChangeDataManager(rootDirectory: root)
        let fixedNow = Date(timeIntervalSince1970: 1_700_000_000)

        XCTAssertTrue(manager.archiveLocalData(now: fixedNow))

        let expectedStamp = ISO8601DateFormatter().string(from: fixedNow)
        let archiveRoot = root.appendingPathComponent("Archive-\(expectedStamp)", isDirectory: true)
        XCTAssertTrue(FileManager.default.fileExists(atPath: archiveRoot.path))
    }

    /// Archive-then-wipe ordering, end to end: after a successful archive, the wipe still runs
    /// and still preserves video files -- i.e. running both steps back to back (as
    /// `AccountChangeSheet.adoptRemote()` does) behaves the same as each step tested in
    /// isolation above.
    func testArchiveThenWipePreservesVideoFilesAndClearsSyncedRecords() throws {
        let root = makeTemporaryDirectory()
        let sessionRepo = LocalSessionRepository(rootDirectory: root)
        let videoSource = root.appending(path: "match.mov")
        try Data("match video bytes".utf8).write(to: videoSource)
        let session = try sessionRepo.importVideo(from: videoSource, importedAt: Date(timeIntervalSince1970: 1_000))
        let videoURL = sessionRepo.videoURL(for: session)

        let manager = AccountChangeDataManager(rootDirectory: root)
        XCTAssertTrue(manager.archiveLocalData())
        manager.wipeSyncedStores()

        XCTAssertTrue(try sessionRepo.loadSessions().isEmpty)
        XCTAssertTrue(FileManager.default.fileExists(atPath: videoURL.path), "video must survive archive-then-wipe")
    }
}
