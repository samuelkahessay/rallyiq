import CloudKit
@testable import RallyIQ
import SyncKit
import XCTest

/// Exercises `RallyIQSyncStore`, the bridge between RallyIQ's JSON-file repositories and
/// CloudKit via SyncKit's `SyncStore` protocol. Each owning repo gets its own store rooted
/// at a fresh temporary directory (via `makeStack(root:)`) so cross-instance round-trips
/// (encode from store A, apply into store B) exercise real file boundaries, matching how
/// `SwingStudioRepositoryTests` isolate state.
@MainActor
final class RallyIQSyncStoreTests: XCTestCase {

    private let testZoneID = CKRecordZone.ID(zoneName: "test-zone", ownerName: CKCurrentUserDefaultName)

    // MARK: - Stack

    /// Bundles every collaborator `RallyIQSyncStore` needs, all rooted at `root`.
    private struct Stack {
        var root: URL
        var sessionRepo: LocalSessionRepository
        var swingRepo: SwingStudioRepository
        var sidecar: SyncSidecar
        var syncStore: RallyIQSyncStore
    }

    private func makeStack(root: URL = makeTemporaryDirectory()) -> Stack {
        let sessionRepo = LocalSessionRepository(rootDirectory: root)
        let swingRepo = SwingStudioRepository(rootDirectory: root)
        let sidecar = SyncSidecar(rootDirectory: root)
        let syncStore = RallyIQSyncStore(
            sessionRepo: sessionRepo,
            swingRepo: swingRepo,
            sidecar: sidecar
        )
        return Stack(
            root: root,
            sessionRepo: sessionRepo,
            swingRepo: swingRepo,
            sidecar: sidecar,
            syncStore: syncStore
        )
    }

    // MARK: - RallySession round-trip

    func testRallySessionRoundTripsAcrossTwoStacks() throws {
        let sourceStack = makeStack()
        let destStack = makeStack()

        let videoRelativePath = "Videos/session-video.mov"
        try FileManager.default.createDirectory(
            at: sourceStack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        try Data("source video bytes".utf8).write(to: sourceStack.root.appending(path: videoRelativePath))

        let sessionID = UUID()
        let session = RallySession(
            id: sessionID,
            originalFilename: "session-video.mov",
            videoRelativePath: videoRelativePath,
            createdAt: Date(timeIntervalSince1970: 1_700_000_000),
            updatedAt: Date(timeIntervalSince1970: 1_700_000_100),
            status: .calibrated,
            durationSeconds: 61.5,
            calibrationDraft: makeCompleteCalibrationDraft()
        )
        try seedSession(session, into: sourceStack)

        let syncID = SyncID(recordType: "RallySession", id: sessionID.uuidString)
        let record = try XCTUnwrap(try sourceStack.syncStore.recordToSave(for: syncID, in: testZoneID))

        let result = try destStack.syncStore.applyRemoteRecord(record)
        XCTAssertEqual(result, .applied)

        let appliedSessions = try destStack.sessionRepo.loadSessions()
        let applied = try XCTUnwrap(appliedSessions.first { $0.id == sessionID })

        XCTAssertEqual(applied.originalFilename, "session-video.mov")
        XCTAssertEqual(applied.createdAt, session.createdAt)
        XCTAssertEqual(applied.updatedAt, session.updatedAt)
        XCTAssertEqual(applied.status, .calibrated)
        XCTAssertEqual(applied.durationSeconds, 61.5)
        XCTAssertEqual(applied.calibrationDraft, session.calibrationDraft)
        XCTAssertNil(applied.courtReviewFilename)
    }

    func testRallySessionCourtReviewAssetMaterializes() throws {
        let sourceStack = makeStack()
        let destStack = makeStack()

        let sessionID = UUID()
        try FileManager.default.createDirectory(
            at: sourceStack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        try Data("video".utf8).write(to: sourceStack.root.appending(path: "Videos/\(sessionID.uuidString).mov"))

        let courtReviewRelativePath = "CourtReviews/\(sessionID.uuidString).json"
        try FileManager.default.createDirectory(
            at: sourceStack.root.appending(path: "CourtReviews", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        let courtReviewPayload = Data(#"{"recordedAt":"2023-11-14T22:13:20Z","durationSeconds":30,"players":[],"cues":[]}"#.utf8)
        try courtReviewPayload.write(to: sourceStack.root.appending(path: courtReviewRelativePath))

        let session = RallySession(
            id: sessionID,
            originalFilename: "clip.mov",
            videoRelativePath: "Videos/\(sessionID.uuidString).mov",
            createdAt: Date(timeIntervalSince1970: 1_700_000_000),
            updatedAt: Date(timeIntervalSince1970: 1_700_000_050),
            status: .calibrated,
            durationSeconds: 30,
            calibrationDraft: nil,
            courtReviewFilename: courtReviewRelativePath
        )
        try seedSession(session, into: sourceStack)

        let syncID = SyncID(recordType: "RallySession", id: sessionID.uuidString)
        let record = try XCTUnwrap(try sourceStack.syncStore.recordToSave(for: syncID, in: testZoneID))
        _ = try destStack.syncStore.applyRemoteRecord(record)

        let applied = try XCTUnwrap(try destStack.sessionRepo.loadSessions().first { $0.id == sessionID })
        let appliedCourtReviewFilename = try XCTUnwrap(applied.courtReviewFilename)
        let destURL = destStack.root.appending(path: appliedCourtReviewFilename)
        XCTAssertTrue(FileManager.default.fileExists(atPath: destURL.path))
        XCTAssertEqual(try Data(contentsOf: destURL), courtReviewPayload)
    }

    func testRallySessionEncodeThrowsWhenNamedCourtReviewFileIsMissing() throws {
        let stack = makeStack()
        let sessionID = UUID()
        try FileManager.default.createDirectory(
            at: stack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        try Data("video".utf8).write(to: stack.root.appending(path: "Videos/\(sessionID.uuidString).mov"))

        // courtReviewFilename is set but the backing file was never written -- the missing-file
        // case is a real bug (or a purge race), and per the plan's asset policy this must
        // THROW so the sync journal retries rather than silently uploading a session that
        // claims to have a court review but doesn't.
        let session = RallySession(
            id: sessionID,
            originalFilename: "clip.mov",
            videoRelativePath: "Videos/\(sessionID.uuidString).mov",
            createdAt: Date(),
            updatedAt: Date(),
            status: .calibrated,
            durationSeconds: 10,
            calibrationDraft: nil,
            courtReviewFilename: "CourtReviews/\(sessionID.uuidString).json"
        )
        try seedSession(session, into: stack)

        let syncID = SyncID(recordType: "RallySession", id: sessionID.uuidString)
        XCTAssertThrowsError(try stack.syncStore.recordToSave(for: syncID, in: testZoneID))
    }

    /// If the staged asset's copy fails (e.g. its backing temp/download file was evicted
    /// before this ran), `materializeAssetIfNeeded` must NOT hand back the relative path
    /// anyway -- doing so would leave `courtReviewFilename` pointing at a file that was never
    /// actually written. This constructs a record whose "courtReview" field is a `CKAsset`
    /// pointing at a URL with NO backing file, which makes `AssetStaging.copyAsset` throw
    /// (its `FileManager.copyItem` has nothing to copy from) -- the real-world shape of a
    /// staging failure, not merely a mocked error.
    func testRallySessionCourtReviewAssetCopyFailureLeavesFilenameNilRatherThanClaimingMissingFile() throws {
        let stack = makeStack()
        let sessionID = UUID()

        let recordName = SyncID(recordType: "RallySession", id: sessionID.uuidString).recordName
        let record = CKRecord(recordType: "RallySession", recordID: CKRecord.ID(recordName: recordName, zoneID: testZoneID))
        record["originalFilename"] = "clip.mov"
        record["videoRelativePath"] = "Videos/\(sessionID.uuidString).mov"
        record["createdAt"] = Date() as NSDate
        record["updatedAt"] = Date() as NSDate
        record["status"] = RallySessionStatus.calibrated.rawValue
        record[SyncKeys.modifiedAt] = Date() as NSDate

        // A CKAsset whose fileURL has no file behind it at all -- stagedAssetURL(forKey:)
        // still returns this URL (it only reads the CKAsset's fileURL property), but the
        // subsequent copyAsset attempt has no source to read, so it throws.
        let nonexistentStagedURL = FileManager.default.temporaryDirectory
            .appending(path: "synckit-test-never-written-\(UUID().uuidString).json")
        record["courtReview"] = CKAsset(fileURL: nonexistentStagedURL)

        let result = try stack.syncStore.applyRemoteRecord(record)
        XCTAssertEqual(result, .applied)

        let applied = try XCTUnwrap(try stack.sessionRepo.loadSessions().first { $0.id == sessionID })
        XCTAssertNil(applied.courtReviewFilename, "a failed asset copy must not claim courtReviewFilename for a file that doesn't exist")

        // Confirm no file landed at the would-be destination either.
        let wouldBeDestination = stack.root.appending(path: "CourtReviews/\(sessionID.uuidString).json")
        XCTAssertFalse(FileManager.default.fileExists(atPath: wouldBeDestination.path))
    }

    func testRallySessionDeletionRemovesCourtReviewButNeverVideo() throws {
        let stack = makeStack()
        let sessionID = UUID()
        try FileManager.default.createDirectory(
            at: stack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        let videoURL = stack.root.appending(path: "Videos/\(sessionID.uuidString).mov")
        try Data("precious video".utf8).write(to: videoURL)

        try FileManager.default.createDirectory(
            at: stack.root.appending(path: "CourtReviews", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        let courtReviewURL = stack.root.appending(path: "CourtReviews/\(sessionID.uuidString).json")
        try Data("{}".utf8).write(to: courtReviewURL)

        let session = RallySession(
            id: sessionID,
            originalFilename: "clip.mov",
            videoRelativePath: "Videos/\(sessionID.uuidString).mov",
            createdAt: Date(),
            updatedAt: Date(),
            status: .calibrated,
            durationSeconds: 10,
            calibrationDraft: nil,
            courtReviewFilename: "CourtReviews/\(sessionID.uuidString).json"
        )
        try seedSession(session, into: stack)

        let syncID = SyncID(recordType: "RallySession", id: sessionID.uuidString)
        try stack.syncStore.applyRemoteDeletion(of: syncID)

        XCTAssertTrue(try stack.sessionRepo.loadSessions().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: courtReviewURL.path), "court review asset should be removed")
        XCTAssertTrue(FileManager.default.fileExists(atPath: videoURL.path), "video must NEVER be removed by sync deletion")
    }

    // MARK: - SwingSession stripped-asset

    func testSwingSessionRoundTripsWithSwingCountAndStripsPoses() throws {
        let sourceStack = makeStack()
        let destStack = makeStack()

        let sessionID = UUID()
        let videoURL = sourceStack.root.appending(path: "swing-video-tmp.mov")
        try Data("swing video".utf8).write(to: videoURL)

        let poseBearingSwings = [
            makeSwingRecord(index: 0, includingPoses: true),
            makeSwingRecord(index: 1, includingPoses: true)
        ]
        XCTAssertFalse(poseBearingSwings.allSatisfy { $0.poses.isEmpty }, "fixture must actually carry poses")

        let session = SwingPracticeSession(
            id: sessionID,
            createdAt: Date(timeIntervalSince1970: 1_700_070_000),
            durationSeconds: 45,
            videoRelativePath: "",
            swingsRelativePath: "",
            swingCount: 0,
            mountPitch: .angledUp,
            handedness: .left,
            summaryText: "Strong session"
        )
        let stored = try sourceStack.swingRepo.saveSession(temporaryVideoURL: videoURL, swings: poseBearingSwings, session: session)

        // Sanity: the ORIGINAL on-disk swings file still has poses (the store must not
        // mutate the source file when it strips for upload).
        let sourceSwingsURL = sourceStack.swingRepo.swingsURL(for: stored)
        let sourceSwingsData = try Data(contentsOf: sourceSwingsURL)
        let sourceDecoded = try RallyIQJSONCodec.sessionDecoder().decode([SwingRecord].self, from: sourceSwingsData)
        XCTAssertTrue(sourceDecoded.contains { !$0.poses.isEmpty }, "source swings file must retain poses")

        let syncID = SyncID(recordType: "SwingSession", id: sessionID.uuidString)
        let record = try XCTUnwrap(try sourceStack.syncStore.recordToSave(for: syncID, in: testZoneID))
        XCTAssertEqual(record["swingCount"] as? Int, 2)

        let result = try destStack.syncStore.applyRemoteRecord(record)
        XCTAssertEqual(result, .applied)

        let appliedSessions = destStack.swingRepo.loadSessions()
        let applied = try XCTUnwrap(appliedSessions.first { $0.id == sessionID })
        XCTAssertEqual(applied.swingCount, 2, "swingCount must survive the strip")
        XCTAssertEqual(applied.mountPitch, .angledUp)
        XCTAssertEqual(applied.handedness, .left)
        XCTAssertEqual(applied.summaryText, "Strong session")

        let destSwingsURL = destStack.swingRepo.swingsURL(for: applied)
        XCTAssertTrue(FileManager.default.fileExists(atPath: destSwingsURL.path))
        let destSwingsData = try Data(contentsOf: destSwingsURL)
        let destDecoded = try RallyIQJSONCodec.sessionDecoder().decode([SwingRecord].self, from: destSwingsData)
        XCTAssertEqual(destDecoded.count, 2, "swing event count must survive the strip")
        XCTAssertTrue(destDecoded.allSatisfy { $0.poses.isEmpty }, "every synced SwingRecord must have NO poses")
    }

    func testSwingSessionDeletionRemovesSwingsFileButNeverVideo() throws {
        let stack = makeStack()
        let sessionID = UUID()
        let videoURL = stack.root.appending(path: "swing-video-tmp.mov")
        try Data("precious swing video".utf8).write(to: videoURL)

        let session = SwingPracticeSession(
            id: sessionID,
            createdAt: Date(),
            durationSeconds: 10,
            videoRelativePath: "",
            swingsRelativePath: "",
            swingCount: 0,
            mountPitch: .level,
            handedness: .right
        )
        let stored = try stack.swingRepo.saveSession(temporaryVideoURL: videoURL, swings: [makeSwingRecord(index: 0, includingPoses: true)], session: session)
        let storedVideoURL = stack.swingRepo.videoURL(for: stored)
        let storedSwingsURL = stack.swingRepo.swingsURL(for: stored)
        XCTAssertTrue(FileManager.default.fileExists(atPath: storedVideoURL.path))

        let syncID = SyncID(recordType: "SwingSession", id: sessionID.uuidString)
        try stack.syncStore.applyRemoteDeletion(of: syncID)

        XCTAssertTrue(stack.swingRepo.loadSessions().isEmpty)
        XCTAssertFalse(FileManager.default.fileExists(atPath: storedSwingsURL.path), "swings asset should be removed")
        XCTAssertTrue(FileManager.default.fileExists(atPath: storedVideoURL.path), "video must NEVER be removed by sync deletion")
    }

    // MARK: - LWW non-mutation

    func testApplyRemoteRecordReturnsLocalNewerWithoutMutatingWhenLocalIsNewer() throws {
        let stack = makeStack()
        let sessionID = UUID()
        try FileManager.default.createDirectory(
            at: stack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        try Data("video".utf8).write(to: stack.root.appending(path: "Videos/\(sessionID.uuidString).mov"))

        let localSession = RallySession(
            id: sessionID,
            originalFilename: "local-name.mov",
            videoRelativePath: "Videos/\(sessionID.uuidString).mov",
            createdAt: Date(timeIntervalSince1970: 1_700_000_000),
            updatedAt: Date(timeIntervalSince1970: 1_700_000_000),
            status: .calibrated,
            durationSeconds: 20,
            calibrationDraft: nil
        )
        try seedSession(localSession, into: stack)
        let recordName = SyncID(recordType: "RallySession", id: sessionID.uuidString).recordName
        // Local is newer than the remote's modifiedAt.
        stack.sidecar.setModifiedAt(Date(timeIntervalSince1970: 1_800_000_000), for: recordName)

        let remoteRecord = CKRecord(recordType: "RallySession", recordID: CKRecord.ID(recordName: recordName, zoneID: testZoneID))
        remoteRecord["originalFilename"] = "remote-name.mov"
        remoteRecord["videoRelativePath"] = "Videos/\(sessionID.uuidString).mov"
        remoteRecord["createdAt"] = localSession.createdAt as NSDate
        remoteRecord["updatedAt"] = Date(timeIntervalSince1970: 1_750_000_000) as NSDate
        remoteRecord["status"] = RallySessionStatus.calibrated.rawValue
        remoteRecord[SyncKeys.modifiedAt] = Date(timeIntervalSince1970: 1_700_500_000) as NSDate

        let result = try stack.syncStore.applyRemoteRecord(remoteRecord)
        XCTAssertEqual(result, .localNewer)

        let unchanged = try XCTUnwrap(try stack.sessionRepo.loadSessions().first { $0.id == sessionID })
        XCTAssertEqual(unchanged.originalFilename, "local-name.mov", "local value must NOT be overwritten when local wins LWW")
    }

    func testApplyRemoteRecordAppliesWhenServerIsNewer() throws {
        let stack = makeStack()
        let sessionID = UUID()
        try FileManager.default.createDirectory(
            at: stack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        try Data("video".utf8).write(to: stack.root.appending(path: "Videos/\(sessionID.uuidString).mov"))

        let localSession = RallySession(
            id: sessionID,
            originalFilename: "local-name.mov",
            videoRelativePath: "Videos/\(sessionID.uuidString).mov",
            createdAt: Date(timeIntervalSince1970: 1_700_000_000),
            updatedAt: Date(timeIntervalSince1970: 1_700_000_000),
            status: .calibrated,
            durationSeconds: 20,
            calibrationDraft: nil
        )
        try seedSession(localSession, into: stack)
        let recordName = SyncID(recordType: "RallySession", id: sessionID.uuidString).recordName
        stack.sidecar.setModifiedAt(Date(timeIntervalSince1970: 1_700_000_000), for: recordName)

        let remoteRecord = CKRecord(recordType: "RallySession", recordID: CKRecord.ID(recordName: recordName, zoneID: testZoneID))
        remoteRecord["originalFilename"] = "remote-name.mov"
        remoteRecord["videoRelativePath"] = "Videos/\(sessionID.uuidString).mov"
        remoteRecord["createdAt"] = localSession.createdAt as NSDate
        remoteRecord["updatedAt"] = Date(timeIntervalSince1970: 1_800_000_000) as NSDate
        remoteRecord["status"] = RallySessionStatus.calibrated.rawValue
        remoteRecord[SyncKeys.modifiedAt] = Date(timeIntervalSince1970: 1_800_000_000) as NSDate

        let result = try stack.syncStore.applyRemoteRecord(remoteRecord)
        XCTAssertEqual(result, .applied)

        let updated = try XCTUnwrap(try stack.sessionRepo.loadSessions().first { $0.id == sessionID })
        XCTAssertEqual(updated.originalFilename, "remote-name.mov", "server value must be applied when server wins LWW")
    }

    // MARK: - didSaveRecord / allSyncIDs / resetAllSystemFields

    func testDidSaveRecordSetsSidecarSystemFieldsOnly() throws {
        let stack = makeStack()
        let sessionID = UUID()
        try FileManager.default.createDirectory(
            at: stack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        try Data("video".utf8).write(to: stack.root.appending(path: "Videos/\(sessionID.uuidString).mov"))
        let session = RallySession(
            id: sessionID,
            originalFilename: "clip.mov",
            videoRelativePath: "Videos/\(sessionID.uuidString).mov",
            createdAt: Date(),
            updatedAt: Date(),
            status: .calibrated,
            durationSeconds: 10,
            calibrationDraft: nil
        )
        try seedSession(session, into: stack)
        let recordName = SyncID(recordType: "RallySession", id: sessionID.uuidString).recordName
        // Per the invariant: didSaveRecord only ever fires post-upload, after the record was
        // already markPending'd with setModifiedAt -- so modifiedAt must already exist here.
        let priorModifiedAt = Date(timeIntervalSince1970: 1_700_000_000)
        stack.sidecar.setModifiedAt(priorModifiedAt, for: recordName)

        let record = CKRecord(recordType: "RallySession", recordID: CKRecord.ID(recordName: recordName, zoneID: testZoneID))
        stack.syncStore.didSaveRecord(record)

        let entry = try XCTUnwrap(stack.sidecar.entry(for: recordName))
        XCTAssertNotNil(entry.systemFields)
        XCTAssertEqual(entry.modifiedAt, priorModifiedAt, "didSaveRecord must not disturb the existing modifiedAt")

        // User-visible fields must be untouched.
        let unchanged = try XCTUnwrap(try stack.sessionRepo.loadSessions().first { $0.id == sessionID })
        XCTAssertEqual(unchanged.originalFilename, "clip.mov")
    }

    func testAllSyncIDsEnumeratesBothRepos() throws {
        let stack = makeStack()

        let sessionID = UUID()
        try FileManager.default.createDirectory(
            at: stack.root.appending(path: "Videos", directoryHint: .isDirectory),
            withIntermediateDirectories: true
        )
        try Data("video".utf8).write(to: stack.root.appending(path: "Videos/\(sessionID.uuidString).mov"))
        try seedSession(RallySession(
            id: sessionID, originalFilename: "clip.mov", videoRelativePath: "Videos/\(sessionID.uuidString).mov",
            createdAt: Date(), updatedAt: Date(), status: .calibrated, durationSeconds: 10,
            calibrationDraft: nil
        ), into: stack)

        let swingSessionID = UUID()
        let videoURL = stack.root.appending(path: "swing-tmp.mov")
        try Data("v".utf8).write(to: videoURL)
        let swingSession = SwingPracticeSession(
            id: swingSessionID, createdAt: Date(), durationSeconds: 5, videoRelativePath: "",
            swingsRelativePath: "", swingCount: 0, mountPitch: .level, handedness: .right
        )
        try stack.swingRepo.saveSession(temporaryVideoURL: videoURL, swings: [], session: swingSession)

        let ids = Set(stack.syncStore.allSyncIDs().map(\.recordName))
        XCTAssertTrue(ids.contains(SyncID(recordType: "RallySession", id: sessionID.uuidString).recordName))
        XCTAssertTrue(ids.contains(SyncID(recordType: "SwingSession", id: swingSessionID.uuidString).recordName))
    }

    func testResetAllSystemFieldsWipesSidecarButPreservesModifiedAt() throws {
        let stack = makeStack()
        let recordName = SyncID(recordType: "RallySession", id: UUID().uuidString).recordName
        let modifiedAt = Date(timeIntervalSince1970: 1_700_000_000)
        stack.sidecar.setModifiedAt(modifiedAt, for: recordName)
        stack.sidecar.setSystemFields(Data("fake".utf8), for: recordName)

        stack.syncStore.resetAllSystemFields()

        let entry = try XCTUnwrap(stack.sidecar.entry(for: recordName))
        XCTAssertNil(entry.systemFields, "system fields must be wiped so the record re-uploads as new")
        XCTAssertEqual(entry.modifiedAt, modifiedAt, "modifiedAt must survive a system-fields reset")
    }

    // MARK: - Unknown record type

    func testApplyRemoteRecordOfUnknownTypeIsAppliedAndSkipped() throws {
        let stack = makeStack()
        let record = CKRecord(recordType: "SomeFutureRecordType", recordID: CKRecord.ID(recordName: "SomeFutureRecordType_abc", zoneID: testZoneID))
        let result = try stack.syncStore.applyRemoteRecord(record)
        XCTAssertEqual(result, .applied)
    }

    // MARK: - Fixtures

    /// Writes `session` directly into `stack`'s manifest without touching sync sidecar state,
    /// bypassing the repo's narrow domain mutators (none of which accept a fully-formed,
    /// already-decoded `RallySession`).
    private func seedSession(_ session: RallySession, into stack: Stack) throws {
        try stack.sessionRepo.upsertSyncedSession(session)
    }

    private func makeSwingRecord(index: Int, includingPoses: Bool) -> SwingRecord {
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
        let poses: [PoseFrame] = includingPoses
            ? [PoseFrame(time: 1.0, joints: [.rightWrist: JointPoint(x: 0.6, y: 0.5, confidence: 0.9)])]
            : []
        return SwingRecord(event: event, poses: poses)
    }
}
