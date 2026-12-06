import CloudKit
import Foundation
import os
import SyncKit

/// Bridges RallyIQ's JSON-file repositories to CloudKit via SyncKit's `SyncStore` protocol.
/// RallyIQ persists everything as JSON files (not SwiftData), so unlike a SwiftData-backed
/// `SyncStore`, every operation here reads/writes through the owning repository's own file
/// methods rather than a `ModelContext`. CloudKit sync metadata
/// (system fields + `modifiedAt`) never touches those user-visible JSON files -- it lives
/// entirely in `SyncSidecar`, keyed by record name.
///
/// Two record types, two owning repositories:
/// - `RallySession` -> `LocalSessionRepository` (asset: `courtReview`)
/// - `SwingSession` -> `SwingStudioRepository` (asset: `swings`, poses stripped before upload)
@MainActor
final class RallyIQSyncStore: SyncStore {
    private let sessionRepo: LocalSessionRepository
    private let swingRepo: SwingStudioRepository
    private let sidecar: SyncSidecar
    private let logger = Logger(subsystem: "dev.skahessay.rallyiq", category: "sync")

    init(
        sessionRepo: LocalSessionRepository,
        swingRepo: SwingStudioRepository,
        sidecar: SyncSidecar
    ) {
        self.sessionRepo = sessionRepo
        self.swingRepo = swingRepo
        self.sidecar = sidecar
    }

    // MARK: - SyncStore

    func recordToSave(for id: SyncID, in zoneID: CKRecordZone.ID) throws -> CKRecord? {
        let systemFields = sidecar.entry(for: id.recordName)?.systemFields
        let record = CKRecordFactory.baseRecord(for: id, systemFields: systemFields, zoneID: zoneID)

        switch id.recordType {
        case RallySession.recordType:
            guard let session = try sessionRepo.loadSessions().first(where: { $0.id.uuidString == id.id }) else { return nil }
            try session.encode(onto: record, sessionRepo: sessionRepo)

        case SwingPracticeSession.recordType:
            guard let session = swingRepo.loadSessions().first(where: { $0.id.uuidString == id.id }) else { return nil }
            try session.encode(onto: record, swingRepo: swingRepo)

        default:
            logger.error("recordToSave: unknown record type \(id.recordType, privacy: .public) for id \(id.id, privacy: .public)")
            return nil
        }
        return record
    }

    /// Compares `record[SyncKeys.modifiedAt]` against the sidecar's locally-known
    /// `modifiedAt` for this record. Local wins -> `.localNewer` WITHOUT mutating anything
    /// (the engine re-queues the upload). Server wins (or no local metadata at all, i.e.
    /// insert-on-first-fetch) -> decode and write through the owning repo's save method,
    /// materializing any assets, and return `.applied`.
    ///
    /// Whole-record LWW: every JSON snapshot here is internally consistent, so a conflict is
    /// resolved by picking one side's ENTIRE record, never by merging individual fields.
    func applyRemoteRecord(_ record: CKRecord) throws -> RemoteApplyResult {
        guard let id = SyncID(recordName: record.recordID.recordName) else {
            logger.error("applyRemoteRecord: unparseable recordName \(record.recordID.recordName, privacy: .public)")
            return .applied
        }

        let localModifiedAt = sidecar.entry(for: id.recordName)?.modifiedAt
        if let localModifiedAt {
            let serverModifiedAt = record[SyncKeys.modifiedAt] as? Date ?? .distantFuture
            if ConflictResolution.winner(localModifiedAt: localModifiedAt, serverModifiedAt: serverModifiedAt) == .local {
                return .localNewer
            }
        }

        switch id.recordType {
        case RallySession.recordType:
            guard let sessionID = UUID(uuidString: id.id) else { return .applied }
            let decoded = RallySession.decoded(from: record, id: sessionID, sessionRepo: sessionRepo)
            try sessionRepo.upsertSyncedSession(decoded)

        case SwingPracticeSession.recordType:
            guard let sessionID = UUID(uuidString: id.id) else { return .applied }
            let decoded = SwingPracticeSession.decoded(from: record, id: sessionID, swingRepo: swingRepo)
            try swingRepo.upsertSyncedSession(decoded)

        default:
            // Additive-only schema policy: unknown record types only come from newer
            // clients. Logged and skipped; they reappear on any full refetch once this
            // build is updated.
            logger.error("applyRemoteRecord: unknown record type \(id.recordType, privacy: .public) for recordName \(record.recordID.recordName, privacy: .public)")
            return .applied
        }

        let appliedModifiedAt = record[SyncKeys.modifiedAt] as? Date ?? Date()
        sidecar.setModifiedAt(appliedModifiedAt, for: id.recordName)
        return .applied
    }

    func applyRemoteDeletion(of id: SyncID) throws {
        switch id.recordType {
        case RallySession.recordType:
            guard let sessionID = UUID(uuidString: id.id) else { return }
            // Removes the manifest entry + Analysis/CourtReviews files. NEVER touches
            // Videos/ -- a remote deletion of the sync record must not destroy the user's
            // locally-recorded footage.
            try sessionRepo.deleteSyncedSession(id: sessionID)

        case SwingPracticeSession.recordType:
            guard let sessionID = UUID(uuidString: id.id) else { return }
            // Removes the manifest entry + swings asset file. NEVER touches the video --
            // same invariant as RallySession above.
            try swingRepo.deleteSyncedSession(id: sessionID)

        default:
            logger.error("applyRemoteDeletion: unknown record type \(id.recordType, privacy: .public)")
        }
        sidecar.remove(for: id.recordName)
    }

    /// Persists `CKRecordFactory.systemFieldsData(from: record)` on the sidecar entry for
    /// this record. MUST NOT modify user-visible fields (as required by the `SyncStore`
    /// protocol) -- this only ever touches sidecar bookkeeping, never a repo.
    ///
    /// CRITICAL invariant: `SyncSidecar.setSystemFields` defaults `modifiedAt = now` for a
    /// record it has never seen before, which would poison LWW for a record that was never
    /// actually `markPending`'d. `didSaveRecord` only ever fires post-upload -- i.e. after
    /// the record was already `markPending`'d with `setModifiedAt` (guaranteed by the
    /// journal/upload path added in Task 5) -- so by the time this runs, a `modifiedAt`
    /// already exists for this record name and `setSystemFields` merely attaches the
    /// change-tag alongside it. This store must never introduce a path that calls
    /// `setSystemFields` without a paired/prior `setModifiedAt`.
    func didSaveRecord(_ record: CKRecord) {
        guard let id = SyncID(recordName: record.recordID.recordName) else { return }
        sidecar.setSystemFields(CKRecordFactory.systemFieldsData(from: record), for: id.recordName)
    }

    /// Every synced record currently in the local store, across both repositories.
    func allSyncIDs() -> [SyncID] {
        var ids: [SyncID] = []
        ids += (try? sessionRepo.loadSessions())?.map(\.syncID) ?? []
        ids += swingRepo.loadSessions().map(\.syncID)
        return ids
    }

    /// Account-merge flow: wipes every sidecar system-fields entry so every record uploads
    /// as new, without touching any repo's user-visible data.
    func resetAllSystemFields() {
        for recordName in sidecar.allRecordNames() {
            if let modifiedAt = sidecar.entry(for: recordName)?.modifiedAt {
                // remove + re-add is how we DROP the CloudKit change tag (systemFields) while
                // PRESERVING the LWW modifiedAt: SidecarEntry has no "clear systemFields only"
                // path, so we delete the entry and re-create it with just the timestamp.
                sidecar.remove(for: recordName)
                sidecar.setModifiedAt(modifiedAt, for: recordName)
            }
        }
    }
}
