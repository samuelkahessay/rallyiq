import CloudKit
import Foundation
import os
import SyncKit

/// Schema version stamped onto every RallyIQ CKRecord. Bump when a record's field set
/// changes in a way that matters for the additive-only schema policy.
nonisolated let rallyIQSchemaVersion = 1

private nonisolated let syncMappingLogger = Logger(subsystem: "dev.skahessay.rallyiq", category: "sync")

// MARK: - RallySession

extension RallySession {
    static let recordType = "RallySession"
    var syncID: SyncID { SyncID(recordType: Self.recordType, id: id.uuidString) }

    /// Encodes every user-visible/durable field.
    ///
    /// Asset: `courtReview` (from `courtReviewFilename`) attaches via `attachAsset`, which
    /// throws when the named file is missing -- the intended journal-retry path (see
    /// `CKRecordAssets.attachAsset`).
    func encode(onto record: CKRecord, sessionRepo: LocalSessionRepository) throws {
        record["originalFilename"] = originalFilename
        record["videoRelativePath"] = videoRelativePath
        record["createdAt"] = createdAt as NSDate
        record["updatedAt"] = updatedAt as NSDate
        record["status"] = status.rawValue
        if let durationSeconds { record["durationSeconds"] = durationSeconds }
        if let calibrationDraft {
            record["calibrationDraft"] = try RallyIQJSONCodec.sessionEncoder().encode(calibrationDraft)
        }

        if let courtReviewFilename {
            try record.attachAsset(at: sessionRepo.rootDirectory.appending(path: courtReviewFilename), forKey: "courtReview")
        }

        record[SyncKeys.modifiedAt] = updatedAt as NSDate
        record[SyncKeys.schemaVersion] = rallyIQSchemaVersion
    }

    /// Builds a `RallySession` from `record`, materializing the attached court review into
    /// `sessionRepo`'s local layout (only when the local file is absent -- never clobbers an
    /// existing local copy) and setting `courtReviewFilename` to point at the materialized
    /// path.
    static func decoded(from record: CKRecord, id: UUID, sessionRepo: LocalSessionRepository) -> RallySession {
        var session = RallySession(
            id: id,
            originalFilename: record["originalFilename"] as? String ?? "",
            videoRelativePath: record["videoRelativePath"] as? String ?? "",
            createdAt: record["createdAt"] as? Date ?? Date(),
            updatedAt: record["updatedAt"] as? Date ?? Date(),
            status: (record["status"] as? String).flatMap(RallySessionStatus.init(rawValue:)) ?? .needsCalibration,
            durationSeconds: record["durationSeconds"] as? Double,
            calibrationDraft: (record["calibrationDraft"] as? Data).flatMap {
                try? RallyIQJSONCodec.sessionDecoder().decode(CalibrationDraft.self, from: $0)
            }
        )
        session.courtReviewFilename = materializeAssetIfNeeded(
            from: record,
            key: "courtReview",
            relativePath: "CourtReviews/\(id.uuidString).json",
            sessionRepo: sessionRepo
        )
        return session
    }

    /// Copies the staged asset at `key` into `sessionRepo`'s layout at `relativePath`, but
    /// only when that local file doesn't already exist -- local files are the ones a user
    /// may be actively viewing/exporting, so a remote apply must never clobber them.
    /// Returns `relativePath` whenever an asset was attached (whether freshly materialized
    /// or already present locally), or `nil` when the record carried no asset for `key` OR
    /// when the copy itself failed -- a failed copy must NOT report `relativePath` back to
    /// the caller, since that would have `courtReviewFilename` point at a file that
    /// doesn't actually exist. Returning `nil` here means the session simply
    /// doesn't record having that asset yet; the next sync pass re-materializes it.
    private static func materializeAssetIfNeeded(
        from record: CKRecord,
        key: String,
        relativePath: String,
        sessionRepo: LocalSessionRepository
    ) -> String? {
        guard let stagedURL = record.stagedAssetURL(forKey: key) else { return nil }
        let destinationURL = sessionRepo.rootDirectory.appending(path: relativePath)
        if !FileManager.default.fileExists(atPath: destinationURL.path) {
            do {
                try AssetStaging.copyAsset(at: stagedURL, to: destinationURL)
            } catch {
                // Record is already applied; the asset is recoverable on next sync pass, so
                // this stays non-throwing but must not be silent -- and must not claim a
                // filename whose backing file was never actually written.
                syncMappingLogger.error("RallySession materializeAssetIfNeeded(\(key, privacy: .public)) failed: \(String(describing: error), privacy: .public)")
                return nil
            }
        }
        return relativePath
    }
}

// MARK: - SwingSession (SwingPracticeSession + stripped SwingRecord poses)

extension SwingPracticeSession {
    static let recordType = "SwingSession"
    var syncID: SyncID { SyncID(recordType: Self.recordType, id: id.uuidString) }

    /// Encodes session metadata, then attaches a **stripped** copy of the swings file as the
    /// `swings` asset: decodes the real `Swings/<id>-swings.json`, drops every
    /// `SwingRecord.poses` (poses are per-frame skeletal detail used only for the in-app
    /// replay overlay -- see the plan's Task 6 UI verification note), re-encodes that to a
    /// throwaway temp file, and attaches THAT temp file rather than the original. The
    /// original on-disk swings file is never mutated -- only a copy is stripped.
    ///
    /// `attachAsset` throws if the temp file somehow doesn't exist; in practice the write
    /// immediately precedes the attach, so this only surfaces a genuine disk-write failure
    /// (propagated so the journal retries, per the asset policy).
    func encode(onto record: CKRecord, swingRepo: SwingStudioRepository) throws {
        record["createdAt"] = createdAt as NSDate
        if let durationSeconds { record["durationSeconds"] = durationSeconds }
        record["swingCount"] = swingCount
        record["mountPitch"] = mountPitch.rawValue
        record["handedness"] = handedness.rawValue
        if let summaryText { record["summaryText"] = summaryText }
        record["videoRelativePath"] = videoRelativePath

        // NOTE: the stripped file is deliberately NOT cleaned up before this function
        // returns. `CKAsset(fileURL:)` (inside `attachAsset`) only records the file's
        // location -- the actual upload happens later, asynchronously, inside SyncKit's
        // engine, well after `encode(onto:swingRepo:)` has returned. Deleting the temp file
        // here (e.g. via `defer`) would destroy the asset's backing bytes before CloudKit
        // ever reads them. It lives under `FileManager.default.temporaryDirectory`, so the
        // OS reclaims it in the ordinary course of temp-directory cleanup (same tradeoff
        // `LocalSessionRepository.exportBundle()` already makes for its export zip).
        let swings = swingRepo.swings(for: self)
        let stripped = swings.map { SwingRecord(event: $0.event, poses: []) }
        let strippedData = try RallyIQJSONCodec.sessionEncoder().encode(stripped)
        let strippedURL = FileManager.default.temporaryDirectory
            .appending(path: "synckit-stripped-swings-\(UUID().uuidString).json")
        try strippedData.write(to: strippedURL, options: [.atomic])
        try record.attachAsset(at: strippedURL, forKey: "swings")

        record[SyncKeys.modifiedAt] = createdAt as NSDate
        record[SyncKeys.schemaVersion] = rallyIQSchemaVersion
    }

    /// Builds a `SwingPracticeSession` from `record`. The stripped swings asset materializes
    /// as the local swings file only when absent (poses are enrichment, never required for
    /// the manifest entry itself -- `swingCount` alone is metadata and survives the strip
    /// regardless of asset materialization).
    static func decoded(from record: CKRecord, id: UUID, swingRepo: SwingStudioRepository) -> SwingPracticeSession {
        let videoRelativePath = record["videoRelativePath"] as? String ?? "SwingStudio/Videos/\(id.uuidString).mov"
        let swingsRelativePath = "SwingStudio/Swings/\(id.uuidString)-swings.json"
        let session = SwingPracticeSession(
            id: id,
            createdAt: record["createdAt"] as? Date ?? Date(),
            durationSeconds: record["durationSeconds"] as? Double,
            videoRelativePath: videoRelativePath,
            swingsRelativePath: swingsRelativePath,
            swingCount: record["swingCount"] as? Int ?? 0,
            mountPitch: (record["mountPitch"] as? String).flatMap(CameraMountPitch.init(rawValue:)) ?? .level,
            handedness: (record["handedness"] as? String).flatMap(PlayerHandedness.init(rawValue:)) ?? .right,
            summaryText: record["summaryText"] as? String
        )

        if let stagedURL = record.stagedAssetURL(forKey: "swings") {
            let destinationURL = swingRepo.swingsURL(for: session)
            if !FileManager.default.fileExists(atPath: destinationURL.path) {
                do {
                    try AssetStaging.copyAsset(at: stagedURL, to: destinationURL)
                } catch {
                    // Record is already applied; the stripped-swings asset is recoverable
                    // on next sync pass, so this stays non-throwing but must not be silent.
                    syncMappingLogger.error("SwingSession decoded(_:) failed to materialize swings for id \(id.uuidString, privacy: .public): \(String(describing: error), privacy: .public)")
                }
            }
        }
        return session
    }
}
