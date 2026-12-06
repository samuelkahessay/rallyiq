import Foundation

struct LocalSessionRepository {
    var rootDirectory: URL

    private var manifestURL: URL {
        rootDirectory.appending(path: "sessions.json")
    }

    private var videosDirectory: URL {
        rootDirectory.appending(path: "Videos", directoryHint: .isDirectory)
    }

    init(rootDirectory: URL = LocalSessionRepository.defaultRootDirectory()) {
        self.rootDirectory = rootDirectory
    }

    func loadSessions() throws -> [RallySession] {
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            return []
        }

        let data = try Data(contentsOf: manifestURL)
        return try Self.decodeSkippingUnreadable(data).sortedByNewestFirst()
    }

    /// Decodes each stored session on its own so one unreadable entry (for example, one written
    /// by an older build) is skipped instead of failing the whole library. The manifest itself
    /// must still be a JSON array.
    private static func decodeSkippingUnreadable(_ data: Data) throws -> [RallySession] {
        let decoder = RallyIQJSONCodec.sessionDecoder()
        return try decoder.decode([FailableSession].self, from: data).compactMap(\.session)
    }

    func importVideo(from sourceURL: URL, importedAt: Date = Date()) throws -> RallySession {
        try FileManager.default.createDirectory(at: videosDirectory, withIntermediateDirectories: true)

        let id = UUID()
        let fileExtension = normalizedFileExtension(for: sourceURL)
        let relativePath = "Videos/\(id.uuidString).\(fileExtension)"
        let destinationURL = rootDirectory.appending(path: relativePath)

        let didStartAccess = sourceURL.startAccessingSecurityScopedResource()
        defer {
            if didStartAccess {
                sourceURL.stopAccessingSecurityScopedResource()
            }
        }

        try FileManager.default.copyItem(at: sourceURL, to: destinationURL)

        let session = RallySession(
            id: id,
            originalFilename: sourceURL.lastPathComponent,
            videoRelativePath: relativePath,
            createdAt: importedAt,
            updatedAt: importedAt,
            status: .needsCalibration,
            durationSeconds: nil,
            calibrationDraft: nil
        )

        var sessions = try loadSessions()
        sessions.insert(session, at: 0)
        try saveSessions(sessions)
        return session
    }

    func saveCapturedVideo(
        from sourceURL: URL,
        calibrationDraft: CalibrationDraft,
        capturedAt: Date = Date()
    ) throws -> RallySession {
        try FileManager.default.createDirectory(at: videosDirectory, withIntermediateDirectories: true)

        let id = UUID()
        let fileExtension = normalizedFileExtension(for: sourceURL)
        let relativePath = "Videos/\(id.uuidString).\(fileExtension)"
        let destinationURL = rootDirectory.appending(path: relativePath)

        try FileManager.default.copyItem(at: sourceURL, to: destinationURL)

        let session = RallySession(
            id: id,
            originalFilename: "Live court capture.\(fileExtension)",
            videoRelativePath: relativePath,
            createdAt: capturedAt,
            updatedAt: capturedAt,
            status: calibrationDraft.hasPlayerPoints ? .calibrated : .needsCalibration,
            durationSeconds: nil,
            calibrationDraft: calibrationDraft
        )

        var sessions = try loadSessions()
        sessions.insert(session, at: 0)
        try saveSessions(sessions)
        return session
    }

    func updateStatus(
        _ status: RallySessionStatus,
        for session: RallySession,
        updatedAt: Date = Date()
    ) throws -> RallySession {
        var sessions = try loadSessions()
        guard let index = sessions.firstIndex(where: { $0.id == session.id }) else {
            throw LocalSessionRepositoryError.sessionNotFound
        }

        sessions[index].status = status
        sessions[index].updatedAt = updatedAt
        try saveSessions(sessions)
        return sessions[index]
    }

    func saveCalibrationDraft(
        _ draft: CalibrationDraft,
        for session: RallySession,
        savedAt: Date = Date()
    ) throws -> RallySession {
        var sessions = try loadSessions()
        guard let index = sessions.firstIndex(where: { $0.id == session.id }) else {
            throw LocalSessionRepositoryError.sessionNotFound
        }

        sessions[index].calibrationDraft = draft
        sessions[index].status = draft.hasPlayerPoints ? .calibrated : .needsCalibration
        sessions[index].updatedAt = savedAt
        try saveSessions(sessions)
        return sessions[index]
    }

    func videoURL(for session: RallySession) -> URL {
        rootDirectory.appending(path: session.videoRelativePath)
    }

    private var courtReviewsDirectory: URL {
        rootDirectory.appending(path: "CourtReviews", directoryHint: .isDirectory)
    }

    /// Persists the on-device court review as its own JSON file, referenced by
    /// `courtReviewFilename` on the session so `sessions.json` stays lean.
    func saveCourtReview(
        _ report: CourtReviewReport,
        for session: RallySession,
        savedAt: Date = Date()
    ) throws -> RallySession {
        var sessions = try loadSessions()
        guard let index = sessions.firstIndex(where: { $0.id == session.id }) else {
            throw LocalSessionRepositoryError.sessionNotFound
        }

        try FileManager.default.createDirectory(at: courtReviewsDirectory, withIntermediateDirectories: true)
        let relativePath = "CourtReviews/\(session.id.uuidString).json"
        let destinationURL = rootDirectory.appending(path: relativePath)
        let data = try RallyIQJSONCodec.sessionEncoder().encode(report)
        try data.write(to: destinationURL, options: [.atomic])

        sessions[index].courtReviewFilename = relativePath
        sessions[index].updatedAt = savedAt
        try saveSessions(sessions)
        return sessions[index]
    }

    func courtReview(for session: RallySession) throws -> CourtReviewReport? {
        guard let filename = session.courtReviewFilename else { return nil }
        let url = rootDirectory.appending(path: filename)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try Data(contentsOf: url)
        return try RallyIQJSONCodec.sessionDecoder().decode(CourtReviewReport.self, from: data)
    }

    // MARK: - Sync

    /// Insert-or-replace a fully-formed session (e.g. one just decoded from a CloudKit
    /// record) into the manifest by `id`. Unlike the narrower mutators above (which each
    /// update one aspect of an existing session), this accepts an already-complete
    /// `RallySession` value wholesale — the shape `RallyIQSyncStore` needs both for
    /// insert-on-first-fetch and for applying a server-wins LWW record.
    func upsertSyncedSession(_ session: RallySession) throws {
        var sessions = try loadSessions()
        sessions.removeAll { $0.id == session.id }
        sessions.append(session)
        try saveSessions(sessions)
    }

    /// Removes the manifest entry and its court review file (CourtReviews/)
    /// for `id`. Deliberately distinct from a hypothetical "delete everything" helper: sync
    /// deletions must NEVER remove the video file, since a remote deletion of the sync
    /// record must not destroy the user's locally-recorded footage.
    func deleteSyncedSession(id: UUID) throws {
        var sessions = try loadSessions()
        guard let session = sessions.first(where: { $0.id == id }) else { return }
        sessions.removeAll { $0.id == id }
        try saveSessions(sessions)

        if let courtReviewFilename = session.courtReviewFilename {
            try? FileManager.default.removeItem(at: rootDirectory.appending(path: courtReviewFilename))
        }
        // Videos/ is intentionally left untouched -- see doc comment above.
    }

    /// Zips the whole session tree (Videos/, sessions.json, CourtReviews/) for export — the
    /// exact layout `training/court/export_calibrations.py` consumes. Uses the file
    /// coordinator's `.forUploading` read, Foundation's built-in directory→zip; the
    /// coordinator's zip lives only inside the accessor, so it is copied out to a stable
    /// temporary URL.
    func exportBundle(exportedAt: Date = Date()) throws -> URL {
        var coordinatorError: NSError?
        var copyResult: Result<URL, Error> = .failure(LocalSessionRepositoryError.exportFailed)
        NSFileCoordinator().coordinate(
            readingItemAt: rootDirectory,
            options: [.forUploading],
            error: &coordinatorError
        ) { zipURL in
            do {
                let stamp = exportedAt.formatted(.iso8601.year().month().day())
                let destination = FileManager.default.temporaryDirectory
                    .appending(path: "RallyIQ-export-\(stamp).zip")
                try? FileManager.default.removeItem(at: destination)
                try FileManager.default.copyItem(at: zipURL, to: destination)
                copyResult = .success(destination)
            } catch {
                copyResult = .failure(error)
            }
        }
        if let coordinatorError {
            throw coordinatorError
        }
        return try copyResult.get()
    }

    private func saveSessions(_ sessions: [RallySession]) throws {
        try FileManager.default.createDirectory(at: rootDirectory, withIntermediateDirectories: true)
        let data = try RallyIQJSONCodec.sessionEncoder().encode(sessions.sortedByNewestFirst())
        try data.write(to: manifestURL, options: [.atomic])
    }

    private func normalizedFileExtension(for url: URL) -> String {
        let pathExtension = url.pathExtension.trimmingCharacters(in: .whitespacesAndNewlines)
        return pathExtension.isEmpty ? "mov" : pathExtension.lowercased()
    }

    static func defaultRootDirectory() -> URL {
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return base.appending(path: "RallyIQ", directoryHint: .isDirectory)
    }
}

/// Decodes to `nil` instead of throwing when a stored session does not match `RallySession`.
private struct FailableSession: Decodable {
    let session: RallySession?

    init(from decoder: Decoder) throws {
        session = try? RallySession(from: decoder)
    }
}

enum LocalSessionRepositoryError: LocalizedError {
    case sessionNotFound
    case exportFailed

    var errorDescription: String? {
        switch self {
        case .sessionNotFound:
            return "Session not found."
        case .exportFailed:
            return "The data bundle could not be created."
        }
    }
}

private extension Array where Element == RallySession {
    func sortedByNewestFirst() -> [RallySession] {
        sorted {
            if $0.createdAt == $1.createdAt {
                return $0.id.uuidString < $1.id.uuidString
            }
            return $0.createdAt > $1.createdAt
        }
    }
}

