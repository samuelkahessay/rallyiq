import Foundation

/// File-backed storage for Swing Studio practice sessions, living under its own
/// `SwingStudio/` subdirectory of the shared RallyIQ application-support root — kept fully
/// separate from the match library so the two never interfere.
///
/// ```
/// Application Support/RallyIQ/SwingStudio/
///   swing-sessions.json            // manifest [SwingPracticeSession]
///   Videos/<sessionID>.mov         // full session recording
///   Swings/<sessionID>-swings.json // [SwingRecord]
/// ```
struct SwingStudioRepository {
    var rootDirectory: URL

    init(rootDirectory: URL = LocalSessionRepository.defaultRootDirectory()) {
        self.rootDirectory = rootDirectory
    }

    private var studioDirectory: URL {
        rootDirectory.appending(path: "SwingStudio", directoryHint: .isDirectory)
    }

    private var manifestURL: URL {
        studioDirectory.appending(path: "swing-sessions.json")
    }

    private var videosDirectory: URL {
        studioDirectory.appending(path: "Videos", directoryHint: .isDirectory)
    }

    private var swingsDirectory: URL {
        studioDirectory.appending(path: "Swings", directoryHint: .isDirectory)
    }

    func videoURL(for session: SwingPracticeSession) -> URL {
        rootDirectory.appending(path: session.videoRelativePath)
    }

    func swingsURL(for session: SwingPracticeSession) -> URL {
        rootDirectory.appending(path: session.swingsRelativePath)
    }

    /// Loads the manifest, newest first. A missing or unreadable manifest yields an empty
    /// library rather than an error so a single corrupt write can't brick Swing Studio.
    func loadSessions() -> [SwingPracticeSession] {
        guard FileManager.default.fileExists(atPath: manifestURL.path),
              let data = try? Data(contentsOf: manifestURL),
              let sessions = try? RallyIQJSONCodec.sessionDecoder().decode([SwingPracticeSession].self, from: data)
        else {
            return []
        }
        return sessions.sortedByNewestFirst()
    }

    /// Persists a finished session: moves the temporary recording into place, writes the
    /// per-swing records, and appends the manifest entry. Returns the stored session with
    /// its relative paths populated.
    @discardableResult
    func saveSession(
        temporaryVideoURL: URL,
        swings: [SwingRecord],
        session: SwingPracticeSession
    ) throws -> SwingPracticeSession {
        try FileManager.default.createDirectory(at: videosDirectory, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: swingsDirectory, withIntermediateDirectories: true)

        var stored = session
        stored.videoRelativePath = "SwingStudio/Videos/\(session.id.uuidString).mov"
        stored.swingsRelativePath = "SwingStudio/Swings/\(session.id.uuidString)-swings.json"
        stored.swingCount = swings.count

        let videoDestination = videoURL(for: stored)
        try moveItem(from: temporaryVideoURL, to: videoDestination)

        let swingsData = try RallyIQJSONCodec.sessionEncoder().encode(swings)
        try swingsData.write(to: swingsURL(for: stored), options: [.atomic])

        var manifest = loadSessions()
        manifest.removeAll { $0.id == stored.id }
        manifest.append(stored)
        try writeManifest(manifest)

        return stored
    }

    func swings(for session: SwingPracticeSession) -> [SwingRecord] {
        let url = swingsURL(for: session)
        guard FileManager.default.fileExists(atPath: url.path),
              let data = try? Data(contentsOf: url),
              let records = try? RallyIQJSONCodec.sessionDecoder().decode([SwingRecord].self, from: data)
        else {
            return []
        }
        return records
    }

    func deleteSession(_ session: SwingPracticeSession) throws {
        try FileManager.default.removeItemIfExists(at: videoURL(for: session))
        try FileManager.default.removeItemIfExists(at: swingsURL(for: session))
        var manifest = loadSessions()
        manifest.removeAll { $0.id == session.id }
        try writeManifest(manifest)
    }

    // MARK: - Sync

    /// Insert-or-replace a fully-formed session (e.g. one just decoded from a CloudKit
    /// record) into the manifest by `id`. Unlike `saveSession(temporaryVideoURL:...)` (which
    /// always expects a fresh temp video to move into place), this accepts an
    /// already-complete `SwingPracticeSession` value with no video side effect -- the video
    /// itself is out of sync scope (only metadata + stripped swings sync), so a device
    /// applying a remote insert simply won't have the video locally until captured there,
    /// matching the same video-never-syncs design as `RallySession`.
    func upsertSyncedSession(_ session: SwingPracticeSession) throws {
        var manifest = loadSessions()
        manifest.removeAll { $0.id == session.id }
        manifest.append(session)
        try writeManifest(manifest)
    }

    /// Removes the manifest entry and the swings asset file for `id`, but deliberately
    /// leaves the video untouched -- unlike `deleteSession(_:)` above (a full local delete,
    /// which does remove the video). A remote sync deletion must never destroy the user's
    /// locally-recorded footage.
    func deleteSyncedSession(id: UUID) throws {
        var manifest = loadSessions()
        guard let session = manifest.first(where: { $0.id == id }) else { return }
        manifest.removeAll { $0.id == id }
        try writeManifest(manifest)
        try FileManager.default.removeItemIfExists(at: swingsURL(for: session))
        // videoURL(for:) is intentionally left untouched -- see doc comment above.
    }

    // MARK: - Helpers

    private func writeManifest(_ sessions: [SwingPracticeSession]) throws {
        try FileManager.default.createDirectory(at: studioDirectory, withIntermediateDirectories: true)
        let data = try RallyIQJSONCodec.sessionEncoder().encode(sessions.sortedByNewestFirst())
        try data.write(to: manifestURL, options: [.atomic])
    }

    private func moveItem(from source: URL, to destination: URL) throws {
        try FileManager.default.removeItemIfExists(at: destination)
        do {
            try FileManager.default.moveItem(at: source, to: destination)
        } catch {
            // Fall back to copy when the temp file is on a different volume.
            try FileManager.default.copyItem(at: source, to: destination)
            try? FileManager.default.removeItem(at: source)
        }
    }
}

private extension Array where Element == SwingPracticeSession {
    func sortedByNewestFirst() -> [SwingPracticeSession] {
        sorted {
            if $0.createdAt == $1.createdAt {
                return $0.id.uuidString < $1.id.uuidString
            }
            return $0.createdAt > $1.createdAt
        }
    }
}

private extension FileManager {
    func removeItemIfExists(at url: URL) throws {
        guard fileExists(atPath: url.path) else { return }
        try removeItem(at: url)
    }
}
