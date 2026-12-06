import Foundation
import os

/// File-backed map of `recordName -> SidecarEntry`, holding CloudKit sync metadata
/// (system-fields change tags + a `modifiedAt` timestamp) that does not belong inside
/// RallyIQ's user-visible JSON files.
///
/// RallyIQ's Codable structs live in JSON arrays (`sessions.json`, `practice-logs.json`,
/// etc.) that users can export/inspect via `LocalSessionRepository.exportBundle()`.
/// CloudKit's per-record change tag is opaque sync bookkeeping, not user data — folding it
/// into those structs would leak sync internals into an inspectable file, and every
/// additive struct field would churn every manifest on disk (re-encoding every session,
/// every practice log, etc. just to add a byte blob nobody but SyncKit reads). The sidecar
/// isolates that sync state in its own file, keyed by record name, so the user-visible
/// JSON stays exactly what it always was.
///
/// Persisted atomically to `<rootDirectory>/sync-sidecar.json` on every mutation. Mirrors
/// `PendingChangeJournal`'s durability discipline: a corrupt file is moved aside to
/// `sync-sidecar.json.corrupt` (overwriting any previous `.corrupt` file), logged, and
/// recovery starts from an empty map — this never crashes the app.
@MainActor
public final class SyncSidecar {
    /// CloudKit metadata for a single record: the raw system-fields change-tag payload
    /// (nil until the record has been round-tripped through CloudKit at least once) and
    /// the last-known modification timestamp.
    public struct SidecarEntry: Codable, Equatable {
        public var systemFields: Data?
        public var modifiedAt: Date

        public init(systemFields: Data? = nil, modifiedAt: Date) {
            self.systemFields = systemFields
            self.modifiedAt = modifiedAt
        }
    }

    private var entries: [String: SidecarEntry] = [:]

    private let fileURL: URL
    private let logger = Logger(subsystem: "dev.skahessay.rallyiq", category: "sync")

    /// - Parameter rootDirectory: the app-support root the sidecar file lives under
    ///   (e.g. `LocalSessionRepository.defaultRootDirectory()`); the sidecar itself lives
    ///   at `<rootDirectory>/sync-sidecar.json`.
    public init(rootDirectory: URL) {
        self.fileURL = rootDirectory.appending(path: "sync-sidecar.json")
        load()
    }

    /// The current entry for `recordName`, or `nil` if the sidecar has no metadata for it.
    public func entry(for recordName: String) -> SidecarEntry? {
        entries[recordName]
    }

    /// All record names currently tracked by the sidecar (unordered).
    public func allRecordNames() -> [String] {
        Array(entries.keys)
    }

    /// Sets `modifiedAt` for `recordName`, preserving any previously-set `systemFields`.
    public func setModifiedAt(_ modifiedAt: Date, for recordName: String) {
        var current = entries[recordName] ?? SidecarEntry(modifiedAt: modifiedAt)
        current.modifiedAt = modifiedAt
        entries[recordName] = current
        persist()
    }

    /// Sets `systemFields` for `recordName`, preserving any previously-set `modifiedAt`
    /// (defaults `modifiedAt` to now if this is the first write for `recordName`).
    public func setSystemFields(_ systemFields: Data, for recordName: String) {
        var current = entries[recordName] ?? SidecarEntry(modifiedAt: Date())
        current.systemFields = systemFields
        entries[recordName] = current
        persist()
    }

    /// Removes all sidecar metadata for `recordName`. A no-op if `recordName` is untracked.
    public func remove(for recordName: String) {
        guard entries.removeValue(forKey: recordName) != nil else { return }
        persist()
    }

    // MARK: - Persistence

    private func load() {
        let data: Data
        do {
            data = try Data(contentsOf: fileURL)
        } catch {
            // File missing is the normal first-launch case: start empty, no logging.
            let nsError = error as NSError
            if nsError.domain == NSCocoaErrorDomain, nsError.code == NSFileReadNoSuchFileError {
                return
            }
            logger.error("Failed to read sidecar at \(self.fileURL.path, privacy: .public): \(error.localizedDescription, privacy: .public)")
            return
        }

        do {
            entries = try RallyIQJSONCodec.sessionDecoder().decode([String: SidecarEntry].self, from: data)
        } catch {
            logger.error("Failed to decode sidecar at \(self.fileURL.path, privacy: .public); preserving corrupt file: \(error.localizedDescription, privacy: .public)")
            preserveCorruptFile()
        }
    }

    /// Moves an unreadable/undecodable sidecar file aside so the evidence isn't destroyed
    /// by the next `persist()` overwrite. Replaces any older `.corrupt` file.
    private func preserveCorruptFile() {
        let corruptURL = fileURL.appendingPathExtension("corrupt")
        let fileManager = FileManager.default
        do {
            if fileManager.fileExists(atPath: corruptURL.path) {
                try fileManager.removeItem(at: corruptURL)
            }
            try fileManager.moveItem(at: fileURL, to: corruptURL)
        } catch {
            logger.error("Failed to preserve corrupt sidecar at \(self.fileURL.path, privacy: .public): \(error.localizedDescription, privacy: .public)")
        }
        entries = [:]
    }

    private func persist() {
        do {
            try FileManager.default.createDirectory(
                at: fileURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let data = try RallyIQJSONCodec.sessionEncoder().encode(entries)
            try data.write(to: fileURL, options: [.atomic])
        } catch {
            logger.error("Failed to persist sidecar at \(self.fileURL.path, privacy: .public): \(error.localizedDescription, privacy: .public)")
        }
    }
}
