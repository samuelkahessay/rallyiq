import Foundation
import Observation

@MainActor
@Observable
final class SessionLibraryStore {
    private let repository: LocalSessionRepository
    private let syncMarker: SyncMarker?

    var sessions: [RallySession] = []
    var isLoading = false
    var errorMessage: String?

    init(
        repository: LocalSessionRepository = LocalSessionRepository(),
        syncMarker: SyncMarker? = nil
    ) {
        self.repository = repository
        self.syncMarker = syncMarker
    }

    /// Marks `session`'s record pending after a successful local mutation. Every durable
    /// synced field of a `RallySession` (status, calibration draft, court-review asset
    /// filename) is reached through this store's public flows, and each such flow mutates ONE
    /// session whose `syncID` is stable -- so marking that session once at the end of the flow
    /// reconciles every write-site (`importVideo`'s create, `saveCourtReview`,
    /// `saveCalibrationDraft`). `recordToSave` re-reads the session fresh at upload time, so a
    /// mark after the court review lands re-uploads the record WITH the new `courtReview`
    /// asset. Marking the same syncID more than once is harmless (the journal is a set);
    /// `.now` sets the sidecar's LWW timestamp.
    ///
    /// NOTE: never call this from an apply/ingest path that writes REMOTE data
    /// (`LocalSessionRepository.upsertSyncedSession`, driven by `RallyIQSyncStore`) -- only
    /// from local user actions on this store. That split is what prevents remote applies from
    /// re-marking and echoing.
    private func markPending(_ session: RallySession) {
        syncMarker?.markPending(session.syncID)
    }

    func load() {
        isLoading = true
        defer { isLoading = false }

        do {
            sessions = try repository.loadSessions()
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func importVideo(from url: URL) {
        do {
            let imported = try repository.importVideo(from: url)
            // Marks the newly-created session so an imported session syncs immediately, without
            // waiting for the user to calibrate.
            markPending(imported)
            sessions = try repository.loadSessions()
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func exportBundleURL() async -> URL? {
        let repository = repository
        do {
            let url = try await Task.detached(priority: .userInitiated) {
                try repository.exportBundle()
            }.value
            errorMessage = nil
            return url
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    @discardableResult
    func saveCapturedVideo(from url: URL, calibrationDraft: CalibrationDraft,
                           courtReview: CourtReviewReport? = nil) -> RallySession? {
        do {
            var saved = try repository.saveCapturedVideo(from: url, calibrationDraft: calibrationDraft)
            if let courtReview {
                saved = try repository.saveCourtReview(courtReview, for: saved)
            }
            // Marks the newly-created session (covers both the create and the optional
            // saveCourtReview).
            markPending(saved)
            sessions = try repository.loadSessions()
            errorMessage = nil
            return saved
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    func courtReview(for session: RallySession) -> CourtReviewReport? {
        try? repository.courtReview(for: session)
    }

    @discardableResult
    func saveCalibrationDraft(_ draft: CalibrationDraft, for session: RallySession) -> RallySession? {
        do {
            let saved = try repository.saveCalibrationDraft(draft, for: session)
            markPending(saved)
            sessions = try repository.loadSessions()
            errorMessage = nil
            return saved
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    func videoURL(for session: RallySession) -> URL {
        repository.videoURL(for: session)
    }
}
