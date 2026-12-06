import Foundation
import Observation

/// Observable library of saved Swing Studio sessions, mirroring the shape of
/// `SessionLibraryStore`. The repository is injected so the store can
/// be driven against a temporary directory in tests.
///
/// The `SyncMarker` is injected (defaulted to `nil` for previews/tests) and marking happens
/// HERE, on the local-user-action surface -- never in `SwingStudioRepository`, which
/// `RallyIQSyncStore`'s remote-apply path also drives. See `SyncMarker`.
@MainActor
@Observable
final class SwingStudioStore {
    private(set) var sessions: [SwingPracticeSession] = []
    private(set) var isLoading = false
    var errorMessage: String?

    private let repository: SwingStudioRepository
    private let syncMarker: SyncMarker?

    init(
        repository: SwingStudioRepository = SwingStudioRepository(),
        syncMarker: SyncMarker? = nil
    ) {
        self.repository = repository
        self.syncMarker = syncMarker
    }

    func load() {
        isLoading = true
        defer { isLoading = false }
        sessions = repository.loadSessions()
    }

    /// Persists a finished practice session and refreshes the in-memory library.
    @discardableResult
    func saveSession(
        temporaryVideoURL: URL,
        swings: [SwingRecord],
        session: SwingPracticeSession
    ) -> SwingPracticeSession? {
        do {
            let stored = try repository.saveSession(
                temporaryVideoURL: temporaryVideoURL,
                swings: swings,
                session: session
            )
            syncMarker?.markPending(stored.syncID)
            sessions = repository.loadSessions()
            errorMessage = nil
            return stored
        } catch {
            errorMessage = error.localizedDescription
            return nil
        }
    }

    func deleteSession(_ session: SwingPracticeSession) {
        do {
            // Journal the deletion BEFORE the repo delete so it survives even if the local
            // removal or the subsequent reload throws.
            syncMarker?.markPendingDeletion(session.syncID)
            try repository.deleteSession(session)
            sessions = repository.loadSessions()
            errorMessage = nil
        } catch {
            errorMessage = error.localizedDescription
        }
    }

    func swings(for session: SwingPracticeSession) -> [SwingRecord] {
        repository.swings(for: session)
    }

    func videoURL(for session: SwingPracticeSession) -> URL {
        repository.videoURL(for: session)
    }
}
