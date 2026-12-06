import Foundation
import SyncKit

/// Pairs the shared `SyncSidecar` with the app's single `SyncEngine` and encapsulates the
/// one ordering invariant every local write site must honor: stamp the sidecar's
/// `modifiedAt` FIRST, then `markPending` the record. Doing it in this order guarantees a
/// `modifiedAt` exists for the record name before any upload runs, so
/// `RallyIQSyncStore.didSaveRecord` (which fires post-upload and only attaches system
/// fields) never runs unpaired -- the invariant that store documents at length.
///
/// This is the ONLY place local edits are marked. It is injected into the STORES
/// (`SessionLibraryStore`, `SwingStudioStore`) -- surfaces reached only by local user
/// actions -- and never into the shared repositories, which `RallyIQSyncStore`'s remote-apply path also drives. Marking in
/// a repo would re-mark every remotely-applied record and echo/loop forever; keeping marking
/// in the stores is what makes the "mark local edits, never remote applies" split hold.
///
/// Stores hold this as an optional (`SyncMarker?`), defaulted to `nil`, so previews and the
/// existing store tests -- which don't stand up a `SyncEngine` -- construct unchanged and
/// simply don't mark.
@MainActor
struct SyncMarker {
    /// Sets the sidecar `modifiedAt`, then queues a save. Split from the engine so tests can
    /// inject a spy without standing up a live `CKSyncEngine` (which SyncKit itself avoids in
    /// unit tests).
    private let markPendingHandler: (SyncID, Date) -> Void
    private let markPendingDeletionHandler: (SyncID) -> Void

    /// Production wiring: `modifiedAt` on the shared sidecar first, then `engine.markPending`.
    init(sidecar: SyncSidecar, engine: SyncEngine) {
        markPendingHandler = { id, date in
            sidecar.setModifiedAt(date, for: id.recordName)
            engine.markPending(id)
        }
        markPendingDeletionHandler = { id in
            engine.markPendingDeletion(id)
        }
    }

    /// Test seam: inject arbitrary handlers (e.g. a recording spy) so store write paths can be
    /// verified to mark the right `SyncID` without a real engine.
    init(
        markPending: @escaping (SyncID, Date) -> Void,
        markPendingDeletion: @escaping (SyncID) -> Void
    ) {
        markPendingHandler = markPending
        markPendingDeletionHandler = markPendingDeletion
    }

    /// Call AFTER a successful local repo save. Sets the sidecar `modifiedAt` to `date`
    /// (defaults to now), then queues `id` for upload.
    func markPending(_ id: SyncID, modifiedAt date: Date = .now) {
        markPendingHandler(id, date)
    }

    /// Call BEFORE the local repo delete so the deletion is journaled even if the local
    /// delete or a subsequent reload throws. The sidecar entry itself is cleared by
    /// `RallyIQSyncStore.applyRemoteDeletion`/the engine's sent-change handling, not here.
    func markPendingDeletion(_ id: SyncID) {
        markPendingDeletionHandler(id)
    }
}
