import SwiftUI
import SyncKit
import os

enum AppTab: Hashable {
    case sessions
    case swingStudio
}

struct ContentView: View {
    @State private var selectedTab = AppTab.sessions
    @State private var sessionStore: SessionLibraryStore
    @State private var swingStudioStore: SwingStudioStore
    @State private var conceptResolver = ConceptResolver()

    /// The app-wide engine, kept only so it can be injected into the environment for
    /// `SyncSettingsSection(engine:)`. Store marking does NOT go through the environment -- it's
    /// threaded explicitly via `SyncMarker` (see `init`), matching the codebase's DI style.
    /// Optional so `#Preview`/`ContentView()` build without standing up CloudKit.
    private let syncEngine: SyncEngine?

    /// The app's single shared sidecar instance (same one `RallyIQSyncStore` holds). Threaded
    /// down ONLY for `AccountChangeSheet`'s destructive wipe path, which must clear THIS live
    /// instance's in-memory entries (not a fresh `SyncSidecar(rootDirectory:)`, which would
    /// clear the file on disk but leave the app's real, already-loaded sidecar holding stale
    /// in-memory entries that `RallyIQSyncStore` would keep consulting until next launch).
    /// Optional for the same preview/test reason as `syncEngine`.
    private let syncSidecar: SyncSidecar?

    /// - Parameters:
    ///   - syncMarker: the shared marker (sidecar + engine) injected into every store so local
    ///     edits publish to CloudKit. `nil` in previews -> stores simply don't mark.
    ///   - syncEngine: the app-wide engine, injected into the environment for the settings UI.
    ///   - syncSidecar: the app-wide sidecar, passed through to `AccountChangeSheet`'s
    ///     destructive wipe path (see `syncSidecar` above).
    init(
        syncMarker: SyncMarker? = nil,
        syncEngine: SyncEngine? = nil,
        syncSidecar: SyncSidecar? = nil
    ) {
        self.syncEngine = syncEngine
        self.syncSidecar = syncSidecar
        _sessionStore = State(initialValue: SessionLibraryStore(syncMarker: syncMarker))
        _swingStudioStore = State(initialValue: SwingStudioStore(syncMarker: syncMarker))
    }

    var body: some View {
        TabView(selection: $selectedTab) {
            SessionTabView(sessionStore: sessionStore, conceptResolver: conceptResolver, syncEngine: syncEngine)
                .tabItem {
                    Label("Sessions", systemImage: "video")
                }
                .tag(AppTab.sessions)

            SwingStudioTabView(store: swingStudioStore)
                .tabItem {
                    Label("Swing Studio", systemImage: "figure.squash")
                }
                .tag(AppTab.swingStudio)
        }
        .tint(RallyIQTheme.accent)
        .environment(syncEngine)
        // Guarded on `syncEngine != nil` (nil in previews/`ContentView()`, which don't stand up
        // CloudKit) so the binding's `get` never force-unwraps. `set` is a no-op: this sheet is
        // ONLY dismissed by one of `AccountChangeSheet`'s own resolutions (merge/adopt), both of
        // which flip `syncEngine.status.state` away from `.needsAccountChoice` as a side effect
        // (see `SyncEngine.start()`), which is what actually drives this binding back to false --
        // never a swipe-to-dismiss, hence `.interactiveDismissDisabled()` below.
        .sheet(isPresented: Binding(
            get: { syncEngine?.status.state == .needsAccountChoice },
            set: { _ in }
        )) {
            AccountChangeSheet(syncSidecar: syncSidecar)
                .environment(syncEngine)
                .interactiveDismissDisabled()
        }
    }
}

/// Shown when `SyncEngine` detects the signed-in iCloud account changed underneath the app
/// (`SyncStatus.state == .needsAccountChoice`). RallyIQ persists JSON files rather than
/// SwiftData, so the destructive path delegates to `AccountChangeDataManager`, which drives
/// the same two repositories `RallyIQSyncStore` bridges to CloudKit.
private struct AccountChangeSheet: View {
    @Environment(SyncEngine.self) private var sync
    @State private var archiveFailed = false

    /// The app's real, shared sidecar -- passed through so the destructive wipe mutates the
    /// SAME live object the running app (and `RallyIQSyncStore`) already holds, rather than a
    /// disposable instance that would only ever touch the on-disk file. See the doc comment on
    /// `ContentView.syncSidecar`.
    var syncSidecar: SyncSidecar?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    Button {
                        sync.mergeLocalDataIntoCurrentAccount()
                    } label: {
                        Label("Keep this device's data", systemImage: "arrow.up.doc.on.clipboard")
                    }
                    Button(role: .destructive) {
                        adoptRemote()
                    } label: {
                        Label("Start fresh from iCloud", systemImage: "icloud.and.arrow.down")
                    }
                } footer: {
                    if archiveFailed {
                        Label("Couldn't create a local archive — nothing was changed. Free up space and try again, or choose Keep this device's data.", systemImage: "exclamationmark.triangle")
                    } else {
                        Text("The iCloud account on this device changed. Choose whether to upload this device's data into the new account, or replace it with the new account's data (a local archive of sessions and swings is kept; video files are always kept on this device).")
                    }
                }
            }
            .navigationTitle("iCloud Account Changed")
        }
    }

    /// Destructive path: archive FIRST (data-loss guard -- if archiving fails, `archiveFailed`
    /// is set and NOTHING else runs), then wipe every synced JSON
    /// store (keeping video files on disk -- orphaned but recoverable, never deleted here),
    /// then clear the sidecar so a fresh fetch isn't shadowed by stale local metadata, then
    /// hand off to `SyncEngine.adoptCurrentAccountData()` (which itself only resets
    /// engine-internal bookkeeping and expects local data to already be wiped -- see its doc
    /// comment in SyncKit).
    private func adoptRemote() {
        let manager = AccountChangeDataManager(rootDirectory: LocalSessionRepository.defaultRootDirectory())
        guard manager.archiveLocalData() else {
            archiveFailed = true
            return
        }
        manager.wipeSyncedStores(sidecar: syncSidecar)
        sync.adoptCurrentAccountData()
    }
}

/// Owns the filesystem side of the destructive "start fresh from iCloud" resolution: archiving
/// the RallyIQ Application Support tree (excluding video directories) and then wiping every
/// synced JSON store while preserving video files on disk. Extracted out of `AccountChangeSheet`
/// (rather than living as private methods on that View) so it can be exercised directly in
/// `AccountChangeDataManagerTests` against a temporary root, matching the DI style every
/// repository in this codebase already follows (`rootDirectory:` init parameter, defaulting to
/// `LocalSessionRepository.defaultRootDirectory()` in production). `@MainActor` because `SyncSidecar` is.
@MainActor
struct AccountChangeDataManager {
    var rootDirectory: URL

    private static let logger = Logger(subsystem: "dev.skahessay.rallyiq", category: "sync")

    init(rootDirectory: URL = LocalSessionRepository.defaultRootDirectory()) {
        self.rootDirectory = rootDirectory
    }

    /// Copies the RallyIQ Application Support tree aside before wiping, EXCLUDING `Videos/`
    /// and `SwingStudio/Videos/` (the only large assets; everything else here is small JSON +
    /// analysis/court-review sidecar files, so copying the rest in full is cheap). Returns
    /// `false` if the archive directory couldn't be created or an item failed to copy --
    /// callers must not proceed with the wipe in that case.
    func archiveLocalData(now: Date = .now) -> Bool {
        let fm = FileManager.default
        let stamp = ISO8601DateFormatter().string(from: now)
        let archiveRoot = rootDirectory.appendingPathComponent("Archive-\(stamp)", isDirectory: true)

        do {
            try fm.createDirectory(at: archiveRoot, withIntermediateDirectories: true)
        } catch {
            Self.logger.error("Failed to create archive directory: \(error, privacy: .public)")
            return false
        }

        // Root-level manifest/sidecar files. Every one of these is optional (a fresh install
        // has none of them yet), so a missing source file is skipped rather than failing the
        // whole archive.
        let rootFiles = ["sessions.json", "sync-sidecar.json"]
        for name in rootFiles {
            let source = rootDirectory.appendingPathComponent(name)
            guard fm.fileExists(atPath: source.path) else { continue }
            do {
                try fm.copyItem(at: source, to: archiveRoot.appendingPathComponent(name))
            } catch {
                Self.logger.error("Failed to archive \(name, privacy: .public): \(error, privacy: .public)")
                return false
            }
        }

        // Directories to archive in full, EXCLUDING `Videos/` (RallySession's videos) and
        // `SwingStudio/Videos/` (SwingPracticeSession's videos) -- copied out separately below
        // via `copyDirectory(excluding:)` for the one directory (`SwingStudio/`) that itself
        // contains a `Videos/` subdirectory to skip.
        let plainDirectories = ["CourtReviews"]
        for name in plainDirectories {
            let source = rootDirectory.appendingPathComponent(name, isDirectory: true)
            guard fm.fileExists(atPath: source.path) else { continue }
            guard copyDirectory(at: source, to: archiveRoot.appendingPathComponent(name, isDirectory: true), excluding: []) else {
                return false
            }
        }

        let swingStudioSource = rootDirectory.appendingPathComponent("SwingStudio", isDirectory: true)
        if fm.fileExists(atPath: swingStudioSource.path) {
            guard copyDirectory(
                at: swingStudioSource,
                to: archiveRoot.appendingPathComponent("SwingStudio", isDirectory: true),
                excluding: ["Videos"]
            ) else {
                return false
            }
        }

        return true
    }

    /// Recursively copies `source` to `destination`, skipping any immediate child directory
    /// whose name is in `excludedChildNames` (non-recursive exclusion match -- only used here
    /// to skip `SwingStudio/Videos/`, a single top-level child of `SwingStudio/`).
    private func copyDirectory(at source: URL, to destination: URL, excluding excludedChildNames: Set<String>) -> Bool {
        let fm = FileManager.default
        do {
            try fm.createDirectory(at: destination, withIntermediateDirectories: true)
            let children = try fm.contentsOfDirectory(at: source, includingPropertiesForKeys: nil)
            for child in children {
                guard !excludedChildNames.contains(child.lastPathComponent) else { continue }
                try fm.copyItem(at: child, to: destination.appendingPathComponent(child.lastPathComponent))
            }
            return true
        } catch {
            Self.logger.error("Failed to archive directory \(source.path, privacy: .public): \(error, privacy: .public)")
            return false
        }
    }

    /// Deletes every synced JSON record via the repos' own video-preserving delete methods
    /// (mirrors `RallyIQSyncStore.applyRemoteDeletion`'s per-record-type dispatch, but
    /// enumerates every local record rather than reacting to one incoming deletion), then
    /// clears the sidecar outright so a subsequent fresh fetch isn't shadowed by stale
    /// `modifiedAt`/systemFields for records that no longer exist locally. `Videos/` and
    /// `SwingStudio/Videos/` are NEVER touched here -- every delete method used below is
    /// specifically the video-preserving one (orphaned video files are recoverable; the synced
    /// metadata that pointed at them is not, once this runs).
    ///
    /// - Parameter sidecar: the app's REAL, shared `SyncSidecar` instance --
    ///   `RallyIQSyncStore` holds one long-lived `SyncSidecar` whose `entries` dictionary is
    ///   loaded once at construction and never re-read from disk afterward, so clearing a
    ///   disposable instance's file would leave the real instance's in-memory entries stale
    ///   (exactly the "shadowed by stale local metadata" failure this method exists to
    ///   prevent). `nil` (defaulting to a fresh instance) only when no live app instance is
    ///   available (tests, previews).
    func wipeSyncedStores(sidecar: SyncSidecar? = nil) {
        // Both repos are STATELESS structs that read/write the disk on every call, so building
        // them fresh here is safe. The sidecar (below) is NOT -- it caches in memory, so the
        // app's LIVE instance must be threaded in (see doc comment). If either repo ever gains
        // an in-memory cache, thread its live instance in too, or this wipe will leave the
        // app's real instance stale.
        let sessionRepo = LocalSessionRepository(rootDirectory: rootDirectory)
        let swingRepo = SwingStudioRepository(rootDirectory: rootDirectory)
        let sidecar = sidecar ?? SyncSidecar(rootDirectory: rootDirectory)

        for session in (try? sessionRepo.loadSessions()) ?? [] {
            try? sessionRepo.deleteSyncedSession(id: session.id)
        }
        for swingSession in swingRepo.loadSessions() {
            try? swingRepo.deleteSyncedSession(id: swingSession.id)
        }

        for recordName in sidecar.allRecordNames() {
            sidecar.remove(for: recordName)
        }
    }
}

#Preview {
    ContentView()
}
