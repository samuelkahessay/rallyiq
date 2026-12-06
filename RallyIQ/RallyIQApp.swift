import SwiftUI
import SyncKit

@main
struct RallyIQApp: App {
    // The single app-wide SyncEngine. `@State` so it lives for the whole app lifetime and its
    // `@Observable` status can drive Task 6's settings UI. Constructed here (never in previews
    // or tests, which don't build `RallyIQApp`) so CloudKit is only ever touched in the real
    // app. The engine drives `RallyIQSyncStore`, which owns the SHARED collaborators below.
    @State private var syncEngine: SyncEngine

    // Shared across the sync store and the UI. The sidecar's in-memory metadata map MUST be a
    // single instance so a local mark and a remote apply see the same state; the file-backed
    // repositories are stateless structs rooted at the same directory, so the UI's stores
    // construct their own at the same root.
    private let syncSidecar: SyncSidecar
    private let syncMarker: SyncMarker

    init() {
        let root = LocalSessionRepository.defaultRootDirectory()
        let sessionRepo = LocalSessionRepository(rootDirectory: root)
        let swingRepo = SwingStudioRepository(rootDirectory: root)
        let sidecar = SyncSidecar(rootDirectory: root)
        let syncStore = RallyIQSyncStore(
            sessionRepo: sessionRepo,
            swingRepo: swingRepo,
            sidecar: sidecar
        )
        let engine = SyncEngine(
            configuration: SyncConfiguration(
                // Matches the entitlement iCloud.$(RALLYIQ_BUNDLE_ID) set in Config/Signing.xcconfig.
                containerIdentifier: "iCloud." + Bundle.main.bundleIdentifier!,
                zoneName: "RallyIQData"
            ),
            store: syncStore
        )
        let marker = SyncMarker(sidecar: sidecar, engine: engine)

        self.syncSidecar = sidecar
        self.syncMarker = marker
        _syncEngine = State(initialValue: engine)
    }

    var body: some Scene {
        WindowGroup {
            ContentView(
                syncMarker: syncMarker,
                syncEngine: syncEngine,
                syncSidecar: syncSidecar
            )
        }
    }
}
