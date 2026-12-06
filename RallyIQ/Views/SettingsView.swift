import CloudKit
import SwiftUI
import SyncKit

/// RallyIQ's settings screen. Deliberately minimal: SyncKit's own
/// `SyncSettingsSection(engine:)` supplies the entire iCloud toggle/status/last-synced/Sync Now
/// UI (do NOT rebuild any of that here), leaving only a small About section owned by RallyIQ
/// itself.
struct SettingsView: View {
    var engine: SyncEngine

    var body: some View {
        Form {
            SyncSettingsSection(engine: engine)
            aboutSection
        }
        .navigationTitle("Settings")
        .navigationBarTitleDisplayMode(.inline)
    }

    private var aboutSection: some View {
        Section {
            LabeledContent("Version", value: Self.versionString)
        } header: {
            Text("About")
        }
    }

    private static var versionString: String {
        let info = Bundle.main.infoDictionary
        let shortVersion = info?["CFBundleShortVersionString"] as? String ?? "1.0"
        let build = info?["CFBundleVersion"] as? String ?? "1"
        return "\(shortVersion) (\(build))"
    }
}

#Preview {
    NavigationStack {
        SettingsView(
            engine: SyncEngine(
                configuration: SyncConfiguration(
                    containerIdentifier: "iCloud.dev.skahessay.rallyiq",
                    zoneName: "RallyIQData"
                ),
                store: PreviewSyncStore()
            )
        )
    }
}

/// A no-op `SyncStore` so this preview can stand up a `SyncEngine` without touching CloudKit or
/// any of RallyIQ's real repositories -- mirrors how other RallyIQ previews avoid constructing
/// the full app-level sync stack.
private final class PreviewSyncStore: SyncStore {
    func recordToSave(for id: SyncID, in zoneID: CKRecordZone.ID) throws -> CKRecord? { nil }
    func applyRemoteRecord(_ record: CKRecord) throws -> RemoteApplyResult { .applied }
    func applyRemoteDeletion(of id: SyncID) throws {}
    func didSaveRecord(_ record: CKRecord) {}
    func allSyncIDs() -> [SyncID] { [] }
    func resetAllSystemFields() {}
}
