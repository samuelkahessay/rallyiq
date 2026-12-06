/// Per-app sync settings: the CloudKit container and the record zone the app syncs into.
public struct SyncConfiguration: Sendable {
    public let containerIdentifier: String
    public let zoneName: String

    public init(containerIdentifier: String, zoneName: String) {
        self.containerIdentifier = containerIdentifier
        self.zoneName = zoneName
    }
}
