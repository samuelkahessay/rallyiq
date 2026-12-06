import Testing
import CloudKit
@testable import SyncKit

@Test func recordNameJoinsTypeAndID() {
    let id = SyncID(recordType: "Measurement", id: "abc-123")
    #expect(id.recordName == "Measurement_abc-123")
}

@Test func parsesRecordNameSplittingOnFirstUnderscore() {
    let id = SyncID(recordName: "Note_custom_underscore-id")
    #expect(id?.recordType == "Note")
    #expect(id?.id == "custom_underscore-id")
}

@Test func rejectsMalformedRecordNames() {
    #expect(SyncID(recordName: "NoUnderscore") == nil)
    #expect(SyncID(recordName: "_missingType") == nil)
    #expect(SyncID(recordName: "MissingID_") == nil)
}

@Test func roundTripsThroughCKRecordID() {
    let zone = CKRecordZone.ID(zoneName: "TestZone")
    let id = SyncID(recordType: "Tag", id: "custom-1")
    let recordID = id.recordID(in: zone)
    #expect(recordID.zoneID == zone)
    #expect(SyncID(recordName: recordID.recordName) == id)
}
