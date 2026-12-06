import XCTest
@testable import RallyIQ

@MainActor
final class SyncSidecarTests: XCTestCase {

    // MARK: - Set/get round-trip

    func testSetModifiedAtThenEntryReturnsMatchingModifiedAt() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)
        let modifiedAt = Date(timeIntervalSince1970: 1_700_000_000)

        sidecar.setModifiedAt(modifiedAt, for: "record-1")

        XCTAssertEqual(sidecar.entry(for: "record-1")?.modifiedAt, modifiedAt)
    }

    func testSetSystemFieldsThenEntryReturnsMatchingSystemFields() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)
        let systemFields = Data("fake-system-fields".utf8)

        sidecar.setSystemFields(systemFields, for: "record-1")

        XCTAssertEqual(sidecar.entry(for: "record-1")?.systemFields, systemFields)
    }

    func testSetSystemFieldsPreservesPreviouslySetModifiedAt() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)
        let modifiedAt = Date(timeIntervalSince1970: 1_700_000_000)
        let systemFields = Data("fake-system-fields".utf8)

        sidecar.setModifiedAt(modifiedAt, for: "record-1")
        sidecar.setSystemFields(systemFields, for: "record-1")

        let entry = sidecar.entry(for: "record-1")
        XCTAssertEqual(entry?.modifiedAt, modifiedAt)
        XCTAssertEqual(entry?.systemFields, systemFields)
    }

    func testSetModifiedAtPreservesPreviouslySetSystemFields() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)
        let systemFields = Data("fake-system-fields".utf8)
        let modifiedAt = Date(timeIntervalSince1970: 1_700_000_000)

        sidecar.setSystemFields(systemFields, for: "record-1")
        sidecar.setModifiedAt(modifiedAt, for: "record-1")

        let entry = sidecar.entry(for: "record-1")
        XCTAssertEqual(entry?.systemFields, systemFields)
        XCTAssertEqual(entry?.modifiedAt, modifiedAt)
    }

    func testEntryForUnknownRecordNameReturnsNil() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)

        XCTAssertNil(sidecar.entry(for: "unknown-record"))
    }

    // MARK: - Persistence across instances

    func testEntryPersistsAcrossSeparateSidecarInstances() {
        let rootURL = makeTemporaryDirectory()
        let modifiedAt = Date(timeIntervalSince1970: 1_700_000_000)
        let systemFields = Data("fake-system-fields".utf8)

        let first = SyncSidecar(rootDirectory: rootURL)
        first.setModifiedAt(modifiedAt, for: "record-1")
        first.setSystemFields(systemFields, for: "record-1")

        let second = SyncSidecar(rootDirectory: rootURL)
        let entry = second.entry(for: "record-1")
        XCTAssertEqual(entry?.modifiedAt, modifiedAt)
        XCTAssertEqual(entry?.systemFields, systemFields)
    }

    func testSidecarPersistsToExpectedFileLocation() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)

        sidecar.setModifiedAt(Date(timeIntervalSince1970: 1_700_000_000), for: "record-1")

        let expectedURL = rootURL.appending(path: "sync-sidecar.json")
        XCTAssertTrue(FileManager.default.fileExists(atPath: expectedURL.path))
    }

    func testAllRecordNamesPersistsAcrossInstances() {
        let rootURL = makeTemporaryDirectory()
        let first = SyncSidecar(rootDirectory: rootURL)
        first.setModifiedAt(Date(timeIntervalSince1970: 1), for: "record-1")
        first.setModifiedAt(Date(timeIntervalSince1970: 2), for: "record-2")

        let second = SyncSidecar(rootDirectory: rootURL)

        XCTAssertEqual(Set(second.allRecordNames()), ["record-1", "record-2"])
    }

    // MARK: - allRecordNames

    func testAllRecordNamesEmptyWhenNoEntries() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)

        XCTAssertEqual(sidecar.allRecordNames(), [])
    }

    func testAllRecordNamesReflectsSetEntries() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)

        sidecar.setModifiedAt(Date(timeIntervalSince1970: 1), for: "record-1")
        sidecar.setModifiedAt(Date(timeIntervalSince1970: 2), for: "record-2")

        XCTAssertEqual(Set(sidecar.allRecordNames()), ["record-1", "record-2"])
    }

    // MARK: - Remove semantics

    func testRemoveDeletesEntry() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)
        sidecar.setModifiedAt(Date(timeIntervalSince1970: 1_700_000_000), for: "record-1")

        sidecar.remove(for: "record-1")

        XCTAssertNil(sidecar.entry(for: "record-1"))
        XCTAssertEqual(sidecar.allRecordNames(), [])
    }

    func testRemovePersistsAcrossInstances() {
        let rootURL = makeTemporaryDirectory()
        let first = SyncSidecar(rootDirectory: rootURL)
        first.setModifiedAt(Date(timeIntervalSince1970: 1_700_000_000), for: "record-1")
        first.remove(for: "record-1")

        let second = SyncSidecar(rootDirectory: rootURL)

        XCTAssertNil(second.entry(for: "record-1"))
    }

    func testRemoveUnknownRecordNameIsANoop() {
        let rootURL = makeTemporaryDirectory()
        let sidecar = SyncSidecar(rootDirectory: rootURL)
        sidecar.setModifiedAt(Date(timeIntervalSince1970: 1), for: "record-1")

        sidecar.remove(for: "does-not-exist")

        XCTAssertEqual(sidecar.allRecordNames(), ["record-1"])
    }

    // MARK: - Corrupt-file recovery

    func testCorruptSidecarFileRecoversToEmptyMap() throws {
        let rootURL = makeTemporaryDirectory()
        let sidecarURL = rootURL.appending(path: "sync-sidecar.json")
        try Data("not valid json { garbage".utf8).write(to: sidecarURL)

        let sidecar = SyncSidecar(rootDirectory: rootURL)

        XCTAssertEqual(sidecar.allRecordNames(), [])
        XCTAssertNil(sidecar.entry(for: "record-1"))
    }

    func testCorruptSidecarFilePreservedAsCorruptExtension() throws {
        let rootURL = makeTemporaryDirectory()
        let sidecarURL = rootURL.appending(path: "sync-sidecar.json")
        let garbageData = Data("not valid json { garbage".utf8)
        try garbageData.write(to: sidecarURL)

        _ = SyncSidecar(rootDirectory: rootURL)

        let corruptURL = rootURL.appending(path: "sync-sidecar.json.corrupt")
        XCTAssertTrue(FileManager.default.fileExists(atPath: corruptURL.path))
        XCTAssertEqual(try Data(contentsOf: corruptURL), garbageData)
        XCTAssertFalse(FileManager.default.fileExists(atPath: sidecarURL.path))
    }

    func testCorruptSidecarFileOverwritesPriorCorruptFile() throws {
        let rootURL = makeTemporaryDirectory()
        let sidecarURL = rootURL.appending(path: "sync-sidecar.json")
        let corruptURL = rootURL.appending(path: "sync-sidecar.json.corrupt")
        try Data("stale corrupt bytes".utf8).write(to: corruptURL)
        let freshGarbage = Data("fresh garbage bytes".utf8)
        try freshGarbage.write(to: sidecarURL)

        _ = SyncSidecar(rootDirectory: rootURL)

        XCTAssertEqual(try Data(contentsOf: corruptURL), freshGarbage)
    }

    func testSidecarRemainsUsableAfterCorruptFileRecovery() throws {
        let rootURL = makeTemporaryDirectory()
        let sidecarURL = rootURL.appending(path: "sync-sidecar.json")
        try Data("not valid json { garbage".utf8).write(to: sidecarURL)

        let sidecar = SyncSidecar(rootDirectory: rootURL)
        let modifiedAt = Date(timeIntervalSince1970: 1_700_000_000)
        sidecar.setModifiedAt(modifiedAt, for: "record-1")

        XCTAssertEqual(sidecar.entry(for: "record-1")?.modifiedAt, modifiedAt)

        let reloaded = SyncSidecar(rootDirectory: rootURL)
        XCTAssertEqual(reloaded.entry(for: "record-1")?.modifiedAt, modifiedAt)
    }

    func testMissingSidecarFileStartsEmptyWithoutCreatingCorruptFile() {
        let rootURL = makeTemporaryDirectory()

        let sidecar = SyncSidecar(rootDirectory: rootURL)

        XCTAssertEqual(sidecar.allRecordNames(), [])
        let corruptURL = rootURL.appending(path: "sync-sidecar.json.corrupt")
        XCTAssertFalse(FileManager.default.fileExists(atPath: corruptURL.path))
    }
}
