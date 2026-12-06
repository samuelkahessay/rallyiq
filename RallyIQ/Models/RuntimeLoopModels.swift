import Foundation

enum SignalFamily: String, Codable, Equatable, Sendable { case court, swing, derivable }
enum SignalSource: String, Codable, Equatable, Sendable { case onDevice }
enum BenchmarkDirection: String, Codable, Equatable, Sendable { case lower, higher, band }

struct Benchmark: Codable, Equatable, Sendable {
    var good: Double
    var tolerance: Double
    var direction: BenchmarkDirection
    var goodHigh: Double?
    enum CodingKeys: String, CodingKey { case good, tolerance, direction, goodHigh = "good_high" }
}

struct SignalReading: Codable, Equatable, Sendable {
    var signalId: String
    var value: Double
    var unit: String
    var family: SignalFamily
    var confidence: Double
    var source: SignalSource
}

struct Finding: Codable, Equatable, Sendable {
    var reading: SignalReading
    var benchmark: Benchmark
    var severity: Double
    var rankScore: Double
    var conceptID: String
}

struct SignalConceptRule: Codable, Equatable, Sendable {
    var signalId: String
    var family: SignalFamily
    var benchmark: Benchmark
    var unit: String
    var primaryConceptID: String
    var alternateConceptIDs: [String]
    var weight: Double
    enum CodingKeys: String, CodingKey {
        case signalId = "signal_id", family, benchmark, unit
        case primaryConceptID = "primary_concept_id"
        case alternateConceptIDs = "alternate_concept_ids"
        case weight
    }
}
