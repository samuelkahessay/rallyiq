import XCTest
@testable import RallyIQ

final class DeviationScorerTests: XCTestCase {
    func testLowerDirection() {
        let b = Benchmark(good: 1.2, tolerance: 0.8, direction: .lower, goodHigh: nil)
        XCTAssertEqual(DeviationScorer.severity(value: 1.0, benchmark: b), 0.0)      // better than good
        XCTAssertEqual(DeviationScorer.severity(value: 1.6, benchmark: b), 0.5, accuracy: 1e-9)
        XCTAssertEqual(DeviationScorer.severity(value: 5.0, benchmark: b), 1.0)      // clamped
    }
    func testHigherDirection() {
        let b = Benchmark(good: 0.5, tolerance: 0.3, direction: .higher, goodHigh: nil)
        XCTAssertEqual(DeviationScorer.severity(value: 0.6, benchmark: b), 0.0)
        XCTAssertEqual(DeviationScorer.severity(value: 0.35, benchmark: b), 0.5, accuracy: 1e-9)
    }
    func testBandDirection() {
        let b = Benchmark(good: 0.4, tolerance: 0.2, direction: .band, goodHigh: 0.6)
        XCTAssertEqual(DeviationScorer.severity(value: 0.5, benchmark: b), 0.0)   // in band
        XCTAssertEqual(DeviationScorer.severity(value: 0.3, benchmark: b), 0.5, accuracy: 1e-9)
        XCTAssertEqual(DeviationScorer.severity(value: 0.7, benchmark: b), 0.5, accuracy: 1e-9)
    }
}
