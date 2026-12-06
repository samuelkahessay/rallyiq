import Foundation

enum DeviationScorer {
    static func severity(value: Double, benchmark b: Benchmark) -> Double {
        let t = max(b.tolerance, 1e-9)
        switch b.direction {
        case .lower:  return min(max((value - b.good) / t, 0), 1)
        case .higher: return min(max((b.good - value) / t, 0), 1)
        case .band:
            let hi = b.goodHigh ?? b.good
            if value >= b.good && value <= hi { return 0 }
            let edge = value < b.good ? (b.good - value) : (value - hi)
            return min(max(edge / t, 0), 1)
        }
    }
}
