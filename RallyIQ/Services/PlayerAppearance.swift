import CoreGraphics
import Foundation

// Appearance evidence for telling the two Players apart when position alone is ambiguous.
//
// Everything in this file is pure: it turns colour samples into a signature and compares two
// signatures. Reading pixels lives in `PlayerAppearanceExtractor`. The signature is built from
// the shirt and the upper legs only, never from a face (docs/adr/0005), and it is held in memory
// for the Session only; nothing here is persisted.

/// One colour sample, gamma-encoded RGB in 0...1.
struct AppearanceColorSample: Equatable, Sendable {
    var red: Float
    var green: Float
    var blue: Float
}

/// Frame-wide colour statistics used to cancel the lighting before a sample is binned.
///
/// Chromaticity is taken as log-ratios `ln(R/G)` and `ln(B/G)`. A change of exposure scales all
/// three channels and cancels in the ratios. A change of white balance multiplies R and B by a
/// constant gain, which adds a constant to both log-ratios. Subtracting the frame's own mean
/// log-ratios removes that constant. The same idea applied to luminance gives a lightness
/// relative to the frame, so a shirt keeps its "lighter than the scene" or "darker than the
/// scene" meaning when the court's lighting changes between the front and the back, or when the
/// phone films through glass.
struct FrameColorReference: Equatable, Sendable {
    var meanLogRedOverGreen: Float
    var meanLogBlueOverGreen: Float
    var meanLuminance: Float

    static let neutral = FrameColorReference(meanLogRedOverGreen: 0, meanLogBlueOverGreen: 0, meanLuminance: 0.5)

    init(meanLogRedOverGreen: Float, meanLogBlueOverGreen: Float, meanLuminance: Float) {
        self.meanLogRedOverGreen = meanLogRedOverGreen
        self.meanLogBlueOverGreen = meanLogBlueOverGreen
        self.meanLuminance = meanLuminance
    }

    /// Mean statistics of `samples`; `.neutral` when there are none.
    init(samples: [AppearanceColorSample]) {
        guard !samples.isEmpty else {
            self = .neutral
            return
        }
        var logRG: Float = 0
        var logBG: Float = 0
        var luminance: Float = 0
        for sample in samples {
            let channels = AppearanceChannels(sample)
            logRG += channels.logRedOverGreen
            logBG += channels.logBlueOverGreen
            luminance += channels.luminance
        }
        let count = Float(samples.count)
        self.init(
            meanLogRedOverGreen: logRG / count,
            meanLogBlueOverGreen: logBG / count,
            meanLuminance: max(luminance / count, AppearanceChannels.luminanceFloor)
        )
    }
}

/// A sample reduced to the quantities the histogram bins on.
struct AppearanceChannels {
    static let channelFloor: Float = 0.03
    static let luminanceFloor: Float = 0.01

    var logRedOverGreen: Float
    var logBlueOverGreen: Float
    var luminance: Float

    init(_ sample: AppearanceColorSample) {
        let red = max(sample.red, Self.channelFloor)
        let green = max(sample.green, Self.channelFloor)
        let blue = max(sample.blue, Self.channelFloor)
        logRedOverGreen = log(red / green)
        logBlueOverGreen = log(blue / green)
        luminance = max(0.299 * sample.red + 0.587 * sample.green + 0.114 * sample.blue, Self.luminanceFloor)
    }
}

/// Clothing-colour signature of one Player.
///
/// Data shape: two normalised histograms, one for the torso (shirt) and one for the upper legs
/// (shorts or skirt), each with `binCount` bins that sum to 1. An empty array means that region
/// could not be sampled on this frame.
///
/// Bins, per region:
/// - 0..<16: chromatic pixels. 8 hue sectors on the reference-corrected log-chromaticity plane,
///   times 2 saturation levels (moderate, strong). Index `hue * 2 + saturation`.
/// - 16..<21: achromatic pixels (white, grey, black clothing), 5 lightness levels at
///   `log2(luminance / frameLuminance)` = -2, -1, 0, +1, +2.
///
/// Pixels are split between chromatic and achromatic by a smooth ramp on saturation and spread
/// over neighbouring bins by linear weights, so a small lighting shift moves mass a little instead
/// of flipping a hard bin edge.
struct PlayerAppearanceSignature: Equatable, Sendable {
    static let hueSectors = 8
    static let saturationLevels = 2
    static let chromaticBinCount = hueSectors * saturationLevels
    static let lightnessLevels = 5
    static let binCount = chromaticBinCount + lightnessLevels

    /// Weight of each region in `distance(to:)`. The shirt is larger and less often hidden by the
    /// other Player than the legs.
    static let torsoWeight = 0.6
    static let legsWeight = 0.4

    var torso: [Float]
    var legs: [Float]

    init(torso: [Float], legs: [Float]) {
        self.torso = torso
        self.legs = legs
    }

    /// Builds a signature from the samples of each region. A region with no samples stays empty.
    init(
        torsoSamples: [AppearanceColorSample],
        legSamples: [AppearanceColorSample],
        reference: FrameColorReference
    ) {
        self.init(
            torso: Self.histogram(of: torsoSamples, reference: reference),
            legs: Self.histogram(of: legSamples, reference: reference)
        )
    }

    var hasEvidence: Bool {
        !torso.isEmpty || !legs.isEmpty
    }

    /// Weighted Hellinger distance in 0...1 over the regions both signatures have. Nil when they
    /// share none, which callers treat as "no appearance evidence".
    func distance(to other: PlayerAppearanceSignature) -> Double? {
        var total = 0.0
        var weight = 0.0
        if let torso = Self.hellinger(torso, other.torso) {
            total += Self.torsoWeight * torso
            weight += Self.torsoWeight
        }
        if let legs = Self.hellinger(legs, other.legs) {
            total += Self.legsWeight * legs
            weight += Self.legsWeight
        }
        return weight > 0 ? total / weight : nil
    }

    /// This signature moved `rate` (0...1) of the way toward `observation`. A region this one
    /// lacks is taken from the observation whole.
    func blended(toward observation: PlayerAppearanceSignature, rate: Double) -> PlayerAppearanceSignature {
        let clamped = Float(min(max(rate, 0), 1))
        return PlayerAppearanceSignature(
            torso: Self.blend(torso, observation.torso, rate: clamped),
            legs: Self.blend(legs, observation.legs, rate: clamped)
        )
    }

    private static func blend(_ current: [Float], _ observed: [Float], rate: Float) -> [Float] {
        guard !observed.isEmpty else { return current }
        guard current.count == observed.count else { return observed }
        return zip(current, observed).map { $0 * (1 - rate) + $1 * rate }
    }

    private static func hellinger(_ lhs: [Float], _ rhs: [Float]) -> Double? {
        guard !lhs.isEmpty, lhs.count == rhs.count else { return nil }
        var coefficient = 0.0
        for index in lhs.indices {
            coefficient += Double((lhs[index] * rhs[index]).squareRoot())
        }
        return max(0, 1 - coefficient).squareRoot()
    }

    private static func histogram(of samples: [AppearanceColorSample], reference: FrameColorReference) -> [Float] {
        guard !samples.isEmpty else { return [] }
        var bins = [Float](repeating: 0, count: binCount)
        for sample in samples {
            accumulate(AppearanceChannels(sample), reference: reference, into: &bins)
        }
        let total = bins.reduce(0, +)
        guard total > 0 else { return [] }
        return bins.map { $0 / total }
    }

    private static func accumulate(_ channels: AppearanceChannels, reference: FrameColorReference, into bins: inout [Float]) {
        let u = channels.logRedOverGreen - reference.meanLogRedOverGreen
        let v = channels.logBlueOverGreen - reference.meanLogBlueOverGreen
        let saturation = (u * u + v * v).squareRoot()
        let chromatic = smoothstep(saturation, 0.12, 0.30)

        if chromatic > 0 {
            let strong = smoothstep(saturation, 0.45, 0.9)
            let angle = atan2(v, u)
            let position = (angle + .pi) / (2 * .pi) * Float(hueSectors)
            let lower = Int(position.rounded(.down))
            let fraction = position - Float(lower)
            let first = ((lower % hueSectors) + hueSectors) % hueSectors
            let second = (first + 1) % hueSectors
            for (hue, hueWeight) in [(first, 1 - fraction), (second, fraction)] {
                bins[hue * saturationLevels] += chromatic * (1 - strong) * hueWeight
                bins[hue * saturationLevels + 1] += chromatic * strong * hueWeight
            }
        }

        let achromatic = 1 - chromatic
        if achromatic > 0 {
            let relative = log2(channels.luminance / max(reference.meanLuminance, AppearanceChannels.luminanceFloor))
            let position = min(max(relative, -2), 2) + 2
            let lower = min(Int(position.rounded(.down)), lightnessLevels - 2)
            let fraction = position - Float(lower)
            bins[chromaticBinCount + lower] += achromatic * (1 - fraction)
            bins[chromaticBinCount + lower + 1] += achromatic * fraction
        }
    }

    private static func smoothstep(_ value: Float, _ low: Float, _ high: Float) -> Float {
        let t = min(max((value - low) / (high - low), 0), 1)
        return t * t * (3 - 2 * t)
    }
}

/// The body regions a signature is sampled from, in normalised image coordinates (0...1, origin
/// top-left), derived from a body pose. Both regions lie strictly below the shoulder line, so the
/// head and face are never sampled.
struct PlayerAppearanceRegions: Equatable, Sendable {
    var torso: CGRect?
    var legs: CGRect?

    private static let minimumJointConfidence = 0.3

    init(torso: CGRect?, legs: CGRect?) {
        self.torso = torso
        self.legs = legs
    }

    init(pose: CourtPlayerPose) {
        let shoulders = Self.confident([.leftShoulder, .rightShoulder], in: pose)
        let hips = Self.confident([.leftHip, .rightHip], in: pose)
        let knees = Self.confident([.leftKnee, .rightKnee], in: pose)

        var torso: CGRect?
        var hipLine: Double?
        var hipSpan = 0.0
        if !shoulders.isEmpty, !hips.isEmpty {
            let shoulderY = Self.mean(shoulders.map(\.y))
            let hipY = Self.mean(hips.map(\.y))
            hipLine = hipY
            let length = hipY - shoulderY
            if length > 0.01 {
                let centerX = Self.mean((shoulders + hips).map(\.x))
                hipSpan = Self.span(hips.map(\.x))
                let breadth = max(Self.span(shoulders.map(\.x)), hipSpan)
                // Inset from the shoulder line and the hip line, and from the arms either side.
                let halfWidth = max(breadth * 0.35, length * 0.18)
                torso = Self.rect(
                    minX: centerX - halfWidth, maxX: centerX + halfWidth,
                    minY: shoulderY + length * 0.2, maxY: hipY - length * 0.05
                )
            }
        }

        var legs: CGRect?
        if let hipLine, !knees.isEmpty {
            let kneeY = Self.mean(knees.map(\.y))
            let length = kneeY - hipLine
            if length > 0.01 {
                let centerX = Self.mean((hips + knees).map(\.x))
                let halfWidth = max(hipSpan * 0.6, length * 0.3)
                legs = Self.rect(
                    minX: centerX - halfWidth, maxX: centerX + halfWidth,
                    minY: hipLine + length * 0.1, maxY: kneeY - length * 0.05
                )
            }
        }

        self.init(torso: torso, legs: legs)
    }

    private static func confident(_ names: [SwingBodyJoint], in pose: CourtPlayerPose) -> [JointPoint] {
        names.compactMap { name in
            guard let joint = pose.joints[name], joint.confidence >= minimumJointConfidence else { return nil }
            return joint
        }
    }

    private static func mean(_ values: [Double]) -> Double {
        values.reduce(0, +) / Double(values.count)
    }

    private static func span(_ values: [Double]) -> Double {
        guard let low = values.min(), let high = values.max() else { return 0 }
        return high - low
    }

    private static func rect(minX: Double, maxX: Double, minY: Double, maxY: Double) -> CGRect? {
        let x0 = min(max(minX, 0), 1)
        let x1 = min(max(maxX, 0), 1)
        let y0 = min(max(minY, 0), 1)
        let y1 = min(max(maxY, 0), 1)
        guard x1 - x0 > 0.002, y1 - y0 > 0.002 else { return nil }
        return CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0)
    }
}
