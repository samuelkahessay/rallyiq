import Foundation
import simd

/// A straight court marking, endpoints in court meters, to project for the live overlay.
struct CourtLineSegment: Sendable, Equatable {
    let start: SIMD2<Float>
    let end: SIMD2<Float>
}

enum SquashCourtGeometry {
    static let courtWidthM: Float = 6.40
    static let courtLengthM: Float = 9.75
    static let shortLineFromFrontM: Float = 5.44
    static let serviceBoxSideM: Float = 1.60
    static let serviceLineFromFrontM: Float = shortLineFromFrontM + serviceBoxSideM

    private static let landmarkCourtPointsM: [CalibrationLandmark: SIMD2<Float>] = [
        .frontLeft: SIMD2<Float>(0, 0),
        .frontRight: SIMD2<Float>(courtWidthM, 0),
        .shortLeftWall: SIMD2<Float>(0, shortLineFromFrontM),
        .shortLeftOuter: SIMD2<Float>(serviceBoxSideM, shortLineFromFrontM),
        .tPoint: SIMD2<Float>(courtWidthM / 2, shortLineFromFrontM),
        .shortRightOuter: SIMD2<Float>(courtWidthM - serviceBoxSideM, shortLineFromFrontM),
        .shortRightWall: SIMD2<Float>(courtWidthM, shortLineFromFrontM),
        .serviceLeftRear: SIMD2<Float>(serviceBoxSideM, serviceLineFromFrontM),
        .serviceCenterRear: SIMD2<Float>(courtWidthM / 2, serviceLineFromFrontM),
        .serviceRightRear: SIMD2<Float>(courtWidthM - serviceBoxSideM, serviceLineFromFrontM)
    ]

    /// Court-space coordinate (meters) for a calibration landmark, used to fit the homography
    /// (`CourtHomographySolver`) and to project the court model for the live overlay.
    static func courtMeters(for landmark: CalibrationLandmark) -> SIMD2<Float>? {
        landmarkCourtPointsM[landmark]
    }

    /// The T (intersection of the short line and the half-court line), in court meters.
    static let tPointM = SIMD2<Float>(courtWidthM / 2, shortLineFromFrontM)

    /// Painted court markings (court meters) to project onto the camera for the overlay. The
    /// front half (y ≤ serviceLineFromFrontM) is directly constrained by the fitted landmarks;
    /// the back lines are extrapolated by the same homography.
    static let courtLines: [CourtLineSegment] = {
        let w = courtWidthM, l = courtLengthM
        let shortY = shortLineFromFrontM, svcY = serviceLineFromFrontM
        let leftBox = serviceBoxSideM, rightBox = courtWidthM - serviceBoxSideM
        func seg(_ ax: Float, _ ay: Float, _ bx: Float, _ by: Float) -> CourtLineSegment {
            CourtLineSegment(start: SIMD2(ax, ay), end: SIMD2(bx, by))
        }
        return [
            seg(0, 0, w, 0),          // front (front-wall base)
            seg(0, l, w, l),          // back
            seg(0, 0, 0, l),          // left side
            seg(w, 0, w, l),          // right side
            seg(0, shortY, w, shortY),          // short line
            seg(w / 2, shortY, w / 2, l),       // half-court (center) line: T → back wall
            seg(leftBox, shortY, leftBox, svcY),   // left service box (inner)
            seg(0, svcY, leftBox, svcY),           // left service line
            seg(rightBox, shortY, rightBox, svcY), // right service box (inner)
            seg(rightBox, svcY, w, svcY)           // right service line
        ]
    }()

    static func derivedLandmarks(
        frontLeft pFL: SIMD3<Float>,
        frontRight pFR: SIMD3<Float>,
        floorNormal n: SIMD3<Float>
    ) -> [CalibrationLandmark: SIMD3<Float>] {
        let courtX = normalized(pFR - pFL)
        let courtForward = normalized(simd_cross(normalized(n), courtX))

        return Dictionary(uniqueKeysWithValues: CalibrationLandmark.allCases.compactMap { landmark in
            guard let courtPoint = landmarkCourtPointsM[landmark] else {
                return nil
            }
            let worldPoint = pFL + courtX * courtPoint.x + courtForward * courtPoint.y
            return (landmark, worldPoint)
        })
    }

    static func cornerSeparationError(_ pFL: SIMD3<Float>, _ pFR: SIMD3<Float>) -> Float {
        simd_length(pFR - pFL) - courtWidthM
    }

    private static func normalized(_ vector: SIMD3<Float>) -> SIMD3<Float> {
        let length = simd_length(vector)
        guard length > 0 else {
            return SIMD3<Float>(0, 0, 0)
        }
        return vector / length
    }
}
