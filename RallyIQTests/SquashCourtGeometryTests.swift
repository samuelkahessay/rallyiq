import XCTest
@testable import RallyIQ

final class SquashCourtGeometryTests: XCTestCase {
    func testDerivedLandmarksMirrorPythonCourtGeometry() throws {
        let frontLeft = SIMD3<Float>(-3.20, 0, 0)
        let frontRight = SIMD3<Float>(3.20, 0, 0)
        let floorNormal = SIMD3<Float>(0, 1, 0)

        let landmarks = SquashCourtGeometry.derivedLandmarks(
            frontLeft: frontLeft,
            frontRight: frontRight,
            floorNormal: floorNormal
        )

        XCTAssertEqual(landmarks.count, CalibrationLandmark.allCases.count)
        assertVector(try XCTUnwrap(landmarks[.frontLeft]), equals: SIMD3<Float>(-3.20, 0, 0))
        assertVector(try XCTUnwrap(landmarks[.frontRight]), equals: SIMD3<Float>(3.20, 0, 0))
        assertVector(try XCTUnwrap(landmarks[.shortLeftWall]), equals: SIMD3<Float>(-3.20, 0, -5.465))
        assertVector(try XCTUnwrap(landmarks[.shortLeftOuter]), equals: SIMD3<Float>(-1.575, 0, -5.465))
        assertVector(try XCTUnwrap(landmarks[.tPoint]), equals: SIMD3<Float>(0, 0, -5.465))
        assertVector(try XCTUnwrap(landmarks[.shortRightOuter]), equals: SIMD3<Float>(1.575, 0, -5.465))
        assertVector(try XCTUnwrap(landmarks[.shortRightWall]), equals: SIMD3<Float>(3.20, 0, -5.465))
        assertVector(try XCTUnwrap(landmarks[.serviceLeftRear]), equals: SIMD3<Float>(-1.575, 0, -7.115))
        assertVector(try XCTUnwrap(landmarks[.serviceCenterRear]), equals: SIMD3<Float>(0, 0, -7.115))
        assertVector(try XCTUnwrap(landmarks[.serviceRightRear]), equals: SIMD3<Float>(1.575, 0, -7.115))
    }

    func testCornerSeparationErrorUsesPythonCourtWidth() {
        let frontLeft = SIMD3<Float>(-3.20, 0, 0)
        let frontRight = SIMD3<Float>(3.20, 0, 0)
        let tooWide = SIMD3<Float>(3.45, 0, 0)

        XCTAssertEqual(SquashCourtGeometry.cornerSeparationError(frontLeft, frontRight), 0, accuracy: 0.001)
        XCTAssertEqual(SquashCourtGeometry.cornerSeparationError(frontLeft, tooWide), 0.25, accuracy: 0.001)
    }

    private func assertVector(
        _ actual: SIMD3<Float>,
        equals expected: SIMD3<Float>,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(actual.x, expected.x, accuracy: 0.001, file: file, line: line)
        XCTAssertEqual(actual.y, expected.y, accuracy: 0.001, file: file, line: line)
        XCTAssertEqual(actual.z, expected.z, accuracy: 0.001, file: file, line: line)
    }
}
