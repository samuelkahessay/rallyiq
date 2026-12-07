import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
@testable import RallyIQ

/// Reads recorded clips for the replay tests: JPEG frames as camera buffers, and the hand-measured
/// court landmarks in a clip's `cal.json`.
enum ReplayFrames {
    /// A JPEG decoded into an IOSurface-backed 32BGRA buffer, the format `LiveCamera` asks
    /// AVCapture for. The decoded bytes are copied unconverted (the context uses the image's own
    /// colour space) and the buffer carries the colour tags `colour` names.
    static func cameraPixelBuffer(contentsOf url: URL, colour: ReplayFrameColour) throws -> CVPixelBuffer {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
            throw ReplayFrameError.unreadableFrame(url.lastPathComponent)
        }
        var created: CVPixelBuffer?
        let attributes: [String: Any] = [kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any]()]
        guard CVPixelBufferCreate(nil, image.width, image.height, kCVPixelFormatType_32BGRA,
                                  attributes as CFDictionary, &created) == kCVReturnSuccess,
              let buffer = created else {
            throw ReplayFrameError.unreadableFrame(url.lastPathComponent)
        }
        CVPixelBufferLockBaseAddress(buffer, [])
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
        guard let context = CGContext(
            data: CVPixelBufferGetBaseAddress(buffer),
            width: image.width,
            height: image.height,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(buffer),
            space: image.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        ) else {
            throw ReplayFrameError.unreadableFrame(url.lastPathComponent)
        }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        colour.tag(buffer)
        return buffer
    }

    /// The `landmarks_px` of a clip's `cal.json`.
    static func landmarks(inCalibrationAt url: URL) throws -> [CalibrationLandmark: CourtPoint] {
        let data = try Data(contentsOf: url)
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let landmarks = json["landmarks_px"] as? [String: Any] else {
            throw ReplayFrameError.badCalibration(url.deletingLastPathComponent().lastPathComponent)
        }
        var truth: [CalibrationLandmark: CourtPoint] = [:]
        for (key, value) in landmarks {
            guard let landmark = CalibrationLandmark(rawValue: key),
                  let point = value as? [Double], point.count == 2 else { continue }
            truth[landmark] = CourtPoint(x: point[0], y: point[1])
        }
        return truth
    }
}

/// The colour tags a replayed frame carries, standing in for the tags AVCapture attaches.
enum ReplayFrameColour: String {
    case rec709 = "709"
    case sRGB = "srgb"
    case displayP3 = "p3"
    case none

    init(_ raw: String) throws {
        guard let value = ReplayFrameColour(rawValue: raw) else { throw ReplayFrameError.unknownColour(raw) }
        self = value
    }

    func tag(_ buffer: CVPixelBuffer) {
        let primaries: CFString
        let transfer: CFString
        switch self {
        case .none:
            return
        case .rec709:
            primaries = kCVImageBufferColorPrimaries_ITU_R_709_2
            transfer = kCVImageBufferTransferFunction_ITU_R_709_2
        case .sRGB:
            primaries = kCVImageBufferColorPrimaries_ITU_R_709_2
            transfer = kCVImageBufferTransferFunction_sRGB
        case .displayP3:
            primaries = kCVImageBufferColorPrimaries_P3_D65
            transfer = kCVImageBufferTransferFunction_sRGB
        }
        CVBufferSetAttachment(buffer, kCVImageBufferColorPrimariesKey, primaries, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferTransferFunctionKey, transfer, .shouldPropagate)
        CVBufferSetAttachment(buffer, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2, .shouldPropagate)
    }
}

enum ReplayFrameError: Error {
    case unreadableFrame(String)
    case unknownColour(String)
    case badCalibration(String)
}
