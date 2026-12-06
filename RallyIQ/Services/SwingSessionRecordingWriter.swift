@preconcurrency import AVFoundation
import CoreVideo
import Foundation

/// Writes the full Swing Studio practice session to a single H.264 MOV. Video-only (no
/// audio input → no microphone prompt). Exposes `firstVideoPresentationTime` so pose
/// timestamps can be expressed relative to the start of the file for frame-accurate replay
/// overlays.
final class SwingSessionRecordingWriter: @unchecked Sendable {
    private let outputURL: URL
    private let queue = DispatchQueue(label: "dev.skahessay.rallyiq.swing-studio-writer")

    private var assetWriter: AVAssetWriter?
    private var videoInput: AVAssetWriterInput?
    private var pixelBufferAdaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var didStartSession = false
    private var didFinish = false
    private var setupError: Error?
    private(set) var firstVideoPresentationTime: CMTime?

    init(outputURL: URL) {
        self.outputURL = outputURL
    }

    @discardableResult
    func appendVideoFrame(pixelBuffer: CVPixelBuffer, presentationTime: CMTime) -> Bool {
        queue.sync {
            guard !didFinish, setupError == nil else { return false }
            do {
                if assetWriter == nil {
                    try configureWriter(pixelBuffer: pixelBuffer)
                }
                guard let assetWriter, let videoInput, let pixelBufferAdaptor else { return false }

                if !didStartSession {
                    guard assetWriter.startWriting() else {
                        throw assetWriter.error ?? SwingRecordingWriterError.startFailed
                    }
                    assetWriter.startSession(atSourceTime: presentationTime)
                    firstVideoPresentationTime = presentationTime
                    didStartSession = true
                }

                guard videoInput.isReadyForMoreMediaData else { return false }
                return pixelBufferAdaptor.append(pixelBuffer, withPresentationTime: presentationTime)
            } catch {
                setupError = error
                return false
            }
        }
    }

    func finish() async throws -> URL {
        try await withCheckedThrowingContinuation { continuation in
            queue.async {
                do {
                    if let setupError = self.setupError { throw setupError }
                    guard let assetWriter = self.assetWriter, self.didStartSession else {
                        throw SwingRecordingWriterError.noVideoFramesWritten
                    }
                    self.didFinish = true
                    self.videoInput?.markAsFinished()
                    let outputURL = self.outputURL
                    assetWriter.finishWriting {
                        if self.assetWriter?.status == .completed {
                            continuation.resume(returning: outputURL)
                        } else {
                            continuation.resume(throwing: self.assetWriter?.error ?? SwingRecordingWriterError.finishFailed)
                        }
                    }
                } catch {
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    private func configureWriter(pixelBuffer: CVPixelBuffer) throws {
        if FileManager.default.fileExists(atPath: outputURL.path) {
            try FileManager.default.removeItem(at: outputURL)
        }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        let writer = try AVAssetWriter(outputURL: outputURL, fileType: .mov)
        let videoSettings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.h264,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [
                AVVideoAverageBitRateKey: 12_000_000,
                AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel
            ]
        ]
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: videoSettings)
        input.expectsMediaDataInRealTime = true
        input.transform = .identity

        let pixelAttributes: [String: Any] = [
            kCVPixelBufferPixelFormatTypeKey as String: CVPixelBufferGetPixelFormatType(pixelBuffer),
            kCVPixelBufferWidthKey as String: width,
            kCVPixelBufferHeightKey as String: height
        ]
        let adaptor = AVAssetWriterInputPixelBufferAdaptor(
            assetWriterInput: input,
            sourcePixelBufferAttributes: pixelAttributes
        )

        guard writer.canAdd(input) else { throw SwingRecordingWriterError.videoInputRejected }
        writer.add(input)

        assetWriter = writer
        videoInput = input
        pixelBufferAdaptor = adaptor
    }
}

enum SwingRecordingWriterError: LocalizedError {
    case startFailed
    case finishFailed
    case videoInputRejected
    case noVideoFramesWritten

    var errorDescription: String? {
        switch self {
        case .startFailed: return "Swing Studio recording could not start writing."
        case .finishFailed: return "Swing Studio recording could not finish writing."
        case .videoInputRejected: return "The Swing Studio video input could not be added."
        case .noVideoFramesWritten: return "No Swing Studio video frames were recorded."
        }
    }
}
