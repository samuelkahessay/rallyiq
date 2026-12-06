import CoreML
import Vision

/// Loads a bundled compiled Core ML model by stable resource name, returning nil when
/// the model is absent so features degrade gracefully (detectors draw/report nothing)
/// rather than crashing — the app must build and ship before every model exists.
enum CoreMLModelLoader {
    static func visionModel(named name: String, in bundle: Bundle = .main) -> VNCoreMLModel? {
        guard let url = bundle.url(forResource: name, withExtension: "mlmodelc"),
              let core = try? MLModel(contentsOf: url) else {
            return nil
        }
        return try? VNCoreMLModel(for: core)
    }
}
