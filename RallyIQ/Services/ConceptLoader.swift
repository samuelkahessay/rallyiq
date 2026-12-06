import Foundation

enum ConceptLoader {
    static func loadBundledConcepts(bundle: Bundle = .main) throws -> [Concept] {
        let url = try bundledConceptsURL(bundle: bundle)
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode([Concept].self, from: data)
    }

    private static func bundledConceptsURL(bundle: Bundle) throws -> URL {
        if let url = bundle.url(forResource: "coaching_concepts", withExtension: "json") {
            return url
        }
        throw ConceptLoaderError.missingBundledConcepts
    }
}

enum ConceptLoaderError: LocalizedError, Equatable {
    case missingBundledConcepts

    var errorDescription: String? {
        switch self {
        case .missingBundledConcepts:
            return "Bundled coaching concepts are missing."
        }
    }
}
