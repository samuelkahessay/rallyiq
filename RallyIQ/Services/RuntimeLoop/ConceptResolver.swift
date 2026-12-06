import Foundation

struct ResolvedConcept: Equatable {
    let concept: Concept
}

@MainActor
final class ConceptResolver {
    private let concepts: [String: Concept]

    init(bundle: Bundle = .main) {
        let loaded = (try? ConceptLoader.loadBundledConcepts(bundle: bundle)) ?? []
        concepts = Dictionary(loaded.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
    }

    func resolve(_ conceptID: String) -> ResolvedConcept? {
        concepts[conceptID].map(ResolvedConcept.init)
    }
}
