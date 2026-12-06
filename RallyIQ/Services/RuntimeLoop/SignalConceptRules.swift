import Foundation

enum SignalConceptRulesError: Error { case missingResource }

enum SignalConceptRules {
    static func load(bundle: Bundle = .main) throws -> [String: SignalConceptRule] {
        guard let url = bundle.url(forResource: "signal_concept_rules", withExtension: "json") else {
            throw SignalConceptRulesError.missingResource
        }
        let rules = try JSONDecoder().decode([SignalConceptRule].self, from: Data(contentsOf: url))
        return Dictionary(uniqueKeysWithValues: rules.map { ($0.signalId, $0) })
    }
}
