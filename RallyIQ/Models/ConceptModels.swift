import Foundation

enum ConceptCategory: String, Codable, CaseIterable, Hashable, Identifiable, Sendable {
    case positioning
    case length
    case serveReturn = "serve-return"
    case frontCourt = "front-court"
    case pressure
    case movement
    case mental

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .positioning:
            return "Positioning"
        case .length:
            return "Length"
        case .serveReturn:
            return "Serve + Return"
        case .frontCourt:
            return "Front Court"
        case .pressure:
            return "Pressure"
        case .movement:
            return "Movement"
        case .mental:
            return "Mental"
        }
    }

    var systemImage: String {
        switch self {
        case .positioning:
            return "scope"
        case .length:
            return "arrow.up.left.and.arrow.down.right"
        case .serveReturn:
            return "arrow.turn.up.right"
        case .frontCourt:
            return "arrow.down.forward"
        case .pressure:
            return "timer"
        case .movement:
            return "figure.run"
        case .mental:
            return "brain.head.profile"
        }
    }
}

extension ConceptCategory {
    /// Court-tone mapping for category chips. `RallyIQTone` lives in the same module.
    var tone: RallyIQTone {
        switch self {
        case .movement, .positioning:
            return .green
        case .length, .pressure:
            return .blue
        case .serveReturn, .frontCourt:
            return .yellow
        case .mental:
            return .tin
        }
    }
}

enum ConceptLevel: String, Codable, CaseIterable, Hashable, Identifiable, Sendable {
    case foundation
    case intermediate
    case advanced

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .foundation:
            return "Foundation"
        case .intermediate:
            return "Intermediate"
        case .advanced:
            return "Advanced"
        }
    }
}

struct Concept: Codable, Equatable, Hashable, Identifiable, Sendable {
    var id: String
    var title: String
    var category: ConceptCategory
    var level: ConceptLevel
    var coreIdea: String
    var whyItMatters: String
    var whenToUse: [String]
    var commonMistake: String
    var courtExample: String
    var oneCue: String

    enum CodingKeys: String, CodingKey {
        case id
        case title
        case category
        case level
        case coreIdea = "core_idea"
        case whyItMatters = "why_it_matters"
        case whenToUse = "when_to_use"
        case commonMistake = "common_mistake"
        case courtExample = "court_example"
        case oneCue = "one_cue"
    }
}
