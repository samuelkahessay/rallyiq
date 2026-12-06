import SwiftUI

/// In-place concept card presented from a Court Review priority — the terminal step of the
/// signal → concept loop. Shows the resolved concept and the evidence that surfaced it.
struct ConceptCardSheet: View {
    let resolved: ResolvedConcept
    let evidence: String // e.g. "Return to T: 3.0s (aim ≤ 1.2s)"

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                Text(resolved.concept.title)
                    .font(.title2.bold())
                    .foregroundStyle(RallyIQTheme.primaryText)

                Text(evidence)
                    .font(.subheadline)
                    .foregroundStyle(RallyIQTheme.secondaryText)

                Text(resolved.concept.coreIdea)
                    .font(.body)
                    .foregroundStyle(RallyIQTheme.primaryText)

                Label(resolved.concept.oneCue, systemImage: "quote.bubble")
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.courtGreen)
            }
            .padding(RallyIQLayout.screenPadding)
        }
        .background(RallyIQTheme.page.ignoresSafeArea())
        .navigationTitle(resolved.concept.title)
        .navigationBarTitleDisplayMode(.inline)
    }
}
