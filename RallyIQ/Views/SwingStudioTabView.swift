import SwiftUI

/// Hosts Swing Studio directly as a tab. Saving or discarding a practice rebuilds the view
/// (and its view model) so the next practice starts from a clean setup stage.
struct SwingStudioTabView: View {
    var store: SwingStudioStore
    @State private var generation = 0

    var body: some View {
        SwingStudioView(store: store, onFinish: {
            store.load()
            generation += 1
        })
        .id(generation)
        .task { store.load() }
    }
}
