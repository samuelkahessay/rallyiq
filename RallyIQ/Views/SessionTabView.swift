import SwiftUI
import SyncKit
import UniformTypeIdentifiers

struct SessionTabView: View {
    @State private var isImportingVideo = false
    @State private var isCapturingVideo = false
    @State private var isShowingSettings = false
    @State private var selectedSession: RallySession?

    var sessionStore: SessionLibraryStore
    var conceptResolver: ConceptResolver
    // Optional (nil in previews/tests, which don't stand up CloudKit) so `SettingsView` can be
    // built without an engine; the gear is simply hidden then.
    var syncEngine: SyncEngine?

    var body: some View {
        NavigationStack {
            SessionLibraryView(
                sessions: sessionStore.sessions,
                isLoadingSessions: sessionStore.isLoading,
                errorMessage: sessionStore.errorMessage,
                onRecordVideo: {
                    isCapturingVideo = true
                },
                onImportVideo: {
                    isImportingVideo = true
                },
                onExportData: {
                    await sessionStore.exportBundleURL()
                },
                videoURL: { session in
                    sessionStore.videoURL(for: session)
                },
                onSaveCalibration: { draft, session in
                    sessionStore.saveCalibrationDraft(draft, for: session)
                },
                courtReview: { session in
                    sessionStore.courtReview(for: session)
                }
            )
            .task {
                sessionStore.load()
            }
            .toolbar {
                if syncEngine != nil {
                    ToolbarItem(placement: .topBarLeading) {
                        Button {
                            isShowingSettings = true
                        } label: {
                            Image(systemName: "gearshape")
                        }
                        .accessibilityLabel("Settings")
                    }
                }
            }
            .sheet(isPresented: $isShowingSettings) {
                if let syncEngine {
                    NavigationStack {
                        SettingsView(engine: syncEngine)
                    }
                }
            }
            .fileImporter(
                isPresented: $isImportingVideo,
                allowedContentTypes: [.movie, .mpeg4Movie, .quickTimeMovie],
                allowsMultipleSelection: false
            ) { result in
                switch result {
                case .success(let urls):
                    guard let url = urls.first else {
                        return
                    }
                    sessionStore.importVideo(from: url)
                case .failure(let error):
                    sessionStore.errorMessage = error.localizedDescription
                }
            }
            .sheet(isPresented: $isCapturingVideo) {
                NavigationStack {
                    CourtCaptureContainerView { url, draft, courtReview in
                        let session = sessionStore.saveCapturedVideo(
                            from: url, calibrationDraft: draft, courtReview: courtReview)
                        selectedSession = session
                        return session
                    }
                }
            }
            .navigationDestination(isPresented: Binding(
                get: { selectedSession != nil },
                set: { isPresented in
                    if !isPresented {
                        selectedSession = nil
                    }
                }
            )) {
                if let selectedSession {
                    SessionDetailView(
                        session: selectedSession,
                        videoURL: sessionStore.videoURL(for: selectedSession),
                        onSaveCalibration: { draft, session in
                            sessionStore.saveCalibrationDraft(draft, for: session)
                        },
                        courtReview: { session in
                            sessionStore.courtReview(for: session)
                        },
                        conceptResolver: conceptResolver
                    )
                } else {
                    EmptyView()
                }
            }
        }
    }
}
