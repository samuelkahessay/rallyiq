import SwiftUI

/// Entry point for court capture. Drives the live court-keypoint capture flow — the court keypoint model
/// auto-calibration (point the phone, the court overlay snaps on) with manual tap calibration as
/// the graceful fallback. The legacy ARKit setup path has been removed.
struct CourtCaptureContainerView: View {
    var onSaveRecording: (URL, CalibrationDraft, CourtReviewReport?) -> RallySession?

    var body: some View {
        LiveCourtCaptureView(onSaveRecording: onSaveRecording)
    }
}
