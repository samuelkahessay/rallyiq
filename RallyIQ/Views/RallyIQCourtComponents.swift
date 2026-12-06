import SwiftUI

enum RallyIQTone {
    case blue
    case green
    case yellow
    case tin
    case neutral

    var color: Color {
        switch self {
        case .blue:
            return RallyIQTheme.courtBlue
        case .green:
            return RallyIQTheme.courtGreen
        case .yellow:
            return RallyIQTheme.ballYellow
        case .tin:
            return RallyIQTheme.tinRed
        case .neutral:
            return RallyIQTheme.secondaryText
        }
    }

    var softColor: Color {
        switch self {
        case .blue:
            return RallyIQTheme.courtBlueSoft
        case .green:
            return RallyIQTheme.courtGreenSoft
        case .yellow:
            return RallyIQTheme.ballYellowSoft
        case .tin:
            return RallyIQTheme.tinRedSoft
        case .neutral:
            return RallyIQTheme.elevatedSurface
        }
    }
}

enum RallyIQLayout {
    static let screenPadding: CGFloat = 20
    static let cardRadius: CGFloat = 8
    static let chipVerticalPadding: CGFloat = 8
    static let bottomContentInset: CGFloat = 96

    static func adaptiveColumns(for dynamicTypeSize: DynamicTypeSize, spacing: CGFloat = 12) -> [GridItem] {
        if dynamicTypeSize.isAccessibilitySize {
            return [GridItem(.flexible(), spacing: spacing)]
        }
        return [
            GridItem(.flexible(), spacing: spacing),
            GridItem(.flexible(), spacing: spacing)
        ]
    }
}

struct RallyIQInstrumentCard<Content: View>: View {
    var padding: CGFloat
    private let content: () -> Content

    init(padding: CGFloat = 16, @ViewBuilder content: @escaping () -> Content) {
        self.padding = padding
        self.content = content
    }

    var body: some View {
        content()
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(RallyIQTheme.surface, in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius, style: .continuous)
                    .stroke(RallyIQTheme.hairline, lineWidth: 1)
            }
    }
}

struct RallyIQDetailSection<Content: View>: View {
    var title: String
    var tone: RallyIQTone
    private let content: () -> Content

    init(_ title: String, tone: RallyIQTone = .blue, @ViewBuilder content: @escaping () -> Content) {
        self.title = title
        self.tone = tone
        self.content = content
    }

    var body: some View {
        RallyIQInstrumentCard {
            VStack(alignment: .leading, spacing: 12) {
                RallyIQSectionLabel(title, tone: tone)
                content()
            }
        }
    }
}

struct RallyIQInfoRow: View {
    var label: String
    var value: String
    var systemImage: String?
    var tone: RallyIQTone = .neutral

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            if let systemImage {
                Image(systemName: systemImage)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(tone.color)
                    .frame(width: 18)
                    .alignmentGuide(.firstTextBaseline) { dimensions in
                        dimensions[VerticalAlignment.center]
                    }
            }

            Text(label)
                .font(.caption.weight(.semibold))
                .foregroundStyle(RallyIQTheme.secondaryText)
                .frame(maxWidth: 112, alignment: .leading)

            Spacer(minLength: 12)

            Text(value)
                .font(.subheadline.weight(.semibold))
                .foregroundStyle(RallyIQTheme.primaryText)
                .multilineTextAlignment(.trailing)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
    }
}

struct RallyIQActionRow: View {
    var title: String
    var subtitle: String?
    var systemImage: String
    var tone: RallyIQTone = .blue
    var showsChevron = true

    var body: some View {
        HStack(alignment: .center, spacing: 12) {
            Image(systemName: systemImage)
                .font(.headline.weight(.semibold))
                .foregroundStyle(tone.color)
                .frame(width: 34, height: 34)
                .background(tone.softColor, in: Circle())

            VStack(alignment: .leading, spacing: 3) {
                Text(title)
                    .font(.subheadline.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.primaryText)
                if let subtitle {
                    Text(subtitle)
                        .font(.caption)
                        .foregroundStyle(RallyIQTheme.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            Spacer(minLength: 10)

            if showsChevron {
                Image(systemName: "chevron.right")
                    .font(.caption.weight(.bold))
                    .foregroundStyle(RallyIQTheme.tertiaryText)
            }
        }
        .contentShape(Rectangle())
        .accessibilityElement(children: .combine)
    }
}

struct RallyIQStatusBanner: View {
    var message: String
    var systemImage: String = "exclamationmark.triangle"
    var tone: RallyIQTone = .tin

    var body: some View {
        Label(message, systemImage: systemImage)
            .font(.subheadline)
            .foregroundStyle(tone.color)
            .fixedSize(horizontal: false, vertical: true)
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(tone.softColor, in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius, style: .continuous))
            .overlay {
                RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius, style: .continuous)
                    .stroke(tone.color.opacity(0.18), lineWidth: 1)
            }
    }
}

struct RallyIQFlowButtonStyle: ButtonStyle {
    var tone: RallyIQTone = .tin
    var isProminent = false

    func makeBody(configuration: Configuration) -> some View {
        // The surface is a View (not the style itself) so it can read `\.isEnabled` — a
        // ButtonStyle's Configuration only exposes `isPressed`, which is why disabled buttons
        // used to render at full prominence and read as "tappable but broken".
        RallyIQFlowButtonSurface(tone: tone, isProminent: isProminent, isPressed: configuration.isPressed) {
            configuration.label
        }
    }
}

private struct RallyIQFlowButtonSurface<Label: View>: View {
    var tone: RallyIQTone
    var isProminent: Bool
    var isPressed: Bool
    @ViewBuilder var label: Label
    @Environment(\.isEnabled) private var isEnabled

    var body: some View {
        label
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(isProminent ? RallyIQTheme.onAccent : tone.color)
            .frame(maxWidth: .infinity, minHeight: 46)
            .padding(.horizontal, 12)
            .background(
                isProminent ? tone.color : tone.softColor,
                in: RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius, style: .continuous)
            )
            .overlay {
                RoundedRectangle(cornerRadius: RallyIQLayout.cardRadius, style: .continuous)
                    .stroke(isProminent ? .clear : tone.color.opacity(0.24), lineWidth: 1)
            }
            .opacity(surfaceOpacity)
            .grayscale(isEnabled ? 0 : 0.5)
    }

    private var surfaceOpacity: Double {
        guard isEnabled else { return 0.4 }
        return isPressed ? 0.72 : 1
    }
}

extension View {
    func rallyIQListChrome() -> some View {
        self
            .scrollContentBackground(.hidden)
            .background(RallyIQTheme.page.ignoresSafeArea())
            .tint(RallyIQTheme.accent)
    }
}

struct RallyIQSectionLabel: View {
    var title: String
    var tone: RallyIQTone

    init(_ title: String, tone: RallyIQTone = .neutral) {
        self.title = title
        self.tone = tone
    }

    var body: some View {
        HStack(spacing: 7) {
            RoundedRectangle(cornerRadius: 1.5)
                .fill(tone.color)
                .frame(width: 7, height: 7)

            Text(title.uppercased())
                .font(.system(.caption2, design: .monospaced).weight(.bold))
                .foregroundStyle(RallyIQTheme.secondaryText)
                .tracking(0)
        }
        .accessibilityElement(children: .combine)
    }
}

struct RallyIQBallDot: View {
    var size: CGFloat = 9
    var isActive = true

    var body: some View {
        Circle()
            .fill(isActive ? RallyIQTheme.ballYellow : RallyIQTheme.tick)
            .frame(width: size, height: size)
            .overlay {
                Circle()
                    .stroke(RallyIQTheme.ballYellow.opacity(isActive ? 0.34 : 0), lineWidth: size * 0.55)
            }
            .accessibilityHidden(true)
    }
}

struct RallyIQCalibrationBadge: View {
    var label: String
    var value: String
    var tone: RallyIQTone = .green

    var body: some View {
        HStack(spacing: 7) {
            Image(systemName: "viewfinder")
                .font(.caption.weight(.bold))
            VStack(alignment: .leading, spacing: 1) {
                Text(label.uppercased())
                    .font(.system(.caption2, design: .monospaced).weight(.bold))
                Text(value)
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.secondaryText)
            }
        }
        .foregroundStyle(tone.color)
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .background(tone.softColor, in: Capsule())
        .accessibilityElement(children: .combine)
    }
}

struct RallyIQSessionQualityPill: View {
    var text: String
    var tone: RallyIQTone
    var systemImage: String?

    init(_ text: String, tone: RallyIQTone = .green, systemImage: String? = nil) {
        self.text = text
        self.tone = tone
        self.systemImage = systemImage
    }

    var body: some View {
        Label {
            Text(text)
                .font(.caption.weight(.semibold))
        } icon: {
            if let systemImage {
                Image(systemName: systemImage)
            } else {
                Circle()
                    .fill(tone.color)
                    .frame(width: 7, height: 7)
            }
        }
        .foregroundStyle(tone.color)
        .lineLimit(1)
        .padding(.horizontal, 9)
        .padding(.vertical, 6)
        .background(tone.softColor, in: Capsule())
    }
}

struct RallyIQMetricTile: View {
    var label: String
    var value: String
    var footnote: String?
    var tone: RallyIQTone

    init(label: String, value: String, footnote: String? = nil, tone: RallyIQTone = .neutral) {
        self.label = label
        self.value = value
        self.footnote = footnote
        self.tone = tone
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(value)
                .font(.headline.weight(.semibold))
                .foregroundStyle(RallyIQTheme.primaryText)
                .monospacedDigit()
                .lineLimit(1)
                .minimumScaleFactor(0.82)
            Text(label.uppercased())
                .font(.system(.caption2, design: .monospaced).weight(.bold))
                .foregroundStyle(RallyIQTheme.secondaryText)
            if let footnote {
                Text(footnote)
                    .font(.caption2)
                    .foregroundStyle(RallyIQTheme.tertiaryText)
                    .lineLimit(2)
            }
        }
        .padding(12)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(tone.softColor, in: RoundedRectangle(cornerRadius: 10, style: .continuous))
    }
}

struct RallyIQTickScale: View {
    var value: Double
    var count: Int = 18
    var tone: RallyIQTone = .blue

    var body: some View {
        let clamped = max(0, min(1, value))
        let activeCount = Int((clamped * Double(count)).rounded())

        HStack(alignment: .bottom, spacing: 3) {
            ForEach(0..<count, id: \.self) { index in
                RoundedRectangle(cornerRadius: 1)
                    .fill(index < activeCount ? tone.color : RallyIQTheme.tick)
                    .frame(width: 3, height: CGFloat(8 + (index % 4) * 3))
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityLabel("Scale \(clamped.formatted(.percent.precision(.fractionLength(0))))")
    }
}

struct RallyIQTPositionGauge: View {
    var value: Double
    var title: String = "T-Hold"
    var caption: String = "Avg recover"
    var tone: RallyIQTone = .blue

    var body: some View {
        let clamped = max(0, min(1, value))

        VStack(spacing: 8) {
            ZStack {
                ForEach(0..<36, id: \.self) { tick in
                    Capsule()
                        .fill(tick < Int(clamped * 36) ? tone.color : RallyIQTheme.tick)
                        .frame(width: 2, height: tick.isMultiple(of: 3) ? 10 : 6)
                        .offset(y: -40)
                        .rotationEffect(.degrees(Double(tick) * 10))
                }

                Circle()
                    .stroke(RallyIQTheme.hairline, lineWidth: 1)
                    .frame(width: 64, height: 64)

                VStack(spacing: 1) {
                    Text(clamped, format: .percent.precision(.fractionLength(0)))
                        .font(.headline.weight(.bold))
                        .monospacedDigit()
                    Text("T")
                        .font(.system(.caption2, design: .monospaced).weight(.bold))
                        .foregroundStyle(tone.color)
                }
            }
            .frame(width: 96, height: 96)

            VStack(spacing: 1) {
                Text(title)
                    .font(.caption.weight(.semibold))
                    .foregroundStyle(RallyIQTheme.primaryText)
                Text(caption)
                    .font(.caption2)
                    .foregroundStyle(RallyIQTheme.secondaryText)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

struct RallyIQCourtMapView: View {
    enum Variant {
        case neutral
        case widthDrive
        case ghosting
        case rally
        case pressure
        case recovery
        case serviceBox
        case spatial
    }

    var variant: Variant = .neutral
    var showsHeat = false

    var body: some View {
        ZStack {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .fill(RallyIQTheme.chalk)

            if showsHeat {
                RallyIQCourtHeatOverlay(variant: variant)
            }

            RallyIQCourtLinesShape()
                .stroke(RallyIQTheme.courtLine.opacity(0.72), style: StrokeStyle(lineWidth: 1.25, lineCap: .square, lineJoin: .miter))

            RallyIQRallyPathShape(variant: variant)
                .stroke(pathColor, style: StrokeStyle(lineWidth: 3.2, lineCap: .round, lineJoin: .round))
                .shadow(color: pathColor.opacity(0.16), radius: 3, y: 1)

            RallyIQCourtMarkerOverlay(variant: variant)
        }
        .aspectRatio(0.66, contentMode: .fit)
        .overlay {
            RoundedRectangle(cornerRadius: 10, style: .continuous)
                .stroke(RallyIQTheme.hairline, lineWidth: 1)
        }
        .accessibilityHidden(true)
    }

    private var pathColor: Color {
        switch variant {
        case .ghosting, .recovery:
            return RallyIQTheme.courtGreen
        case .pressure, .rally:
            return RallyIQTheme.courtBlue
        case .serviceBox:
            return RallyIQTheme.ballYellow
        case .widthDrive, .spatial, .neutral:
            return RallyIQTheme.tinRed
        }
    }
}

struct RallyIQVideoFrameStrip: View {
    var tone: RallyIQTone = .blue

    var body: some View {
        HStack(spacing: 6) {
            ForEach(0..<5, id: \.self) { index in
                ZStack {
                    RoundedRectangle(cornerRadius: 6, style: .continuous)
                        .fill(RallyIQTheme.elevatedSurface)
                    RallyIQCourtLinesShape()
                        .stroke(RallyIQTheme.tick, lineWidth: 0.8)
                        .padding(6)
                    Circle()
                        .fill(index == 2 ? RallyIQTheme.ballYellow : tone.color)
                        .frame(width: index == 2 ? 7 : 5, height: index == 2 ? 7 : 5)
                        .offset(x: CGFloat(index - 2) * 7, y: CGFloat((index % 3) - 1) * 8)
                }
                .frame(height: 46)
            }
        }
        .accessibilityHidden(true)
    }
}

struct RallyIQSegmentTimeline: View {
    var segments: [(label: String, tone: RallyIQTone)]

    var body: some View {
        HStack(spacing: 4) {
            ForEach(Array(segments.enumerated()), id: \.offset) { _, segment in
                VStack(alignment: .leading, spacing: 5) {
                    RoundedRectangle(cornerRadius: 2)
                        .fill(segment.tone.color)
                        .frame(height: 5)
                    Text(segment.label.uppercased())
                        .font(.system(size: 8, weight: .bold, design: .monospaced))
                        .foregroundStyle(RallyIQTheme.secondaryText)
                        .lineLimit(1)
                        .minimumScaleFactor(0.7)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .accessibilityElement(children: .combine)
    }
}

private struct RallyIQCourtLinesShape: Shape {
    func path(in rect: CGRect) -> Path {
        let court = RallyIQCourtDrawing.court(in: rect)
        let shortY = court.minY + court.height * 0.565
        let serviceY = court.minY + court.height * 0.742
        let boxWidth = court.width * 0.285

        var path = Path()
        path.addRect(court)
        path.move(to: CGPoint(x: court.minX, y: shortY))
        path.addLine(to: CGPoint(x: court.maxX, y: shortY))
        path.move(to: CGPoint(x: court.midX, y: shortY))
        path.addLine(to: CGPoint(x: court.midX, y: court.maxY))
        path.addRect(CGRect(x: court.minX, y: shortY, width: boxWidth, height: serviceY - shortY))
        path.addRect(CGRect(x: court.maxX - boxWidth, y: shortY, width: boxWidth, height: serviceY - shortY))
        path.move(to: CGPoint(x: court.midX - court.width * 0.075, y: shortY))
        path.addLine(to: CGPoint(x: court.midX + court.width * 0.075, y: shortY))
        path.move(to: CGPoint(x: court.midX, y: shortY - court.height * 0.052))
        path.addLine(to: CGPoint(x: court.midX, y: shortY + court.height * 0.052))
        return path
    }
}

private struct RallyIQRallyPathShape: Shape {
    var variant: RallyIQCourtMapView.Variant

    func path(in rect: CGRect) -> Path {
        let court = RallyIQCourtDrawing.court(in: rect)
        func point(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
            CGPoint(x: court.minX + court.width * x, y: court.minY + court.height * y)
        }

        var path = Path()
        switch variant {
        case .neutral:
            path.move(to: point(0.52, 0.82))
            path.addCurve(to: point(0.45, 0.36), control1: point(0.58, 0.68), control2: point(0.34, 0.52))
            path.addCurve(to: point(0.68, 0.22), control1: point(0.50, 0.28), control2: point(0.60, 0.24))
        case .widthDrive:
            path.move(to: point(0.52, 0.86))
            path.addCurve(to: point(0.17, 0.22), control1: point(0.50, 0.66), control2: point(0.22, 0.49))
            path.move(to: point(0.48, 0.78))
            path.addCurve(to: point(0.19, 0.30), control1: point(0.40, 0.60), control2: point(0.23, 0.44))
        case .ghosting:
            let t = point(0.5, 0.565)
            for target in [point(0.16, 0.18), point(0.84, 0.18), point(0.16, 0.48), point(0.84, 0.48), point(0.18, 0.88), point(0.82, 0.88)] {
                path.move(to: t)
                path.addLine(to: target)
            }
        case .rally:
            path.move(to: point(0.22, 0.83))
            path.addCurve(to: point(0.75, 0.22), control1: point(0.28, 0.58), control2: point(0.61, 0.44))
            path.addCurve(to: point(0.33, 0.30), control1: point(0.86, 0.12), control2: point(0.44, 0.16))
            path.addCurve(to: point(0.70, 0.73), control1: point(0.21, 0.46), control2: point(0.52, 0.58))
        case .pressure:
            path.move(to: point(0.80, 0.82))
            path.addCurve(to: point(0.25, 0.23), control1: point(0.80, 0.58), control2: point(0.32, 0.47))
            path.addCurve(to: point(0.68, 0.33), control1: point(0.14, 0.12), control2: point(0.55, 0.12))
            path.addCurve(to: point(0.44, 0.64), control1: point(0.80, 0.50), control2: point(0.52, 0.54))
        case .recovery:
            let t = point(0.5, 0.565)
            path.move(to: point(0.18, 0.84))
            path.addCurve(to: t, control1: point(0.27, 0.66), control2: point(0.39, 0.58))
            path.addCurve(to: point(0.83, 0.83), control1: point(0.60, 0.58), control2: point(0.74, 0.66))
            path.move(to: point(0.18, 0.22))
            path.addCurve(to: t, control1: point(0.30, 0.38), control2: point(0.41, 0.49))
        case .serviceBox:
            path.move(to: point(0.18, 0.72))
            path.addCurve(to: point(0.72, 0.18), control1: point(0.16, 0.45), control2: point(0.46, 0.26))
            path.move(to: point(0.82, 0.72))
            path.addCurve(to: point(0.28, 0.18), control1: point(0.84, 0.45), control2: point(0.54, 0.26))
        case .spatial:
            path.move(to: point(0.28, 0.78))
            path.addCurve(to: point(0.28, 0.26), control1: point(0.22, 0.60), control2: point(0.20, 0.40))
            path.addCurve(to: point(0.67, 0.26), control1: point(0.43, 0.18), control2: point(0.58, 0.18))
            path.addCurve(to: point(0.72, 0.74), control1: point(0.82, 0.43), control2: point(0.83, 0.60))
        }
        return path
    }
}

private struct RallyIQCourtHeatOverlay: View {
    var variant: RallyIQCourtMapView.Variant

    var body: some View {
        GeometryReader { proxy in
            let court = RallyIQCourtDrawing.court(in: CGRect(origin: .zero, size: proxy.size))

            ForEach(Array(zones.enumerated()), id: \.offset) { _, zone in
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(zone.tone.softColor)
                    .frame(width: court.width * zone.width, height: court.height * zone.height)
                    .position(x: court.minX + court.width * zone.x, y: court.minY + court.height * zone.y)
            }
        }
    }

    private var zones: [RallyIQCourtZone] {
        switch variant {
        case .widthDrive:
            return [
                RallyIQCourtZone(x: 0.16, y: 0.35, width: 0.22, height: 0.56, tone: .tin),
                RallyIQCourtZone(x: 0.50, y: 0.58, width: 0.20, height: 0.16, tone: .yellow)
            ]
        case .ghosting, .recovery:
            return [
                RallyIQCourtZone(x: 0.50, y: 0.565, width: 0.24, height: 0.13, tone: .green),
                RallyIQCourtZone(x: 0.18, y: 0.82, width: 0.20, height: 0.20, tone: .blue)
            ]
        case .pressure, .spatial, .rally:
            return [
                RallyIQCourtZone(x: 0.68, y: 0.28, width: 0.28, height: 0.28, tone: .blue),
                RallyIQCourtZone(x: 0.30, y: 0.72, width: 0.24, height: 0.25, tone: .yellow)
            ]
        case .serviceBox:
            return [
                RallyIQCourtZone(x: 0.16, y: 0.66, width: 0.28, height: 0.18, tone: .yellow),
                RallyIQCourtZone(x: 0.84, y: 0.66, width: 0.28, height: 0.18, tone: .yellow)
            ]
        case .neutral:
            return [
                RallyIQCourtZone(x: 0.50, y: 0.565, width: 0.20, height: 0.12, tone: .blue)
            ]
        }
    }
}

private struct RallyIQCourtMarkerOverlay: View {
    var variant: RallyIQCourtMapView.Variant

    var body: some View {
        GeometryReader { proxy in
            let court = RallyIQCourtDrawing.court(in: CGRect(origin: .zero, size: proxy.size))

            ForEach(markers) { marker in
                Circle()
                    .fill(marker.tone.color)
                    .frame(width: marker.size, height: marker.size)
                    .overlay {
                        Circle()
                            .stroke(marker.tone.color.opacity(marker.ring ? 0.35 : 0), lineWidth: marker.size * 0.6)
                    }
                    .position(x: court.minX + court.width * marker.x, y: court.minY + court.height * marker.y)
            }
        }
    }

    private var markers: [RallyIQCourtMarker] {
        switch variant {
        case .widthDrive:
            return [
                RallyIQCourtMarker(id: 0, x: 0.52, y: 0.86, size: 8, tone: .yellow, ring: true),
                RallyIQCourtMarker(id: 1, x: 0.17, y: 0.22, size: 7, tone: .tin, ring: false)
            ]
        case .ghosting:
            return [
                RallyIQCourtMarker(id: 0, x: 0.50, y: 0.565, size: 8, tone: .yellow, ring: true),
                RallyIQCourtMarker(id: 1, x: 0.16, y: 0.18, size: 5, tone: .green, ring: false),
                RallyIQCourtMarker(id: 2, x: 0.84, y: 0.88, size: 5, tone: .green, ring: false)
            ]
        case .rally, .pressure:
            return [
                RallyIQCourtMarker(id: 0, x: 0.75, y: 0.22, size: 8, tone: .yellow, ring: true),
                RallyIQCourtMarker(id: 1, x: 0.44, y: 0.64, size: 6, tone: .blue, ring: false)
            ]
        case .recovery, .neutral:
            return [
                RallyIQCourtMarker(id: 0, x: 0.50, y: 0.565, size: 8, tone: .yellow, ring: true)
            ]
        case .serviceBox:
            return [
                RallyIQCourtMarker(id: 0, x: 0.18, y: 0.72, size: 7, tone: .yellow, ring: true),
                RallyIQCourtMarker(id: 1, x: 0.82, y: 0.72, size: 7, tone: .yellow, ring: true)
            ]
        case .spatial:
            return [
                RallyIQCourtMarker(id: 0, x: 0.68, y: 0.28, size: 8, tone: .blue, ring: true),
                RallyIQCourtMarker(id: 1, x: 0.30, y: 0.72, size: 7, tone: .yellow, ring: false)
            ]
        }
    }
}

private struct RallyIQCourtZone {
    var x: CGFloat
    var y: CGFloat
    var width: CGFloat
    var height: CGFloat
    var tone: RallyIQTone
}

private struct RallyIQCourtMarker: Identifiable {
    var id: Int
    var x: CGFloat
    var y: CGFloat
    var size: CGFloat
    var tone: RallyIQTone
    var ring: Bool
}

private enum RallyIQCourtDrawing {
    static func court(in rect: CGRect) -> CGRect {
        rect.insetBy(dx: max(8, rect.width * 0.10), dy: max(8, rect.height * 0.055))
    }
}
