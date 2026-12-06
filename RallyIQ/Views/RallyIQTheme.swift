import SwiftUI
#if canImport(UIKit)
import UIKit
#endif

enum RallyIQTheme {
    static let floor = adaptiveColor(
        light: UIColor(red: 0.945, green: 0.925, blue: 0.875, alpha: 1),
        dark: UIColor(red: 0.059, green: 0.067, blue: 0.075, alpha: 1)
    )
    static let page = adaptiveColor(
        light: UIColor(red: 0.945, green: 0.925, blue: 0.875, alpha: 1),
        dark: UIColor(red: 0.059, green: 0.067, blue: 0.075, alpha: 1)
    )
    static let surface = adaptiveColor(
        light: UIColor(red: 0.984, green: 0.969, blue: 0.925, alpha: 1),
        dark: UIColor(red: 0.086, green: 0.098, blue: 0.110, alpha: 1)
    )
    static let elevatedSurface = adaptiveColor(
        light: UIColor(red: 0.969, green: 0.949, blue: 0.886, alpha: 1),
        dark: UIColor(red: 0.106, green: 0.118, blue: 0.133, alpha: 1)
    )
    static let primaryText = adaptiveColor(
        light: UIColor(red: 0.106, green: 0.122, blue: 0.133, alpha: 1),
        dark: UIColor(red: 0.929, green: 0.906, blue: 0.839, alpha: 1)
    )
    static let secondaryText = adaptiveColor(
        light: UIColor(red: 0.345, green: 0.369, blue: 0.396, alpha: 1),
        dark: UIColor(red: 0.631, green: 0.647, blue: 0.627, alpha: 1)
    )
    static let tertiaryText = adaptiveColor(
        light: UIColor(red: 0.451, green: 0.471, blue: 0.494, alpha: 1),
        dark: UIColor(red: 0.494, green: 0.514, blue: 0.498, alpha: 1)
    )
    static let accent = adaptiveColor(
        light: UIColor(red: 0.710, green: 0.275, blue: 0.180, alpha: 1),
        dark: UIColor(red: 0.851, green: 0.412, blue: 0.306, alpha: 1)
    )
    static let accentFill = adaptiveColor(
        light: UIColor(red: 0.710, green: 0.275, blue: 0.180, alpha: 1),
        dark: UIColor(red: 0.851, green: 0.412, blue: 0.306, alpha: 1)
    )
    static let accentSoft = adaptiveColor(
        light: UIColor(red: 0.945, green: 0.867, blue: 0.824, alpha: 1),
        dark: UIColor(red: 0.216, green: 0.118, blue: 0.098, alpha: 1)
    )
    static let success = adaptiveColor(
        light: UIColor(red: 0.290, green: 0.420, blue: 0.322, alpha: 1),
        dark: UIColor(red: 0.573, green: 0.698, blue: 0.600, alpha: 1)
    )
    static let warning = adaptiveColor(
        light: UIColor(red: 0.541, green: 0.396, blue: 0.047, alpha: 1),
        dark: UIColor(red: 0.945, green: 0.827, blue: 0.369, alpha: 1)
    )
    static let danger = adaptiveColor(
        light: UIColor(red: 0.710, green: 0.275, blue: 0.180, alpha: 1),
        dark: UIColor(red: 0.851, green: 0.412, blue: 0.306, alpha: 1)
    )
    static let courtBlue = adaptiveColor(
        light: UIColor(red: 0.184, green: 0.349, blue: 0.439, alpha: 1),
        dark: UIColor(red: 0.482, green: 0.651, blue: 0.745, alpha: 1)
    )
    static let courtBlueSoft = adaptiveColor(
        light: UIColor(red: 0.886, green: 0.922, blue: 0.941, alpha: 1),
        dark: UIColor(red: 0.482, green: 0.651, blue: 0.745, alpha: 0.14)
    )
    static let courtGreen = adaptiveColor(
        light: UIColor(red: 0.290, green: 0.420, blue: 0.322, alpha: 1),
        dark: UIColor(red: 0.573, green: 0.698, blue: 0.600, alpha: 1)
    )
    static let courtGreenSoft = adaptiveColor(
        light: UIColor(red: 0.894, green: 0.925, blue: 0.875, alpha: 1),
        dark: UIColor(red: 0.573, green: 0.698, blue: 0.600, alpha: 0.14)
    )
    static let ballYellow = adaptiveColor(
        light: UIColor(red: 0.541, green: 0.396, blue: 0.047, alpha: 1),
        dark: UIColor(red: 0.945, green: 0.827, blue: 0.369, alpha: 1)
    )
    static let ballYellowSoft = adaptiveColor(
        light: UIColor(red: 0.957, green: 0.914, blue: 0.718, alpha: 1),
        dark: UIColor(red: 0.945, green: 0.827, blue: 0.369, alpha: 0.16)
    )
    static let tinRed = accent
    static let tinRedSoft = accentSoft
    static let courtLine = primaryText
    static let tick = adaptiveColor(
        light: UIColor(red: 0.106, green: 0.122, blue: 0.133, alpha: 0.18),
        dark: UIColor(red: 0.929, green: 0.906, blue: 0.839, alpha: 0.22)
    )
    static let hairline = adaptiveColor(
        light: UIColor(red: 0.106, green: 0.122, blue: 0.133, alpha: 0.10),
        dark: UIColor(red: 0.929, green: 0.906, blue: 0.839, alpha: 0.10)
    )
    static let faintHairline = adaptiveColor(
        light: UIColor(red: 0.106, green: 0.122, blue: 0.133, alpha: 0.05),
        dark: UIColor(red: 0.929, green: 0.906, blue: 0.839, alpha: 0.05)
    )
    static let chalk = adaptiveColor(
        light: UIColor(red: 0.961, green: 0.945, blue: 0.910, alpha: 1),
        dark: UIColor(red: 0.102, green: 0.114, blue: 0.125, alpha: 1)
    )

    static let onAccent = adaptiveColor(
        light: UIColor(red: 0.984, green: 0.969, blue: 0.925, alpha: 1),
        dark: UIColor(red: 0.059, green: 0.067, blue: 0.075, alpha: 1)
    )
    static let runner = adaptiveColor(
        light: UIColor(red: 0.095, green: 0.092, blue: 0.087, alpha: 1),
        dark: UIColor(red: 0.059, green: 0.067, blue: 0.075, alpha: 1)
    )

    private static func adaptiveColor(light: UIColor, dark: UIColor) -> Color {
        Color(uiColor: UIColor { traits in
            traits.userInterfaceStyle == .dark ? dark : light
        })
    }
}
