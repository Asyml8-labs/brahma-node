// SPDX-License-Identifier: AGPL-3.0-only
// Draws the app icon (the Brahma mark from site/favicon.svg, as on the node's installable chat app,
// brahma/appicons) at 1024 px, light and dark, into the asset catalog. Run on a Mac after changing
// the mark:  swift devices/apple/App/make-icon.swift
import AppKit

let blade = #"<path d="M50 50C50 30 58 13 78 11C78 31 68 45 50 50Z" transform="translate(50 59) scale(.52) translate(-50 -50) rotate(A 50 50)"/>"#
func svg(bg: String, gold: String, clay: String) -> String {
    // The mark fills 66 % of the icon, the egg centred, as in brahma/appicons/icon-512.png.
    """
    <svg xmlns="http://www.w3.org/2000/svg" width="1024" height="1024" viewBox="0 0 1024 1024">
    <rect width="1024" height="1024" fill="\(bg)"/>
    <g transform="translate(176 166) scale(6.72)">
    <path d="M50 9C73 9 85 40 85 59C85 79 69 91 50 91C31 91 15 79 15 59C15 40 27 9 50 9Z" fill="none" stroke="\(gold)" stroke-width="5" transform="translate(50 59) scale(.94) translate(-50 -59)"/>
    <g fill="\(gold)">\(stride(from: 0, to: 360, by: 60).map { blade.replacingOccurrences(of: "A", with: "\($0)") }.joined())</g>
    <circle fill="\(clay)" cx="50" cy="59" r="6"/>
    </g></svg>
    """
}

let dir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
    .appendingPathComponent("Brahma/Assets.xcassets/AppIcon.appiconset")
for (name, bg, gold, clay) in [("icon-light.png", "#faf9f5", "#8a6a1c", "#a25a28"),
                               ("icon-dark.png", "#262624", "#d9b867", "#dc9a62")] {
    guard let image = NSImage(data: Data(svg(bg: bg, gold: gold, clay: clay).utf8)) else { fatalError("svg") }
    var rect = NSRect(x: 0, y: 0, width: 1024, height: 1024)
    guard let cg = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else { fatalError("render") }
    // No alpha channel: iOS rejects app icons with one.
    let ctx = CGContext(data: nil, width: 1024, height: 1024, bitsPerComponent: 8, bytesPerRow: 0,
                        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
    ctx.draw(cg, in: rect)
    let rep = NSBitmapImageRep(cgImage: ctx.makeImage()!)
    try! rep.representation(using: .png, properties: [:])!.write(to: dir.appendingPathComponent(name))
}
