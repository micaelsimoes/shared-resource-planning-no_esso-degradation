// W-v9a preview renderer (copied unchanged by W-v9f from W-v9e) (PDFKit / AppKit; read only): render.swift <pdf> <outdir> <scale> <page,...> [--text]
// Writes <outdir>/page_<NN>.png for each 1-based page; with --text prints each page's text to stdout.
import Foundation
import PDFKit
import AppKit

let a = CommandLine.arguments
guard a.count >= 5, let doc = PDFDocument(url: URL(fileURLWithPath: a[1])) else { print("usage / open failed"); exit(1) }
let out = a[2], scale = CGFloat(Double(a[3]) ?? 2.0)
let pages = a[4].split(separator: ",").compactMap { Int($0) }
let text = a.contains("--text")
for n in pages {
    guard let p = doc.page(at: n - 1) else { print("no page \(n)"); exit(1) }
    if text { print("=== page \(n) ===\n\(p.string ?? "")") ; continue }
    let b = p.bounds(for: .mediaBox)
    let w = Int(b.width * scale), h = Int(b.height * scale)
    let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: w, pixelsHigh: h, bitsPerSample: 8, samplesPerPixel: 4,
                               hasAlpha: true, isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
    NSGraphicsContext.saveGraphicsState()
    let ctx = NSGraphicsContext(bitmapImageRep: rep)!
    NSGraphicsContext.current = ctx
    let cg = ctx.cgContext
    cg.setFillColor(NSColor.white.cgColor)
    cg.fill(CGRect(x: 0, y: 0, width: w, height: h))
    cg.scaleBy(x: scale, y: scale)
    p.draw(with: .mediaBox, to: cg)
    NSGraphicsContext.restoreGraphicsState()
    let png = rep.representation(using: .png, properties: [:])!
    try! png.write(to: URL(fileURLWithPath: "\(out)/page_\(String(format: "%02d", n)).png"))
    print("wrote page \(n) \(w)x\(h)")
}
