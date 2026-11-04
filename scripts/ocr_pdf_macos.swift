import AppKit
import Foundation
import PDFKit
import Vision

guard CommandLine.arguments.count == 3 else {
    fputs("Usage: ocr_pdf_macos.swift INPUT.pdf OUTPUT.txt\n", stderr)
    exit(2)
}

let input = URL(fileURLWithPath: CommandLine.arguments[1])
let output = URL(fileURLWithPath: CommandLine.arguments[2])

guard let document = PDFDocument(url: input) else {
    fputs("Cannot open PDF.\n", stderr)
    exit(1)
}

func recognize(_ image: CGImage) throws -> String {
    let request = VNRecognizeTextRequest()
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = ["en-US"]
    let handler = VNImageRequestHandler(cgImage: image, options: [:])
    try handler.perform([request])
    return (request.results ?? [])
        .compactMap { $0.topCandidates(1).first?.string }
        .joined(separator: "\n")
}

var pages: [String] = []
for pageNumber in 0 ..< document.pageCount {
    guard let page = document.page(at: pageNumber) else { continue }
    let box = page.bounds(for: .mediaBox)
    let image = page.thumbnail(
        of: NSSize(width: box.width * 2, height: box.height * 2), for: .mediaBox
    )
    guard let cgImage = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        throw NSError(domain: "OCR", code: 1, userInfo: [NSLocalizedDescriptionKey: "Cannot render page \(pageNumber + 1)"])
    }
    let text = try recognize(cgImage)
    pages.append("# Page \(pageNumber + 1)\n\n\(text)")
}

try pages.joined(separator: "\n\n\f\n\n").write(to: output, atomically: true, encoding: .utf8)
print("OCR completed: \(document.pageCount) pages")
