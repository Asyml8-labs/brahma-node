// SPDX-License-Identifier: AGPL-3.0-only
#if os(iOS)
import SwiftUI
import Vision
import VisionKit

/// Scans a pairing QR code in the app (VisionKit's DataScannerViewController). A code scanned
/// here never leaves the app, unlike one opened from the Camera app through the URL scheme.
struct QRScannerSheet: View {
    var title = "Scan pairing code"
    /// Which codes to take: the expert-host pairing (brahma-attach://) unless told otherwise.
    var accept: @MainActor (String) -> Bool = { $0.lowercased().hasPrefix("brahma-attach://") }
    let onFound: @MainActor (String) -> Void
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            QRScanner(accept: accept, onFound: onFound)
                .ignoresSafeArea(edges: .bottom)
                .navigationTitle(title)
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                }
        }
    }
}

struct QRScanner: UIViewControllerRepresentable {
    let accept: @MainActor (String) -> Bool
    let onFound: @MainActor (String) -> Void

    /// The device has a camera that can scan, and the owner has not denied access.
    @MainActor static var isAvailable: Bool { DataScannerViewController.isSupported && DataScannerViewController.isAvailable }

    func makeUIViewController(context: Context) -> DataScannerViewController {
        let vc = DataScannerViewController(recognizedDataTypes: [.barcode(symbologies: [.qr])], qualityLevel: .balanced,
                                           recognizesMultipleItems: false, isHighFrameRateTrackingEnabled: false,
                                           isPinchToZoomEnabled: true, isGuidanceEnabled: true, isHighlightingEnabled: true)
        vc.delegate = context.coordinator
        return vc
    }

    func updateUIViewController(_ vc: DataScannerViewController, context: Context) {
        if !vc.isScanning && !context.coordinator.done { try? vc.startScanning() }
    }

    static func dismantleUIViewController(_ vc: DataScannerViewController, coordinator: Coordinator) {
        vc.stopScanning()
    }

    func makeCoordinator() -> Coordinator { Coordinator(accept: accept, onFound: onFound) }

    @MainActor final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        let accept: @MainActor (String) -> Bool
        let onFound: @MainActor (String) -> Void
        var done = false

        init(accept: @escaping @MainActor (String) -> Bool, onFound: @escaping @MainActor (String) -> Void) {
            self.accept = accept
            self.onFound = onFound
        }

        func dataScanner(_ scanner: DataScannerViewController, didAdd added: [RecognizedItem], allItems: [RecognizedItem]) {
            for item in added {
                guard !done, case .barcode(let code) = item, let text = code.payloadStringValue, accept(text) else { continue }
                done = true
                scanner.stopScanning()
                onFound(text)
            }
        }
    }
}
#endif
