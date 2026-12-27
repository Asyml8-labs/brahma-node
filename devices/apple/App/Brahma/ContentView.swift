// SPDX-License-Identifier: AGPL-3.0-only
import BrahmaDevice
import SwiftUI
#if os(iOS)
import UIKit
#endif

/// Lending this device's memory to a node: pairing and status as an expert host (shown from
/// Settings; the push behind it is in AppModel).
struct ContentView: View {
    @Bindable var model: AppModel

    var body: some View {
        Group {
            if model.link == nil { PairView(model: model) } else { StatusView(model: model) }
        }
        .navigationTitle("Lend memory")
    }
}

// MARK: - pairing

struct PairView: View {
    @Bindable var model: AppModel
    @State private var draft = ""
    @State private var scanning = false

    var body: some View {
        Form {
            Section {
                Text("On the computer that runs your Brahma node, run")
                Text("brahma device pair --name \"\(suggestedName)\"")
                    .font(.callout.monospaced())
                    .textSelection(.enabled)
                Text("then scan its QR code here, or paste the link it prints. The link is a secret: it lets this device prove it belongs to your node.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            Section("Pairing link") {
                TextField("brahma-attach://…", text: $draft, axis: .vertical)
                    .lineLimit(2...6)
                    .font(.footnote.monospaced())
                    .autocorrectionDisabled()
                    #if os(iOS)
                    .textInputAutocapitalization(.never)
                    .keyboardType(.URL)
                    #endif
                HStack {
                    PasteButton(payloadType: String.self) { strings in
                        let s = strings.first ?? ""
                        Task { @MainActor in draft = s }
                    }
                    #if os(iOS)
                    if QRScanner.isAvailable {
                        Button { scanning = true } label: { Label("Scan QR code", systemImage: "qrcode.viewfinder") }
                    }
                    #endif
                }
                Button("Pair") {
                    model.pair(text: draft)
                    if model.pairingError == nil { draft = "" }
                }
                .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            }
            if let e = model.pairingError {
                Section { Label(e, systemImage: "exclamationmark.triangle").foregroundStyle(.red) }
            }
        }
        #if os(iOS)
        .sheet(isPresented: $scanning) {
            QRScannerSheet { code in
                scanning = false
                model.pair(text: code)
            }
        }
        #endif
    }

    private var suggestedName: String {
        #if os(iOS)
        UIDevice.current.userInterfaceIdiom == .pad ? "iPad" : "iPhone"
        #else
        "Mac"
        #endif
    }
}

// MARK: - status

struct StatusView: View {
    @Bindable var model: AppModel
    @State private var confirmUnpair = false
    private let columns = [GridItem(.adaptive(minimum: 150, maximum: 320), spacing: 12)]

    var body: some View {
        let s = model.status
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                header(s)
                LazyVGrid(columns: columns, spacing: 12) {
                    Tile(title: "Experts held", value: "\(s.experts)",
                         detail: "\(mib(s.heldBytes)) of \(mib(s.budgetBytes))" + (s.loading > 0 ? ", \(s.loading) loading" : ""),
                         symbol: "square.stack.3d.up")
                    Tile(title: "Calls", value: "\(s.calls)", detail: "\(s.rows) rows", symbol: "arrow.left.arrow.right")
                    Tile(title: "Mean compute", value: s.calls == 0 ? "–" : String(format: "%.2f ms", s.meanMs),
                         detail: "per call", symbol: "timer")
                    Tile(title: "In flight", value: "\(s.inflight) / \(s.maxInflight)",
                         detail: "\(s.overloaded) overloaded, \(s.notHosted) not held", symbol: "speedometer")
                    Tile(title: "Power", value: s.charging ? "Charging" : "On battery",
                         detail: s.charging || !model.chargingOnly ? "serving allowed" : "plug in to serve",
                         symbol: s.charging ? "battery.100percent.bolt" : "battery.50percent", warn: !s.charging && model.chargingOnly)
                    Tile(title: "Thermal", value: s.thermal.description.capitalized,
                         detail: s.thermal >= .serious ? "backing off" : "\(s.threads) threads",
                         symbol: "thermometer.medium", warn: s.thermal >= .serious)
                }
                settings
                Text("Brahma serves only while this app is on screen" + (model.chargingOnly ? " and the device is charging" : "") + ", and stops when the screen locks. When you leave the app it says goodbye to the node, which computes these experts itself.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
            }
            .padding()
        }
        .confirmationDialog("Unpair this device?", isPresented: $confirmUnpair, titleVisibility: .visible) {
            Button("Unpair", role: .destructive) { model.unpair() }
        } message: {
            Text("The pairing link is deleted from this device. To pair again, run brahma device pair on your node.")
        }
    }

    private func header(_ s: DeviceStatus) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Circle().fill(color(s.state)).frame(width: 12, height: 12)
                Text(stateText(s.state)).font(.title2.weight(.semibold))
                Spacer()
                Toggle("Serve", isOn: Binding(get: { model.enabled }, set: { model.setEnabled($0) }))
                    .labelsHidden()
            }
            if let link = model.link {
                Text("Node \(s.parentNodeId ?? link.nodeId) at \(link.parentAddress)")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
            }
            if let why = s.lastEnd, s.state != .serving {
                Text(why).font(.footnote).foregroundStyle(.secondary)
            }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
    }

    private var settings: some View {
        VStack(alignment: .leading, spacing: 12) {
            Toggle("Serve only while charging", isOn: Binding(get: { model.chargingOnly }, set: { model.setChargingOnly($0) }))
            Picker("Memory for experts", selection: Binding(get: { model.budgetCapGiB }, set: { model.setBudgetCap($0) })) {
                Text("Automatic").tag(0)
                ForEach([1, 2, 3, 4, 6, 8, 12], id: \.self) { Text("Up to \($0) GB").tag($0) }
            }
            Button("Unpair", role: .destructive) { confirmUnpair = true }
        }
        .padding()
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
    }

    private func mib(_ b: UInt64) -> String {
        b >= 1 << 30 ? String(format: "%.1f GB", Double(b) / Double(1 << 30)) : "\(b >> 20) MB"
    }

    private func stateText(_ s: DeviceStatus.State) -> String {
        switch s {
        case .idle: "Starting"
        case .paused(let why): "Paused: \(why)"
        case .connecting: "Connecting"
        case .serving: "Serving"
        case .waiting(let t, _): String(format: "Reconnecting in %.0f s", max(1, t))
        case .rejected(let why): "Refused: \(why)"
        case .stopped: model.enabled ? "Stopped" : "Paused"
        }
    }

    private func color(_ s: DeviceStatus.State) -> Color {
        switch s {
        case .serving: .green
        case .connecting, .idle, .waiting: .yellow
        case .rejected: .red
        case .paused, .stopped: .gray
        }
    }
}

struct Tile: View {
    let title: String, value: String, detail: String, symbol: String
    var warn = false

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Label(title, systemImage: symbol).font(.caption).foregroundStyle(.secondary)
            Text(value).font(.title3.weight(.semibold).monospacedDigit()).foregroundStyle(warn ? .orange : .primary)
                .lineLimit(1).minimumScaleFactor(0.7)
            Text(detail).font(.caption2).foregroundStyle(.secondary).lineLimit(2)
        }
        .padding()
        .frame(maxWidth: .infinity, minHeight: 96, alignment: .topLeading)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 14))
    }
}
