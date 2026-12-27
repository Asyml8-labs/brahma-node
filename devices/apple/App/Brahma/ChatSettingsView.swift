// SPDX-License-Identifier: AGPL-3.0-only
import BrahmaChat
import SwiftUI

/// The chat's settings: the computer this device is paired with, the model (every node starts on
/// the default; models this device can't run alone are marked as needing assist from linked
/// devices), voice, and lending this device's memory to the computer.
struct ChatSettingsView: View {
    @Bindable var chat: ChatModel
    let host: AppModel
    @State private var draft = ""
    @State private var scanning = false
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        NavigationStack {
            Form {
                computer
                model
                Section("Voice") {
                    Toggle("Speak replies aloud", isOn: $chat.speak)
                }
                Section {
                    NavigationLink("Lend this device's memory") { ContentView(model: host) }
                } footer: {
                    Text("Hold part of a bigger model for your computer while this device is open and charging.")
                }
            }
            .navigationTitle("Settings")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
            #if os(iOS)
            .sheet(isPresented: $scanning) {
                QRScannerSheet(title: "Scan the computer's code", accept: { Pairing.anyLink($0) != nil }) { code in
                    scanning = false
                    chat.pair(text: code)
                }
            }
            #endif
        }
    }

    @ViewBuilder private var computer: some View {
        Section {
            if let d = chat.desktop {
                Text("Paired with the computer at \(URL(string: d.base)?.host ?? d.base). On its Wi-Fi, replies come from it.")
                Button("Forget this computer", role: .destructive) { chat.forgetDesktop() }
            } else {
                Text("On the computer, open Brahma, then Settings, Use on your phone. Scan its QR code here, or paste its link.")
                    .font(.callout)
                #if os(iOS)
                if QRScanner.isAvailable {
                    Button { scanning = true } label: { Label("Scan QR code", systemImage: "qrcode.viewfinder") }
                }
                #endif
                TextField("http://…/phone?code=…", text: $draft)
                    .font(.footnote.monospaced())
                    .autocorrectionDisabled()
                    #if os(iOS)
                    .textInputAutocapitalization(.never)
                    .keyboardType(.URL)
                    #endif
                Button("Pair") { chat.pair(text: draft) }
                    .disabled(draft.trimmingCharacters(in: .whitespaces).isEmpty)
            }
            if let e = chat.pairError {
                Label(e, systemImage: "exclamationmark.triangle").foregroundStyle(.red)
            }
        } header: {
            Text("Your computer")
        }
    }

    @ViewBuilder private var model: some View {
        let profile = chat.profile()
        let current = chat.currentModel
        Section {
            ForEach(PhoneCatalog.entries, id: \.model.key) { e in
                let installed = chat.installed(e.model.key)
                let fit = ModelSetting.fit(e.model, profile, installed: installed)
                VStack(alignment: .leading, spacing: 6) {
                    HStack {
                        Text(e.title).font(.headline)
                        Spacer()
                        if current == e.model.key { Text("in use").font(.caption).foregroundStyle(.green) }
                    }
                    Text(label(fit)).font(.caption).foregroundStyle(.secondary)
                    if let d = chat.download, d.key == e.model.key {
                        ProgressView(value: Double(d.done), total: Double(max(d.total, 1)))
                        Button("Stop download") { chat.stopDownload() }
                    } else if fit != .assist && !installed {
                        Button("Download (\(e.model.totalBytes >> 20) MB, Wi-Fi)") { chat.startDownload(e.model.key) }
                    } else if installed && current != e.model.key && fit != .assist {
                        Button("Use this model") { chat.use(e.model.key) }
                    }
                }
            }
        } header: {
            Text("Model")
        } footer: {
            Text("Every node starts on the default model. You can pick any model this device runs on its own. Larger ones need assist from devices you link. Models download on Wi-Fi only.")
        }
    }

    private func label(_ f: ModelSetting.Fit) -> String {
        switch f {
        case .ram: "Runs on this device, in memory"
        case .disk: "Runs on this device, reading experts from storage"
        case .assist: "Needs assist: link more devices to run it"
        }
    }
}
