// SPDX-License-Identifier: AGPL-3.0-only
import BrahmaChat
import BrahmaDevice
import PhotosUI
import SwiftUI
#if os(iOS)
import UIKit
#endif

/// The app's main screen: chat with Brahma, on the computer over Wi-Fi or on this device.
struct ChatView: View {
    @Bindable var chat: ChatModel
    let host: AppModel
    @State private var draft = ""
    @State private var photo: Attachment?
    @State private var picked: PhotosPickerItem?
    @State private var camera = false
    @State private var settings = false
    @State private var listener = Listener()

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                conversation
                if !chat.status.isEmpty || listener.error != nil {
                    Text(listener.error ?? chat.status)
                        .font(.footnote)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.horizontal)
                        .padding(.vertical, 4)
                }
                composer
            }
            .navigationTitle("Brahma")
            #if os(iOS)
            .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .primaryAction) {
                    Button { settings = true } label: { Label("Settings", systemImage: "gearshape") }
                }
                ToolbarItem(placement: .cancellationAction) {
                    Button { chat.clear() } label: { Label("New chat", systemImage: "square.and.pencil") }
                        .disabled(chat.messages.isEmpty)
                }
            }
            .sheet(isPresented: $settings) { ChatSettingsView(chat: chat, host: host) }
        }
        .alert("Pair with this computer?", isPresented: pendingBinding) {
            Button("Pair") { chat.confirmPair() }
            Button("Cancel", role: .cancel) { chat.pendingPair = nil }
        } message: {
            Text("This device will chat with the Brahma node at \(chat.pendingPair?.host ?? "?"). Only pair with a computer you run.")
        }
        .alert("Lend memory to this node?", isPresented: attachBinding, presenting: host.pendingLink) { _ in
            Button("Pair") { host.confirmPending() }
            Button("Cancel", role: .cancel) { host.pendingLink = nil }
        } message: { link in
            Text("\(link.name.isEmpty ? "This device" : link.name) will compute for the Brahma node at \(link.parentAddress) (node \(link.nodeId)) while the app is open\(host.chargingOnly ? " and charging" : ""). Only pair with a node you run.")
        }
        .onChange(of: picked) { _, item in
            guard let item else { return }
            Task {
                if let d = try? await item.loadTransferable(type: Data.self) { photo = Self.jpeg(d) }
                picked = nil
            }
        }
        .onChange(of: listener.text) { _, words in if listener.listening { draft = words } }
        #if os(iOS)
        .fullScreenCover(isPresented: $camera) {
            CameraPicker { d in photo = Self.jpeg(d) }.ignoresSafeArea()
        }
        #endif
    }

    private var attachBinding: Binding<Bool> {
        Binding(get: { host.pendingLink != nil }, set: { if !$0 { host.pendingLink = nil } })
    }

    private var pendingBinding: Binding<Bool> {
        Binding(get: { chat.pendingPair != nil }, set: { if !$0 { chat.pendingPair = nil } })
    }

    private var conversation: some View {
        ScrollViewReader { proxy in
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 12) {
                    if chat.messages.isEmpty { welcome }
                    ForEach(chat.messages) { m in Bubble(message: m).id(m.id) }
                }
                .padding()
            }
            .defaultScrollAnchor(.bottom)
            .onChange(of: chat.messages.last?.text) { _, _ in
                if let id = chat.messages.last?.id { proxy.scrollTo(id, anchor: .bottom) }
            }
        }
    }

    private var welcome: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Chat with Brahma").font(.title2.weight(.semibold))
            Text(chat.desktop == nil
                 ? "Pair with Brahma on your computer (Settings) to use its model on the same Wi-Fi. Away from it, this device runs its own model."
                 : "On your computer's Wi-Fi, your computer answers. Away from it, this device runs \(chat.currentModel).")
                .foregroundStyle(.secondary)
        }
        .padding(.top, 40)
    }

    private var composer: some View {
        VStack(spacing: 8) {
            if let p = photo {
                HStack {
                    Label(p.name, systemImage: "photo")
                    Spacer()
                    Button("Remove", role: .destructive) { photo = nil }
                }
                .font(.footnote)
            }
            HStack(alignment: .bottom, spacing: 8) {
                Menu {
                    PhotosPicker(selection: $picked, matching: .images) { Label("Photo library", systemImage: "photo.on.rectangle") }
                    #if os(iOS)
                    if UIImagePickerController.isSourceTypeAvailable(.camera) {
                        Button { camera = true } label: { Label("Take photo", systemImage: "camera") }
                    }
                    #endif
                } label: {
                    Image(systemName: "plus.circle").font(.title2)
                }
                .accessibilityLabel("Add a photo")
                TextField("Message Brahma", text: $draft, axis: .vertical)
                    .lineLimit(1...6)
                    .textFieldStyle(.roundedBorder)
                Button {
                    if listener.listening { listener.stop() } else { Task { await listener.start() } }
                } label: {
                    Image(systemName: listener.listening ? "mic.fill" : "mic").font(.title2)
                        .foregroundStyle(listener.listening ? .green : .accentColor)
                }
                .accessibilityLabel(listener.listening ? "Stop listening" : "Speak")
                if chat.busy {
                    Button { chat.stop() } label: { Image(systemName: "stop.circle.fill").font(.title2) }
                        .accessibilityLabel("Stop")
                } else {
                    Button {
                        listener.stop()
                        chat.send(draft, photo: photo)
                        draft = ""
                        photo = nil
                    } label: { Image(systemName: "arrow.up.circle.fill").font(.title2) }
                    .disabled(draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty && photo == nil)
                    .accessibilityLabel("Send")
                }
            }
        }
        .padding()
        .background(.bar)
    }

    /// A photo as JPEG, at most 1600 px on its long side (what the computer's vision model reads).
    static func jpeg(_ d: Data) -> Attachment? {
        #if os(iOS)
        guard let img = UIImage(data: d) else { return nil }
        let long = max(img.size.width, img.size.height)
        let scale = min(1, 1600 / max(long, 1))
        let size = CGSize(width: img.size.width * scale, height: img.size.height * scale)
        let out = UIGraphicsImageRenderer(size: size).image { _ in img.draw(in: CGRect(origin: .zero, size: size)) }
        guard let jpg = out.jpegData(compressionQuality: 0.85) else { return nil }
        return Attachment(name: "photo.jpg", mime: "image/jpeg", data: jpg)
        #else
        return Attachment(name: "photo", mime: "image/jpeg", data: d)
        #endif
    }
}

struct Bubble: View {
    let message: ChatModel.Message

    var body: some View {
        let mine = message.role == "user"
        HStack {
            if mine { Spacer(minLength: 40) }
            VStack(alignment: mine ? .trailing : .leading, spacing: 4) {
                if message.photo != nil {
                    Label("Photo", systemImage: "photo").font(.caption).foregroundStyle(.secondary)
                }
                if !message.text.isEmpty || !mine {
                    Text(message.text.isEmpty ? "…" : message.text)
                        .textSelection(.enabled)
                        .padding(10)
                        .background(mine ? Color.accentColor.opacity(0.18) : Color.secondary.opacity(0.12),
                                    in: RoundedRectangle(cornerRadius: 14))
                        .foregroundStyle(message.failed ? .red : .primary)
                }
                if !mine && !message.source.isEmpty {
                    Text(message.source == "desktop" ? "your computer" : "this device")
                        .font(.caption2).foregroundStyle(.secondary)
                }
            }
            if !mine { Spacer(minLength: 40) }
        }
    }
}

#if os(iOS)
/// The camera, for a photo to send with a message.
struct CameraPicker: UIViewControllerRepresentable {
    let onPhoto: @MainActor (Data) -> Void
    @Environment(\.dismiss) private var dismiss

    func makeUIViewController(context: Context) -> UIImagePickerController {
        let vc = UIImagePickerController()
        vc.sourceType = .camera
        vc.delegate = context.coordinator
        return vc
    }

    func updateUIViewController(_ vc: UIImagePickerController, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    @MainActor final class Coordinator: NSObject, UIImagePickerControllerDelegate, UINavigationControllerDelegate {
        let parent: CameraPicker
        init(_ p: CameraPicker) { parent = p }

        func imagePickerController(_ picker: UIImagePickerController, didFinishPickingMediaWithInfo info: [UIImagePickerController.InfoKey: Any]) {
            if let img = info[.originalImage] as? UIImage, let d = img.jpegData(compressionQuality: 0.9) { parent.onPhoto(d) }
            parent.dismiss()
        }

        func imagePickerControllerDidCancel(_ picker: UIImagePickerController) { parent.dismiss() }
    }
}
#endif
