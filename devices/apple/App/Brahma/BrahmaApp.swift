// SPDX-License-Identifier: AGPL-3.0-only
import BrahmaDevice
import SwiftUI

@main
struct BrahmaApp: App {
    @State private var model = AppModel(platform: IOSPlatform())
    @State private var chat = ChatModel()
    @Environment(\.scenePhase) private var phase

    var body: some Scene {
        WindowGroup {
            ChatView(chat: chat, host: model)
                .onOpenURL { url in
                    // mybrahma://phone?link=... pairs the chat; brahma-attach:// lends memory
                    if url.scheme == "mybrahma" { chat.open(url: url) } else { model.open(url: url) }
                }
        }
        .onChange(of: phase, initial: true) { _, p in
            switch p {
            case .active: model.scenePhaseChanged(.active)
            case .inactive: model.scenePhaseChanged(.inactive)
            case .background: model.scenePhaseChanged(.background)
            @unknown default: model.scenePhaseChanged(.background)
            }
        }
    }
}
