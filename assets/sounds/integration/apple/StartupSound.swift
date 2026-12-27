// SPDX-License-Identifier: AGPL-3.0-only
// Brahma iPhone/iPad app: play the startup sound once per launch, when the node
// comes up successfully: the attach session to the user's own node is
// established, or (phone-only users) the on-device model has loaded. Never on
// failure, on the activation screen, or on reconnects.
//
// Add brahma_startup_full.m4a to the app target (Copy Bundle Resources).
// Call where AppModel first sees DeviceRunner report .serving (the statusUpdates
// loop), and later where the on-device model finishes loading:
//     StartupSound.shared.play()
//
// Uses the .ambient category: mixes with the user's music and stays silent when
// the ring/silent switch is set to silent.

import AVFoundation

@MainActor
final class StartupSound {
    static let shared = StartupSound()
    private var player: AVAudioPlayer?
    private var played = false

    func play() {
        guard !played,
              let url = Bundle.main.url(forResource: "brahma_startup_full", withExtension: "m4a")
        else { return }
        played = true
        do {
            try AVAudioSession.sharedInstance().setCategory(.ambient, options: [.mixWithOthers])
            try AVAudioSession.sharedInstance().setActive(true)
            player = try AVAudioPlayer(contentsOf: url)
            player?.prepareToPlay()
            player?.play()
        } catch {
            player = nil
        }
    }
}
