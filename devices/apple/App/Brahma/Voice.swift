// SPDX-License-Identifier: AGPL-3.0-only
import AVFoundation
import Foundation
import Observation
import Speech

/// Speaking replies: the computer's voice arrives as WAV sentences and plays in order; a reply
/// from this device's own model is read by the system voice.
@MainActor final class Voice: NSObject, AVAudioPlayerDelegate {
    private var queue: [Data] = []
    private var player: AVAudioPlayer?
    private let synth = AVSpeechSynthesizer()

    func play(_ wav: Data) {
        queue.append(wav)
        if player == nil { next() }
    }

    func say(_ text: String) {
        guard !text.isEmpty else { return }
        activate()
        synth.speak(AVSpeechUtterance(string: text))
    }

    func stop() {
        queue = []
        player?.stop()
        player = nil
        synth.stopSpeaking(at: .immediate)
    }

    private func next() {
        guard !queue.isEmpty else { player = nil; return }
        activate()
        let p = try? AVAudioPlayer(data: queue.removeFirst())
        player = p
        p?.delegate = self
        if p?.play() != true { next() }
    }

    private func activate() {
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setCategory(.playback, mode: .spokenAudio)
        try? AVAudioSession.sharedInstance().setActive(true)
        #endif
    }

    nonisolated func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) {
        Task { @MainActor in self.next() }
    }
}

/// Dictation into the message box, recognized on this device (no audio leaves it), so it works
/// with the computer and away from it alike.
@MainActor @Observable final class Listener {
    private(set) var listening = false
    private(set) var error: String?
    /// The words so far.
    private(set) var text = ""

    @ObservationIgnored private let engine = AVAudioEngine()
    @ObservationIgnored private var request: SFSpeechAudioBufferRecognitionRequest?
    @ObservationIgnored private var task: SFSpeechRecognitionTask?

    func start() async {
        error = nil
        guard await Self.authorized() else {
            error = "Allow Speech Recognition and the microphone for Brahma in Settings to talk to it."
            return
        }
        guard let rec = SFSpeechRecognizer(), rec.isAvailable, rec.supportsOnDeviceRecognition else {
            error = "This device can't recognize speech on its own in this language."
            return
        }
        do {
            #if os(iOS)
            try AVAudioSession.sharedInstance().setCategory(.record, mode: .measurement, options: .duckOthers)
            try AVAudioSession.sharedInstance().setActive(true, options: .notifyOthersOnDeactivation)
            #endif
            let req = SFSpeechAudioBufferRecognitionRequest()
            req.requiresOnDeviceRecognition = true
            req.shouldReportPartialResults = true
            request = req
            text = ""
            let input = engine.inputNode
            input.installTap(onBus: 0, bufferSize: 1024, format: input.outputFormat(forBus: 0)) { buf, _ in
                req.append(buf)
            }
            engine.prepare()
            try engine.start()
            listening = true
            task = rec.recognitionTask(with: req) { [weak self] result, err in
                let words = result?.bestTranscription.formattedString
                let final = result?.isFinal ?? false
                Task { @MainActor in
                    guard let self else { return }
                    if let words { self.text = words }
                    if err != nil || final { self.stop() }
                }
            }
        } catch {
            self.error = "The microphone didn't start: \(error.localizedDescription)"
            stop()
        }
    }

    func stop() {
        guard listening || request != nil else { return }
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        request = nil
        task?.finish()
        task = nil
        listening = false
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    private static func authorized() async -> Bool {
        let speech = await withCheckedContinuation { k in
            SFSpeechRecognizer.requestAuthorization { k.resume(returning: $0 == .authorized) }
        }
        guard speech else { return false }
        return await AVAudioApplication.requestRecordPermission()
    }
}
