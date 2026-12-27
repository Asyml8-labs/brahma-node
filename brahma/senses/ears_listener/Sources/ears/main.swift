// SPDX-License-Identifier: AGPL-3.0-only
// Brahma ears: adapted from the owner's claude-ears listener (same author) for Brahma's
// senses host (native/dataplane/src/senses/). Changes from claude-ears: Brahma bundle id and
// permission strings, exit when stdin closes (the host went away, so the mic must stop),
// and --file mode (transcribe a WAV/AIFF instead of the mic, for tests and measurements).
//
// ears — listens to the Mac microphone (and optionally the Mac's sound output),
// transcribes on-device with Apple's SpeechAnalyzer, and prints one JSON line per
// finished utterance on stdout, tagged with who spoke.
//
// stdout: {"type":"utterance","speaker":"me"|"others","text":"...","ts":"ISO8601","seconds":3.2}
//         {"type":"partial","speaker":"me"|"others","text":"..."}
//         {"type":"status","state":"listening"|"paused"|"error", ...}
// stdin:  "pause" | "resume" | "rest N" | "wake" | "quit"   (one command per line)
//         "rest N" turns the microphone off and finishes what was said ({"state":"resting","rest":N} follows);
//         "wake" turns it on again at once, as the speech model stays loaded
// Logs go to stderr.
//
// Speakers: the microphone is "me". With --system-audio, whatever the Mac plays
// (Zoom, Meet, FaceTime, a video) is captured directly and tagged "others". When the
// call comes out of the speakers, the mic hears it too, so mic input is ignored while
// the other side is talking, unless --headphones says there is no such echo.
//
// Options:
//   --locale en-US      speech locale (default: system locale)
//   --pause-ms 500      this much silence ends a phrase
//   --partial           also print partial lines while someone is speaking
//   --accurate          Apple's slower, batchier mode (default is fast results)
//   --system-audio      also transcribe everything the Mac plays as "others"
//   --app zoom          ...only this app's sound (zoom, teams, meet, facetime, slack,
//                       webex, or a bundle id prefix); repeatable; implies --system-audio
//                       Both need System Audio Recording permission for the terminal app.
//   --headphones        don't ignore the mic while others talk (no speaker echo)
//   --file PATH         transcribe this audio file instead of the mic, then exit
//   --realtime          with --file: feed the file at real-time pace (measures live latency);
//                       utterances then carry "t_audio", the file position when they were emitted

import AVFoundation
import Foundation
import CoreAudio
import Speech

// MARK: - Options

// Friendly names for --app -> bundle id prefixes (helpers included).
let appAliases: [String: [String]] = [
    "zoom": ["us.zoom"],
    "teams": ["com.microsoft.teams"],
    "meet": ["com.google.chrome", "com.apple.safari", "company.thebrowser", "org.mozilla.firefox"],
    "facetime": ["com.apple.facetime", "com.apple.avconferenced"],
    "slack": ["com.tinyspeck.slackmacgap"],
    "webex": ["com.cisco.webex"],
]

struct Options {
    var locale = Locale.current
    var pauseMs = 500
    var partials = false
    var accurate = false
    var systemAudio = false
    var headphones = false
    var apps: [String] = []
    var file: String?
    var realtime = false

    init(_ args: [String]) {
        var it = args.dropFirst().makeIterator()
        while let a = it.next() {
            switch a {
            case "--locale": if let v = it.next() { locale = Locale(identifier: v) }
            case "--pause-ms": if let v = it.next(), let n = Int(v) { pauseMs = n }
            case "--partial": partials = true
            case "--accurate": accurate = true
            case "--system-audio": systemAudio = true
            case "--headphones": headphones = true
            case "--app": if let v = it.next() { systemAudio = true; apps += appAliases[v.lowercased()] ?? [v] }
            case "--file": file = it.next()
            case "--realtime": realtime = true
            case "-h", "--help":
                print("usage: ears [--locale en-US] [--pause-ms 500] [--partial] [--accurate] [--system-audio] [--app zoom] [--headphones] [--file PATH [--realtime]]")
                exit(0)
            default: log("ignoring unknown argument \(a)")
            }
        }
    }
}

// MARK: - Output helpers

let outLock = NSLock()
func emit(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj),
          let line = String(data: data, encoding: .utf8) else { return }
    outLock.lock(); defer { outLock.unlock() }
    FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
}

func log(_ s: String) {
    FileHandle.standardError.write("[ears] \(s)\n".data(using: .utf8)!)
}

let iso = ISO8601DateFormatter()

/// --file --realtime: seconds since the file started playing in (nil when listening to the mic).
/// With real-time pacing this is the file position, and it keeps counting after the file ends.
final class FilePosition: @unchecked Sendable {
    private let lock = NSLock()
    private var start: Date?
    func begin() { lock.lock(); start = Date(); lock.unlock() }
    func get() -> Double? { lock.lock(); defer { lock.unlock() }; return start.map { Date().timeIntervalSince($0) } }
}
let filePosition = FilePosition()
func err(_ m: String) -> NSError { NSError(domain: "ears", code: 1, userInfo: [NSLocalizedDescriptionKey: m]) }

// MARK: - Utterance assembly
// Latency matters more than tidy sentences: every final phrase is emitted the
// moment it arrives. A simple energy detector on the raw signal tells us when the
// speaker has actually gone quiet; after `pause` of real silence we ask the
// analyzer to finalize now rather than waiting for its own, much later, decision.

/// Thread-safe "when did we last hear a voice" tracker fed from the audio thread.
final class VoiceActivity: @unchecked Sendable {
    private let lock = NSLock()
    private var lastVoice = Date.distantPast
    private var noise: Float = 0.003

    func update(_ pcm: AVAudioPCMBuffer) {
        guard let ch = pcm.floatChannelData?[0], pcm.frameLength > 0 else { return }
        var sum: Float = 0
        for i in 0..<Int(pcm.frameLength) { sum += ch[i] * ch[i] }
        let rms = (sum / Float(pcm.frameLength)).squareRoot()
        lock.lock(); defer { lock.unlock() }
        let voiced = rms > max(0.006, noise * 3)
        if voiced { lastVoice = Date() }
        // Track the noise floor: fall quickly, rise slowly.
        noise = rms < noise ? noise * 0.7 + rms * 0.3 : noise + (rms - noise) * 0.002
    }

    var silentFor: TimeInterval { lock.lock(); defer { lock.unlock() }; return Date().timeIntervalSince(lastVoice) }
}

actor UtteranceBuffer {
    private var volatile = ""
    private var startedAt: Date?
    private var finalizeAsked = false
    private let pause: TimeInterval
    private let speaker: String

    init(pauseMs: Int, speaker: String) { pause = Double(pauseMs) / 1000; self.speaker = speaker }

    /// Returns true when the in-progress text actually changed.
    func partial(_ s: String) -> Bool {
        let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
        guard t != volatile else { return false }
        volatile = t
        finalizeAsked = false
        if startedAt == nil, !t.isEmpty { startedAt = Date() }
        return true
    }

    func addFinal(_ s: String) {
        // Forced finalization can leave stray leading punctuation ("-... ask him", ". who's").
        let t = String(s.drop(while: { $0.isWhitespace || ".,-…–—".contains($0) }))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        volatile = ""; finalizeAsked = false
        guard !t.isEmpty else { return }
        let start = startedAt ?? Date()
        var u: [String: Any] = ["type": "utterance", "speaker": speaker, "text": t, "ts": iso.string(from: start),
                                "seconds": (Date().timeIntervalSince(start) * 10).rounded() / 10]
        if let p = filePosition.get() { u["t_audio"] = (p * 1000).rounded() / 1000 }
        emit(u)
        startedAt = nil
    }

    /// Whether there are words that are not final yet.
    var unfinished: Bool { !volatile.isEmpty }

    /// True once per pause: there is unfinished text and the input has been quiet long enough.
    func shouldFinalize(silentFor: TimeInterval) -> Bool {
        guard !volatile.isEmpty, !finalizeAsked, silentFor >= pause else { return false }
        finalizeAsked = true
        return true
    }
}

// MARK: - One audio source -> one transcriber

final class Pipeline: @unchecked Sendable {
    let speaker: String
    let buffer: UtteranceBuffer
    let vad = VoiceActivity()
    private var inputBuilder: AsyncStream<AnalyzerInput>.Continuation!
    private(set) var analyzer: SpeechAnalyzer!
    private var targetFormat: AVAudioFormat!
    private var converter: AVAudioConverter?
    private let convLock = NSLock()
    /// Return false to drop a buffer (used to ignore speaker echo on the mic).
    var gate: (() -> Bool)?

    init(speaker: String, pauseMs: Int) {
        self.speaker = speaker
        buffer = UtteranceBuffer(pauseMs: pauseMs, speaker: speaker)
    }

    func start(locale: Locale, accurate: Bool, partials: Bool) async throws {
        let transcriber = SpeechTranscriber(
            locale: locale,
            transcriptionOptions: [],
            reportingOptions: accurate ? [.volatileResults] : [.volatileResults, .fastResults],
            attributeOptions: [])
        if let req = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
            log("downloading speech model for \(locale.identifier) (one time)…")
            try await req.downloadAndInstall()
        }
        analyzer = SpeechAnalyzer(
            modules: [transcriber],
            options: .init(priority: .userInitiated, modelRetention: .processLifetime))
        guard let fmt = await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber]) else {
            throw err("No compatible audio format for the speech analyzer.")
        }
        targetFormat = fmt
        try await analyzer.prepareToAnalyze(in: fmt) // load the model before audio arrives

        let (stream, builder) = AsyncStream<AnalyzerInput>.makeStream()
        inputBuilder = builder

        let buf = buffer, speaker = speaker
        Task {
            do {
                for try await result in transcriber.results {
                    let s = String(result.text.characters)
                    if result.isFinal {
                        await buf.addFinal(s)
                    } else if await buf.partial(s), partials, !s.isEmpty {
                        emit(["type": "partial", "speaker": speaker, "text": s.trimmingCharacters(in: .whitespaces)])
                    }
                }
            } catch {
                emit(["type": "status", "state": "error", "message": "\(speaker): \(error)"])
            }
        }

        // Pause detector: once the input goes quiet, finalize immediately.
        let an = analyzer!, vad = vad
        Task {
            while true {
                try? await Task.sleep(for: .milliseconds(50))
                if await buf.shouldFinalize(silentFor: vad.silentFor) {
                    do { try await an.finalize(through: nil) } catch { log("finalize: \(error)") }
                }
            }
        }

        try await analyzer.start(inputSequence: stream)
    }

    func feed(_ pcm: AVAudioPCMBuffer) {
        guard let targetFormat, pcm.frameLength > 0 else { return }
        if let gate, !gate() { return }
        vad.update(pcm)
        convLock.lock(); defer { convLock.unlock() }
        if converter == nil || converter!.inputFormat != pcm.format {
            converter = AVAudioConverter(from: pcm.format, to: targetFormat)
        }
        guard let converter else { return }
        let ratio = targetFormat.sampleRate / pcm.format.sampleRate
        let cap = AVAudioFrameCount(Double(pcm.frameLength) * ratio) + 32
        guard let out = AVAudioPCMBuffer(pcmFormat: targetFormat, frameCapacity: cap) else { return }
        var consumed = false
        var error: NSError?
        converter.convert(to: out, error: &error) { _, status in
            if consumed { status.pointee = .noDataNow; return nil }
            consumed = true; status.pointee = .haveData; return pcm
        }
        if let error { log("\(speaker) convert error: \(error)"); return }
        if out.frameLength > 0 { inputBuilder.yield(AnalyzerInput(buffer: out)) }
    }

    /// Finishes what was said so far, and waits until it is out.
    func finish() async {
        try? await analyzer?.finalize(through: nil)
        for i in 0..<40 { // its last result is on its way: 2 s at most
            try? await Task.sleep(for: .milliseconds(50))
            if i >= 2, await !buffer.unfinished { return }
        }
    }

    func finalize() { let an = analyzer; Task { try? await an?.finalize(through: nil) } }

    func stop() async {
        inputBuilder?.finish()
        try? await analyzer?.finalizeAndFinishThroughEndOfInput()
    }
}

// MARK: - System audio (what the Mac plays: the other side of a call)
// Uses a Core Audio process tap (macOS 14.4+): it records apps' sound output directly,
// before it reaches the speakers or headphones. Needs "System Audio Recording" permission.

func getProp<T>(_ obj: AudioObjectID, _ sel: AudioObjectPropertySelector, _ def: T,
                scope: AudioObjectPropertyScope = kAudioObjectPropertyScopeGlobal, qualifier: [UInt32]? = nil) -> T {
    var addr = AudioObjectPropertyAddress(mSelector: sel, mScope: scope, mElement: kAudioObjectPropertyElementMain)
    var size = UInt32(MemoryLayout<T>.size)
    var value = def
    var q = qualifier ?? []
    let status = withUnsafeMutablePointer(to: &value) { ptr in
        q.withUnsafeMutableBytes { qb in
            AudioObjectGetPropertyData(obj, &addr, UInt32(qb.count), qb.count == 0 ? nil : qb.baseAddress, &size, ptr)
        }
    }
    return status == noErr ? value : def
}

func getArray(_ obj: AudioObjectID, _ sel: AudioObjectPropertySelector) -> [AudioObjectID] {
    var addr = AudioObjectPropertyAddress(mSelector: sel, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var size: UInt32 = 0
    guard AudioObjectGetPropertyDataSize(obj, &addr, 0, nil, &size) == noErr, size > 0 else { return [] }
    var ids = [AudioObjectID](repeating: 0, count: Int(size) / 4)
    guard AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &ids) == noErr else { return [] }
    return ids
}

func getString(_ obj: AudioObjectID, _ sel: AudioObjectPropertySelector) -> String? {
    var addr = AudioObjectPropertyAddress(mSelector: sel, mScope: kAudioObjectPropertyScopeGlobal, mElement: kAudioObjectPropertyElementMain)
    var size = UInt32(MemoryLayout<CFString?>.size)
    var value: Unmanaged<CFString>?
    guard AudioObjectGetPropertyData(obj, &addr, 0, nil, &size, &value) == noErr, let v = value else { return nil }
    return v.takeRetainedValue() as String
}

let systemObject = AudioObjectID(kAudioObjectSystemObject)

/// Audio process objects whose bundle id starts with any of the prefixes.
func audioProcesses(matching prefixes: [String]) -> [AudioObjectID] {
    getArray(systemObject, kAudioHardwarePropertyProcessObjectList).filter { p in
        guard let b = getString(p, kAudioProcessPropertyBundleID)?.lowercased() else { return false }
        return prefixes.contains { b.hasPrefix($0) }
    }
}

final class SystemAudio: @unchecked Sendable {
    private let apps: [String] // bundle id prefixes; empty = everything the Mac plays
    private let onBuffer: (AVAudioPCMBuffer) -> Void
    private let queue = DispatchQueue(label: "ears.system-audio")
    private var tapID = AudioObjectID(kAudioObjectUnknown)
    private var aggID = AudioObjectID(kAudioObjectUnknown)
    private var procID: AudioDeviceIOProcID?
    private var tapped: Set<AudioObjectID> = []
    private var watcher: Task<Void, Never>?

    init(apps: [String], onBuffer: @escaping (AVAudioPCMBuffer) -> Void) {
        self.apps = apps.map { $0.lowercased() }
        self.onBuffer = onBuffer
    }

    func start() throws {
        if apps.isEmpty { try open(processes: []); return }
        // An app's audio processes come and go (Zoom starts its audio when a call
        // begins), so re-check every few seconds and re-tap when the set changes.
        watcher = Task { [weak self] in
            while !Task.isCancelled {
                guard let self else { return }
                let now = Set(audioProcesses(matching: self.apps))
                if now != self.tapped {
                    self.close()
                    if !now.isEmpty {
                        do { try self.open(processes: Array(now)); log("tapping \(now.count) audio process(es) of \(self.apps.joined(separator: ", "))") }
                        catch { log("system audio: \(error.localizedDescription)") }
                    }
                    self.tapped = now
                }
                try? await Task.sleep(for: .seconds(3))
            }
        }
        log("waiting for \(apps.joined(separator: ", ")) to play audio")
    }

    private func open(processes: [AudioObjectID]) throws {
        let desc: CATapDescription
        if processes.isEmpty {
            // Everything except ears itself.
            let me: AudioObjectID = getProp(systemObject, kAudioHardwarePropertyTranslatePIDToProcessObject,
                                            AudioObjectID(kAudioObjectUnknown), qualifier: [UInt32(bitPattern: getpid())])
            desc = CATapDescription(monoGlobalTapButExcludeProcesses: me == kAudioObjectUnknown ? [] : [me])
        } else {
            desc = CATapDescription(monoMixdownOfProcesses: processes)
        }
        desc.uuid = UUID()
        desc.isPrivate = true
        desc.muteBehavior = .unmuted // the user still hears the call

        var tap = AudioObjectID(kAudioObjectUnknown)
        var st = AudioHardwareCreateProcessTap(desc, &tap)
        guard st == noErr else { throw err("Couldn't create the audio tap (\(st)). Allow your terminal app under System Settings > Privacy & Security > Screen & System Audio Recording > System Audio Recording Only.") }
        tapID = tap

        let outDev: AudioObjectID = getProp(systemObject, kAudioHardwarePropertyDefaultSystemOutputDevice, AudioObjectID(kAudioObjectUnknown))
        guard let outUID = getString(outDev, kAudioDevicePropertyDeviceUID) else { throw err("No audio output device.") }
        let dict: [String: Any] = [
            kAudioAggregateDeviceNameKey: "ears system audio",
            kAudioAggregateDeviceUIDKey: UUID().uuidString,
            kAudioAggregateDeviceMainSubDeviceKey: outUID,
            kAudioAggregateDeviceIsPrivateKey: true,
            kAudioAggregateDeviceIsStackedKey: false,
            kAudioAggregateDeviceTapAutoStartKey: true,
            kAudioAggregateDeviceSubDeviceListKey: [[kAudioSubDeviceUIDKey: outUID]],
            kAudioAggregateDeviceTapListKey: [[kAudioSubTapDriftCompensationKey: true, kAudioSubTapUIDKey: desc.uuid.uuidString]],
        ]
        var agg = AudioObjectID(kAudioObjectUnknown)
        st = AudioHardwareCreateAggregateDevice(dict as CFDictionary, &agg)
        guard st == noErr else { close(); throw err("Couldn't create the capture device (\(st)).") }
        aggID = agg

        var asbd: AudioStreamBasicDescription = getProp(tapID, kAudioTapPropertyFormat, AudioStreamBasicDescription())
        guard asbd.mSampleRate > 0, let fmt = AVAudioFormat(streamDescription: &asbd) else { close(); throw err("Unknown tap audio format.") }

        let cb = onBuffer
        st = AudioDeviceCreateIOProcIDWithBlock(&procID, aggID, queue) { _, input, _, _, _ in
            guard let pcm = AVAudioPCMBuffer(pcmFormat: fmt, bufferListNoCopy: input, deallocator: nil) else { return }
            cb(pcm) // converted synchronously, before Core Audio reuses the buffer
        }
        guard st == noErr, let procID else { close(); throw err("Couldn't start capture (\(st)).") }
        st = AudioDeviceStart(aggID, procID)
        guard st == noErr else { close(); throw err("Couldn't start capture (\(st)).") }
    }

    private func close() {
        if aggID != kAudioObjectUnknown {
            if let procID { AudioDeviceStop(aggID, procID); AudioDeviceDestroyIOProcID(aggID, procID) }
            AudioHardwareDestroyAggregateDevice(aggID)
        }
        if tapID != kAudioObjectUnknown { AudioHardwareDestroyProcessTap(tapID) }
        procID = nil; aggID = AudioObjectID(kAudioObjectUnknown); tapID = AudioObjectID(kAudioObjectUnknown)
    }

    func stop() { watcher?.cancel(); close() }
}

// MARK: - Listener

final class Listener: @unchecked Sendable {
    let opts: Options
    let engine = AVAudioEngine()
    var paused = false
    private let micLock = NSLock()
    private var micReady = false, resting = false, restNumber = 0
    let mic: Pipeline
    var others: Pipeline?
    var system: SystemAudio?

    init(_ o: Options) {
        opts = o
        mic = Pipeline(speaker: "me", pauseMs: o.pauseMs)
    }

    /// --file: transcribe an audio file through the same pipeline as the mic, then exit.
    func runFile(_ path: String) async throws {
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: opts.locale) else {
            throw err("Locale \(opts.locale.identifier) is not supported by on-device transcription.")
        }
        try await mic.start(locale: locale, accurate: opts.accurate, partials: opts.partials)
        let f = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        let fmt = f.processingFormat, chunk: AVAudioFrameCount = 1024
        emit(["type": "status", "state": "listening", "locale": locale.identifier, "file": path])
        let t0 = Date()
        if opts.realtime { filePosition.begin() }
        var fed: AVAudioFramePosition = 0
        while fed < f.length {
            guard let buf = AVAudioPCMBuffer(pcmFormat: fmt, frameCapacity: chunk) else { break }
            try f.read(into: buf, frameCount: chunk)
            if buf.frameLength == 0 { break }
            fed += AVAudioFramePosition(buf.frameLength)
            let pos = Double(fed) / fmt.sampleRate
            if opts.realtime {
                let wait = pos - Date().timeIntervalSince(t0)
                if wait > 0 { try? await Task.sleep(for: .milliseconds(Int(wait * 1000))) }
            }
            mic.feed(buf)
        }
        if opts.realtime {           // keep "listening" to silence so the pause detector can fire
            try? await Task.sleep(for: .milliseconds(opts.pauseMs + 1500))
        }
        await mic.stop()
        try? await Task.sleep(for: .milliseconds(300))
        emit(["type": "status", "state": "done", "seconds": Double(fed) / fmt.sampleRate])
        exit(0)
    }

    func run() async throws {
        if let path = opts.file { try await runFile(path); return }
        // 1. Microphone permission
        guard await AVCaptureDevice.requestAccess(for: .audio) else {
            throw err("Microphone access denied. Enable it in System Settings > Privacy & Security > Microphone for your terminal app.")
        }

        // 2. Speech model for the locale
        guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: opts.locale) else {
            throw err("Locale \(opts.locale.identifier) is not supported by on-device transcription.")
        }
        try await mic.start(locale: locale, accurate: opts.accurate, partials: opts.partials)

        // 3. The other side of calls, from the Mac's sound output
        if opts.systemAudio {
            let p = Pipeline(speaker: "others", pauseMs: opts.pauseMs)
            try await p.start(locale: locale, accurate: opts.accurate, partials: opts.partials)
            let sys = SystemAudio(apps: opts.apps) { [weak self] pcm in
                guard let self, !self.paused else { return }
                p.feed(pcm)
            }
            try sys.start()
            others = p; system = sys
            // Played through speakers, the call reaches the mic too. Ignore the mic
            // while the other side is talking (and briefly after, for room echo).
            if !opts.headphones { mic.gate = { p.vad.silentFor > 0.4 } }
            log("capturing system audio as \"others\"\(opts.headphones ? "" : "; mic ignored while they talk")")
        }

        // 4. Microphone -> analyzer
        try startMic()
        log("listening (\(locale.identifier))")
        emit(["type": "status", "state": "listening", "locale": locale.identifier, "systemAudio": opts.systemAudio])
        micIsOn()
    }

    private func micIsOn() {
        micLock.lock(); micReady = true; let rests = resting, number = restNumber; micLock.unlock()
        if rests { rest(number) } // asked before the microphone was on
    }

    /// The microphone may be another one than last time, so its format is read anew.
    private func startMic() throws {
        let input = engine.inputNode
        input.removeTap(onBus: 0)
        let inFormat = input.outputFormat(forBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: inFormat) { [weak self] pcm, _ in
            guard let self, !self.paused else { return }
            self.mic.feed(pcm)
        }
        engine.prepare()
        try engine.start()
        log("microphone on (\(Int(inFormat.sampleRate)) Hz)")
    }

    func rest(_ number: Int) {
        micLock.lock(); defer { micLock.unlock() }
        resting = true
        restNumber = number
        guard micReady else { return }
        engine.stop()
        log("resting")
        Task {
            await mic.finish()
            emit(["type": "status", "state": "resting", "rest": number])
        }
    }

    func wake() {
        micLock.lock(); defer { micLock.unlock() }
        guard resting else { return }
        resting = false
        guard micReady else { return }
        do {
            try startMic()
            emit(["type": "status", "state": "listening"])
        } catch {
            emit(["type": "status", "state": "error", "message": error.localizedDescription])
            exit(1)
        }
    }

    func setPaused(_ p: Bool) {
        guard p != paused else { return }
        paused = p
        if p { mic.finalize(); others?.finalize() }
        emit(["type": "status", "state": p ? "paused" : "listening"])
        log(p ? "paused" : "resumed")
    }

    func stop() async {
        engine.stop()
        engine.inputNode.removeTap(onBus: 0)
        system?.stop()
        await mic.stop()
        await others?.stop()
    }
}

// MARK: - Main

setvbuf(stdout, nil, _IOLBF, 0)
let listener = Listener(Options(CommandLine.arguments))

Task {
    do { try await listener.run() } catch {
        log("fatal: \(error.localizedDescription)")
        emit(["type": "status", "state": "error", "message": error.localizedDescription])
        exit(1)
    }
}

// stdin control channel (runs on a background thread)
Thread.detachNewThread {
    while let line = readLine() {
        let words = line.lowercased().split(separator: " ")
        switch words.first {
        case "pause": listener.setPaused(true)
        case "resume": listener.setPaused(false)
        case "rest": listener.rest(words.count > 1 ? Int(words[1]) ?? 0 : 0)
        case "wake": listener.wake()
        case "quit": Task { await listener.stop(); exit(0) }
        default: break
        }
    }
    // stdin closed: the process that started us is gone, so stop listening right away.
    if listener.opts.file == nil { exit(0) }
}

signal(SIGINT) { _ in Task { await listener.stop(); exit(0) } }
signal(SIGTERM) { _ in exit(0) }

RunLoop.main.run()
