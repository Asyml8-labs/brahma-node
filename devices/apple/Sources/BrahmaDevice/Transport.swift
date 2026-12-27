// SPDX-License-Identifier: AGPL-3.0-only
import Foundation

/// One WebSocket connection to the parent, carrying binary messages only.
public protocol AttachTransport: AnyObject, Sendable {
    func send(_ data: Data) async throws
    /// The next binary message. A text message is a protocol violation and throws.
    func receive() async throws -> Data
    /// Closes the connection (idempotent). A pending receive() then throws.
    func close()
}

public protocol AttachConnector: Sendable {
    func connect(_ url: URL) async throws -> any AttachTransport
}

public enum TransportError: Error, Equatable, CustomStringConvertible {
    case textMessage, closed, timeout

    public var description: String {
        switch self {
        case .textMessage: "the parent sent a text message"
        case .closed: "connection closed"
        case .timeout: "timed out"
        }
    }
}

/// URLSessionWebSocketTask (iOS 13+, macOS 10.15+): a plain `ws://` connection on the LAN. The
/// frames inside are AES-GCM sealed after the handshake, so the link itself needs no TLS.
public final class WebSocketTransport: AttachTransport, @unchecked Sendable {
    private let session: URLSession
    private let task: URLSessionWebSocketTask

    public init(url: URL) {
        let config = URLSessionConfiguration.ephemeral
        config.waitsForConnectivity = false
        config.timeoutIntervalForRequest = 30          // heartbeats every 2 s keep it well inside this
        config.httpCookieStorage = nil
        config.urlCache = nil
        config.httpShouldSetCookies = false
        session = URLSession(configuration: config)
        task = session.webSocketTask(with: url)
        task.maximumMessageSize = Framing.maxMessage
        task.resume()
    }

    public func send(_ data: Data) async throws {
        try await task.send(.data(data))
    }

    public func receive() async throws -> Data {
        let task = self.task
        return try await withTaskCancellationHandler {
            switch try await task.receive() {
            case .data(let d): return d
            case .string: throw TransportError.textMessage
            @unknown default: throw TransportError.textMessage
            }
        } onCancel: {
            task.cancel(with: .goingAway, reason: nil)
        }
    }

    public func close() {
        task.cancel(with: .normalClosure, reason: nil)
        session.finishTasksAndInvalidate()
    }
}

public struct WebSocketConnector: AttachConnector {
    public init() {}
    public func connect(_ url: URL) async throws -> any AttachTransport { WebSocketTransport(url: url) }
}
