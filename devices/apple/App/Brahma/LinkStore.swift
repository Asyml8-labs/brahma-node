// SPDX-License-Identifier: AGPL-3.0-only
import BrahmaDevice
import Foundation
import Security

/// The pairing link holds the device key, so it lives only in the Keychain, readable while the
/// device is unlocked and never synced or restored to another device
/// (kSecAttrAccessibleWhenUnlockedThisDeviceOnly).
enum LinkStore {
    private static let service = "ai.brahma.device"
    private static let account = "attach-link"

    private static var base: [String: Any] {
        [kSecClass as String: kSecClassGenericPassword,
         kSecAttrService as String: service,
         kSecAttrAccount as String: account]
    }

    static func load() -> AttachLink? {
        var q = base
        q[kSecReturnData as String] = true
        q[kSecMatchLimit as String] = kSecMatchLimitOne
        var out: CFTypeRef?
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data,
              let text = String(data: data, encoding: .utf8) else { return nil }
        return try? AttachLink.parse(text)
    }

    static func save(_ link: AttachLink) throws {
        let data = Data(link.url().utf8)
        SecItemDelete(base as CFDictionary)
        var add = base
        add[kSecValueData as String] = data
        add[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        add[kSecAttrSynchronizable as String] = false
        let status = SecItemAdd(add as CFDictionary, nil)
        guard status == errSecSuccess else { throw NSError(domain: NSOSStatusErrorDomain, code: Int(status)) }
    }

    static func delete() {
        SecItemDelete(base as CFDictionary)
    }
}
