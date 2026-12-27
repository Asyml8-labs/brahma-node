// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.attach.Link
import android.content.Context
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/**
 * The pairing link, encrypted with an AES-256-GCM key that lives in the Android Keystore (never
 * exported from secure hardware where the device has it). Only the ciphertext and IV are kept in
 * app-private preferences, which are excluded from backup and device transfer.
 */
class LinkStore(context: Context) {
    private val prefs = context.applicationContext.getSharedPreferences("pairing", Context.MODE_PRIVATE)

    private fun keystore(): KeyStore = KeyStore.getInstance(KEYSTORE).apply { load(null) }

    private fun key(create: Boolean): SecretKey? {
        (keystore().getKey(ALIAS, null) as? SecretKey)?.let { return it }
        if (!create) return null
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEYSTORE)
        gen.init(
            KeyGenParameterSpec.Builder(ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .setRandomizedEncryptionRequired(true)
                .build(),
        )
        return gen.generateKey()
    }

    @Synchronized
    fun save(link: Link) {
        val cipher = Cipher.getInstance(TRANSFORM)
        cipher.init(Cipher.ENCRYPT_MODE, key(create = true))
        cipher.updateAAD(AAD)
        val plain = link.url().toByteArray(Charsets.UTF_8)
        val ct = cipher.doFinal(plain)
        plain.fill(0)
        prefs.edit()
            .putString("iv", Base64.encodeToString(cipher.iv, Base64.NO_WRAP))
            .putString("ct", Base64.encodeToString(ct, Base64.NO_WRAP))
            .apply()
    }

    /** The stored link, or null if there is none or it no longer decrypts (e.g. the key was reset). */
    @Synchronized
    fun load(): Link? {
        val iv = prefs.getString("iv", null) ?: return null
        val ct = prefs.getString("ct", null) ?: return null
        return try {
            val k = key(create = false) ?: return null
            val cipher = Cipher.getInstance(TRANSFORM)
            cipher.init(Cipher.DECRYPT_MODE, k, GCMParameterSpec(128, Base64.decode(iv, Base64.NO_WRAP)))
            cipher.updateAAD(AAD)
            val plain = cipher.doFinal(Base64.decode(ct, Base64.NO_WRAP))
            val link = Link.parse(String(plain, Charsets.UTF_8))
            plain.fill(0)
            link
        } catch (_: Exception) {
            null
        }
    }

    @Synchronized
    fun clear() {
        prefs.edit().clear().apply()
        try {
            keystore().deleteEntry(ALIAS)
        } catch (_: Exception) {
        }
    }

    private companion object {
        const val KEYSTORE = "AndroidKeyStore"
        const val ALIAS = "brahma-pairing-v1"
        const val TRANSFORM = "AES/GCM/NoPadding"
        val AAD = "brahma-pairing-link-v1".toByteArray(Charsets.UTF_8)
    }
}

/** Plain settings (nothing secret). */
class Prefs(context: Context) {
    private val p = context.applicationContext.getSharedPreferences("settings", Context.MODE_PRIVATE)

    var chargingOnly: Boolean
        get() = p.getBoolean("charging_only", true)
        set(v) = p.edit().putBoolean("charging_only", v).apply()

    /** The user's cap on weights held, MiB. */
    var budgetMb: Int
        get() = p.getInt("budget_mb", DEFAULT_BUDGET_MB)
        set(v) = p.edit().putInt("budget_mb", v.coerceIn(MIN_BUDGET_MB, MAX_BUDGET_MB)).apply()

    companion object {
        const val DEFAULT_BUDGET_MB = 1024
        const val MIN_BUDGET_MB = 64
        const val MAX_BUDGET_MB = 16384
    }
}
