// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import ai.brahma.chat.Pairing
import android.net.Uri
import java.net.URI

/** Pairing links that reach the app (from the computer's QR code, a tap or a paste). */
object PairLinks {
    fun phoneLink(uri: Uri?): URI? = uri?.toString()?.let { Pairing.anyLink(it) }
}
