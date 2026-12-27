// SPDX-License-Identifier: AGPL-3.0-only
// Brahma Android app: play the startup sound once per app process, when the node
// comes up successfully: the encrypted attach session to the user's own node is
// established, or (phone-only users) the on-device model has loaded. Never on
// failure, on the activation screen, or on reconnects.
//
// res/raw/brahma_startup_full.ogg is assets/sounds/brahma_startup_full.ogg. Called by
// ServeService when the attach session first reaches AttachState.SERVING, and by
// MainActivity when the phone's own node (NodeService) first answers its /api.
// Both run in the app's main process, so the guard covers either mode.
//
// Silent when the phone is on vibrate or silent, so it never surprises anyone.

package ai.brahma.device

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioManager
import android.media.MediaPlayer
import java.util.concurrent.atomic.AtomicBoolean

object StartupSound {
    private val played = AtomicBoolean(false)

    fun play(context: Context) {
        if (!played.compareAndSet(false, true)) return
        val audio = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
        if (audio.ringerMode != AudioManager.RINGER_MODE_NORMAL) return

        val player = MediaPlayer()
        try {
            player.setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANCE_SONIFICATION)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SONIFICATION)
                    .build()
            )
            context.resources.openRawResourceFd(R.raw.brahma_startup_full).use { afd ->
                player.setDataSource(afd.fileDescriptor, afd.startOffset, afd.length)
            }
            player.setOnPreparedListener { it.start() }
            player.setOnCompletionListener { it.release() }
            player.setOnErrorListener { mp, _, _ -> mp.release(); true }
            player.prepareAsync()
        } catch (e: Exception) {
            player.release()
        }
    }
}
