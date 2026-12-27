// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

import android.content.ContentProvider
import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.net.Uri
import android.os.ParcelFileDescriptor
import java.io.File
import java.io.FileNotFoundException

/**
 * The one file the camera app writes a photo to (content://<package>.capture/photo.jpg), so a
 * photo for the chat is full size without AndroidX's FileProvider. Not exported: the camera gets
 * a one-time write grant on the URI.
 */
class CaptureProvider : ContentProvider() {
    override fun onCreate() = true

    override fun openFile(uri: Uri, mode: String): ParcelFileDescriptor {
        if (uri.lastPathSegment != NAME) throw FileNotFoundException(uri.toString())
        val f = file(context ?: throw FileNotFoundException("no context"))
        return ParcelFileDescriptor.open(f, ParcelFileDescriptor.parseMode(mode))
    }

    override fun getType(uri: Uri) = "image/jpeg"
    override fun query(uri: Uri, p: Array<out String>?, s: String?, a: Array<out String>?, o: String?): Cursor? = null
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, s: String?, a: Array<out String>?) = 0
    override fun update(uri: Uri, v: ContentValues?, s: String?, a: Array<out String>?) = 0

    companion object {
        private const val NAME = "photo.jpg"

        private fun file(ctx: Context) = File(ctx.cacheDir, NAME).also { if (!it.exists()) it.createNewFile() }

        fun uri(ctx: Context): Uri {
            file(ctx)
            return Uri.parse("content://${ctx.packageName}.capture/$NAME")
        }
    }
}
