// SPDX-License-Identifier: AGPL-3.0-only
package ai.brahma.device

/**
 * How the app names the parent node: "node 10405 at 192.168.68.50:47180". A pairing link's `name`
 * is the device's own name (`brahma device pair --name`), never the parent's, so it is shown as
 * "This device" and never here.
 */
internal fun parentLabel(endpoint: String, nodeId: Long): String =
    if (nodeId != 0L) "node $nodeId at $endpoint" else endpoint
