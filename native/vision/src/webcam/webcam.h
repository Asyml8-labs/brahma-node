// SPDX-License-Identifier: AGPL-3.0-only
// What webcam/native.rs calls: one camera, in mac.m or windows.cpp.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct brahma_webcam brahma_webcam;

// Rows of four bytes a pixel, blue first; `stride` is negative when the last row comes first.
typedef void (*brahma_webcam_take)(void *to, const uint8_t *top, ptrdiff_t stride, size_t width, size_t height);

// Opens camera number `n` as near to this size as it can. NULL, with why in `error`, when it can't.
brahma_webcam *brahma_webcam_open(size_t n, size_t width, size_t height, char *error, size_t error_size);

// Gives the next picture to `take`: 1 when it did, 0 when none came for a moment, -1 with why in
// `error` when no more will come. The bytes are only good during the call.
int brahma_webcam_next(brahma_webcam *, brahma_webcam_take take, void *to, char *error, size_t error_size);

void brahma_webcam_close(brahma_webcam *);

#ifdef __cplusplus
}
#endif
