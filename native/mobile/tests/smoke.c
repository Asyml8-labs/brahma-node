/* SPDX-License-Identifier: AGPL-3.0-only */
/* A C program on the C API, as Swift and the Android shim use it:
 * cc tests/smoke.c -Iinclude -L../target/release -lbrahma_mobile -o /tmp/smoke && /tmp/smoke <dir> <msg> */
#include <stdio.h>
#include "brahma_mobile.h"

static int print(void *user, const char *text) {
    (void)user;
    fputs(text, stdout);
    fflush(stdout);
    return 1;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    char *err = NULL;
    BrahmaChat *c = brahma_open(argv[1], "{\"dtype\":\"q8_0\",\"expert_budget_mb\":1536}", &err);
    if (!c) { fprintf(stderr, "open: %s\n", err); brahma_free(err); return 1; }
    char msgs[1024];
    snprintf(msgs, sizeof msgs, "[{\"role\":\"user\",\"content\":\"%s\"}]", argv[2]);
    char *done = brahma_reply(c, msgs, "{\"max_tokens\":48,\"now\":\"2026-12-20T12:00:00\"}", print, NULL);
    printf("\n%s\n", done);
    brahma_free(done);
    brahma_close(c);
    return 0;
}
