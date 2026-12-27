/* SPDX-License-Identifier: AGPL-3.0-only */
/* Brahma's engine for the phone and tablet apps (native/mobile/src/lib.rs).
 * Strings are UTF-8 and NUL-terminated; arguments and results are JSON. Free every string the
 * library returns with brahma_free. */
#ifndef BRAHMA_MOBILE_H
#define BRAHMA_MOBILE_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct BrahmaChat BrahmaChat;

/* Called with each piece of reply text (valid only during the call). Return nonzero to go on,
 * 0 to stop the reply. */
typedef int (*brahma_text_cb)(void *user, const char *text);

/* Opens a converted model folder (arch.json, dense.safetensors, experts/, tokenizer/ with the
 * tokenizer and its chat template).
 * options_json (may be NULL): {"dtype":"q8_0","kv":"f16","expert_budget_mb":1024,"threads":4}.
 * NULL on failure, with the reason in *err (free it with brahma_free). */
BrahmaChat *brahma_open(const char *dir, const char *options_json, char **err);

/* The assistant's reply to messages_json ([{"role":"user","content":"..."}]), streamed to cb.
 * Blocks until it ends: call it off the UI thread. generate_json (may be NULL):
 * {"temperature":0.7,"top_p":0.9,"top_k":0,"repetition_penalty":1.0,"max_tokens":512,"seed":1,
 *  "now":"YYYY-MM-DDTHH:MM:SS"} ("now": the time the chat template prints; the device's local time
 *  when absent). Returns {"reason":"stop"|"length"|"cancel","prompt_tokens":..,
 * "new_tokens":..,"tok_s":..,"expert_reads":..} or {"error":"..."}. */
char *brahma_reply(const BrahmaChat *chat, const char *messages_json, const char *generate_json,
                   brahma_text_cb cb, void *user);

/* Stops the reply in progress (any thread). */
void brahma_cancel(const BrahmaChat *chat);

/* Closes a model (no reply may be running on it). */
void brahma_close(BrahmaChat *chat);

void brahma_free(char *s);

#ifdef __cplusplus
}
#endif

#endif
