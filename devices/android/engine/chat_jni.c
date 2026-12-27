// SPDX-License-Identifier: AGPL-3.0-only
// JNI for ai.brahma.device.OfflineEngine over Brahma's engine C API (native/mobile/include/
// brahma_mobile.h): the phone's own model when it is away from the desktop. Strings cross as
// UTF-16 (NewString), never JNI's modified UTF-8, so emoji and other 4-byte characters survive.
#include <jni.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "brahma_mobile.h"

static jstring utf16(JNIEnv *env, const char *s) {
    size_t n = strlen(s);
    jchar *out = malloc((n + 1) * sizeof(jchar));
    if (!out) return NULL;
    size_t j = 0;
    const unsigned char *p = (const unsigned char *)s;
    for (size_t i = 0; i < n;) {
        uint32_t c = p[i];
        int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (len == 0 || i + len > n) { out[j++] = 0xFFFD; i++; continue; }
        if (len == 2) c = ((c & 0x1F) << 6) | (p[i + 1] & 0x3F);
        else if (len == 3) c = ((c & 0x0F) << 12) | ((p[i + 1] & 0x3F) << 6) | (p[i + 2] & 0x3F);
        else if (len == 4) c = ((c & 0x07) << 18) | ((p[i + 1] & 0x3F) << 12) | ((p[i + 2] & 0x3F) << 6) | (p[i + 3] & 0x3F);
        i += len;
        if (c >= 0x10000) {
            c -= 0x10000;
            out[j++] = (jchar)(0xD800 + (c >> 10));
            out[j++] = (jchar)(0xDC00 + (c & 0x3FF));
        } else {
            out[j++] = (jchar)c;
        }
    }
    jstring r = (*env)->NewString(env, out, (jsize)j);
    free(out);
    return r;
}

// A Java String as NUL-terminated UTF-8 (the engine's strings); free() it.
static char *utf8(JNIEnv *env, jstring js) {
    if (!js) return NULL;
    jsize n = (*env)->GetStringLength(env, js);
    const jchar *u = (*env)->GetStringChars(env, js, NULL);
    char *out = malloc((size_t)n * 3 + 1);
    size_t j = 0;
    for (jsize i = 0; out && i < n; i++) {
        uint32_t c = u[i];
        if (c >= 0xD800 && c < 0xDC00 && i + 1 < n && u[i + 1] >= 0xDC00 && u[i + 1] < 0xE000) {
            c = 0x10000 + ((c - 0xD800) << 10) + (u[++i] - 0xDC00);
        } else if (c >= 0xD800 && c < 0xE000) {
            c = 0xFFFD;
        }
        if (c < 0x80) out[j++] = (char)c;
        else if (c < 0x800) { out[j++] = (char)(0xC0 | (c >> 6)); out[j++] = (char)(0x80 | (c & 0x3F)); }
        else if (c < 0x10000) { out[j++] = (char)(0xE0 | (c >> 12)); out[j++] = (char)(0x80 | ((c >> 6) & 0x3F)); out[j++] = (char)(0x80 | (c & 0x3F)); }
        else { out[j++] = (char)(0xF0 | (c >> 18)); out[j++] = (char)(0x80 | ((c >> 12) & 0x3F)); out[j++] = (char)(0x80 | ((c >> 6) & 0x3F)); out[j++] = (char)(0x80 | (c & 0x3F)); }
    }
    (*env)->ReleaseStringChars(env, js, u);
    if (out) out[j] = 0;
    return out;
}

JNIEXPORT jlong JNICALL
Java_ai_brahma_device_OfflineEngine_nOpen(JNIEnv *env, jclass cls, jstring jdir, jstring jopts) {
    (void)cls;
    char *dir = utf8(env, jdir), *opts = utf8(env, jopts), *err = NULL;
    BrahmaChat *c = brahma_open(dir, opts, &err);
    free(dir);
    free(opts);
    if (!c) {
        jclass ex = (*env)->FindClass(env, "java/io/IOException");
        (*env)->ThrowNew(env, ex, err ? err : "could not open the model");
        brahma_free(err);
        return 0;
    }
    return (jlong)(intptr_t)c;
}

struct sink {
    JNIEnv *env;
    jobject obj;
    jmethodID text;
};

static int on_text(void *user, const char *text) {
    struct sink *s = user;
    jstring js = utf16(s->env, text);
    jboolean more = (*s->env)->CallBooleanMethod(s->env, s->obj, s->text, js);
    (*s->env)->DeleteLocalRef(s->env, js);
    if ((*s->env)->ExceptionCheck(s->env)) return 0;   // the exception reaches Kotlin on return
    return more ? 1 : 0;
}

JNIEXPORT jstring JNICALL
Java_ai_brahma_device_OfflineEngine_nReply(JNIEnv *env, jclass cls, jlong h, jstring jmsgs, jstring jgen, jobject jsink) {
    (void)cls;
    jclass sc = (*env)->GetObjectClass(env, jsink);
    struct sink s = {env, jsink, (*env)->GetMethodID(env, sc, "text", "(Ljava/lang/String;)Z")};
    if (!s.text) return NULL;
    char *msgs = utf8(env, jmsgs), *gen = utf8(env, jgen);
    char *done = brahma_reply((const BrahmaChat *)(intptr_t)h, msgs, gen, on_text, &s);
    free(msgs);
    free(gen);
    jstring r = done ? utf16(env, done) : NULL;
    brahma_free(done);
    return r;
}

JNIEXPORT void JNICALL
Java_ai_brahma_device_OfflineEngine_nCancel(JNIEnv *env, jclass cls, jlong h) {
    (void)env; (void)cls;
    brahma_cancel((const BrahmaChat *)(intptr_t)h);
}

JNIEXPORT void JNICALL
Java_ai_brahma_device_OfflineEngine_nClose(JNIEnv *env, jclass cls, jlong h) {
    (void)env; (void)cls;
    brahma_close((BrahmaChat *)(intptr_t)h);
}
