// SPDX-License-Identifier: AGPL-3.0-only
// Runs the Python node inside the app's :node process (docs/android-node.md). An app targeting
// API 29+ may not exec() files it unpacked, so there is no python binary: this loads the runtime's
// libpython with dlopen and calls Py_BytesMain on the calling thread, which then is Python's main
// thread until the node exits. Environment variables are set by the caller (Os.setenv) first.
#include <android/log.h>
#include <stdio.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <jni.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TAG "BrahmaNode"

typedef int (*bytes_main_fn)(int, char **);

JNIEXPORT jint JNICALL
Java_ai_brahma_device_NodeService_runPython(JNIEnv *env, jclass cls, jstring jlib, jstring jlog, jobjectArray jargs) {
    (void)cls;
    const char *log = (*env)->GetStringUTFChars(env, jlog, NULL);
    int fd = open(log, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
    (*env)->ReleaseStringUTFChars(env, jlog, log);
    if (fd >= 0) {                      // the node's stdout and stderr: logcat would drop them
        dup2(fd, 1);
        dup2(fd, 2);
        close(fd);
    }
    const char *lib = (*env)->GetStringUTFChars(env, jlib, NULL);
    void *h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);   // GLOBAL: extension modules resolve against it
    (*env)->ReleaseStringUTFChars(env, jlib, lib);
    if (h == NULL) {
        const char *err = dlerror();
        __android_log_print(ANDROID_LOG_ERROR, TAG, "dlopen libpython: %s", err);
        dprintf(2, "dlopen libpython: %s\n", err);   // stderr is the node's log
        return -1;
    }
    bytes_main_fn bytes_main = (bytes_main_fn)dlsym(h, "Py_BytesMain");
    if (bytes_main == NULL) {
        __android_log_print(ANDROID_LOG_ERROR, TAG, "no Py_BytesMain in libpython");
        return -2;
    }
    jsize n = (*env)->GetArrayLength(env, jargs);
    char **argv = calloc((size_t)n + 1, sizeof(char *));
    if (argv == NULL) return -3;
    for (jsize i = 0; i < n; i++) {
        jstring s = (jstring)(*env)->GetObjectArrayElement(env, jargs, i);
        const char *c = (*env)->GetStringUTFChars(env, s, NULL);
        argv[i] = strdup(c);
        (*env)->ReleaseStringUTFChars(env, s, c);
        (*env)->DeleteLocalRef(env, s);
    }
    __android_log_print(ANDROID_LOG_INFO, TAG, "python starts");
    int rc = bytes_main((int)n, argv);  // argv stays allocated: Python keeps pointers into it
    __android_log_print(ANDROID_LOG_INFO, TAG, "python exited with %d", rc);
    return rc;
}
