// SPDX-License-Identifier: AGPL-3.0-only
// A webcam on Windows, over Media Foundation.
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <mfapi.h>
#include <mferror.h>
#include <mfidl.h>
#include <mfobjects.h>
#include <mfreadwrite.h>
#include <stdio.h>

#include "webcam.h"

namespace {

const DWORD VIDEO = (DWORD)MF_SOURCE_READER_FIRST_VIDEO_STREAM;

// Holds one reference to a COM object.
template <class T> struct Ref {
    T *p = nullptr;
    Ref() = default;
    Ref(const Ref &) = delete;
    Ref &operator=(const Ref &) = delete;
    ~Ref() { clear(); }
    void clear() {
        if (p) p->Release();
        p = nullptr;
    }
    T **out() {
        clear();
        return &p;
    }
    T *operator->() const { return p; }
    explicit operator bool() const { return p != nullptr; }
};

void say(char *error, size_t size, const char *what, HRESULT hr) {
    const char *why = hr == E_ACCESSDENIED                          ? "it is not allowed"
                      : hr == MF_E_VIDEO_RECORDING_DEVICE_INVALIDATED ? "it was unplugged"
                      : hr == MF_E_VIDEO_RECORDING_DEVICE_PREEMPTED   ? "another app took it"
                      : hr == HRESULT_FROM_WIN32(ERROR_SHARING_VIOLATION) ||
                              hr == MF_E_HW_MFT_FAILED_START_STREAMING
                          ? "another app is using it"
                          : nullptr;
    if (why)
        snprintf(error, size, "%s", why);
    else
        snprintf(error, size, "%s, error %08lx", what, (unsigned long)hr);
}

// Media Foundation, found when a camera is first opened: linked, it would keep the whole program from
// starting on an N edition of Windows, which lacks it.
struct Foundation {
    decltype(&MFStartup) startup = nullptr;
    decltype(&MFCreateAttributes) attributes = nullptr;
    decltype(&MFCreateMediaType) media_type = nullptr;
    decltype(&MFGetStrideForBitmapInfoHeader) stride = nullptr;
    decltype(&MFEnumDeviceSources) devices = nullptr;
    decltype(&MFCreateSourceReaderFromMediaSource) reader = nullptr;
} mf;

template <class F> bool found(HMODULE from, const char *name, F &to) {
    to = from ? reinterpret_cast<F>(reinterpret_cast<void *>(GetProcAddress(from, name))) : nullptr;
    return to != nullptr;
}

HRESULT load() {
    auto library = [](const wchar_t *name) { return LoadLibraryExW(name, nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); };
    HMODULE plat = library(L"mfplat.dll"), core = library(L"mf.dll"), read = library(L"mfreadwrite.dll");
    bool all = found(plat, "MFStartup", mf.startup) && found(plat, "MFCreateAttributes", mf.attributes) &&
               found(plat, "MFCreateMediaType", mf.media_type) &&
               found(plat, "MFGetStrideForBitmapInfoHeader", mf.stride) &&
               found(core, "MFEnumDeviceSources", mf.devices) &&
               found(read, "MFCreateSourceReaderFromMediaSource", mf.reader);
    return all ? S_OK : HRESULT_FROM_WIN32(ERROR_MOD_NOT_FOUND);
}

// Keeps COM and Media Foundation loaded for the life of the process: a camera is opened, read and
// closed on different threads.
HRESULT ready() {
    static const HRESULT done = [] {
        CO_MTA_USAGE_COOKIE cookie;
        HRESULT hr = load();
        if (SUCCEEDED(hr)) hr = CoIncrementMTAUsage(&cookie);
        return FAILED(hr) ? hr : mf.startup(MF_VERSION, MFSTARTUP_LITE);
    }();
    return done;
}

HRESULT device(size_t n, IMFMediaSource **source) {
    Ref<IMFAttributes> want;
    HRESULT hr = mf.attributes(want.out(), 1);
    if (FAILED(hr)) return hr;
    hr = want->SetGUID(MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE, MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID);
    if (FAILED(hr)) return hr;
    IMFActivate **all = nullptr;
    UINT32 count = 0;
    hr = mf.devices(want.p, &all, &count);
    if (FAILED(hr)) return hr;
    hr = n < count ? all[n]->ActivateObject(IID_PPV_ARGS(source)) : MF_E_NOT_FOUND;
    for (UINT32 i = 0; i < count; i++) all[i]->Release();
    CoTaskMemFree(all);
    return hr;
}

// How far a camera's own format is from the size asked for. A slow one is a last resort.
UINT64 distance(IMFMediaType *type, UINT32 width, UINT32 height) {
    UINT32 w = 0, h = 0, num = 0, den = 1;
    if (FAILED(MFGetAttributeSize(type, MF_MT_FRAME_SIZE, &w, &h)) || !w || !h) return ~0ull;
    MFGetAttributeRatio(type, MF_MT_FRAME_RATE, &num, &den);
    UINT64 off = (w > width ? w - width : width - w) + (h > height ? h - height : height - h);
    return off * 4 + (num < 15 * den ? 1u << 20 : 0) + (num < 24 * den ? 1 : 0);
}

// Asks for the camera's format `own`, turned into four bytes a pixel.
HRESULT choose(IMFSourceReader *reader, IMFMediaType *own) {
    HRESULT hr = reader->SetCurrentMediaType(VIDEO, nullptr, own);
    if (FAILED(hr)) return hr;
    Ref<IMFMediaType> as;
    if (FAILED(hr = mf.media_type(as.out()))) return hr;
    if (FAILED(hr = as->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video))) return hr;
    if (FAILED(hr = as->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_RGB32))) return hr;
    return reader->SetCurrentMediaType(VIDEO, nullptr, as.p);
}

HRESULT nearest(IMFSourceReader *reader, UINT32 width, UINT32 height) {
    // the nearest first; one the system has no decoder for is passed over
    UINT64 past = 0;
    DWORD past_at = 0;
    bool any = false;
    for (;;) {
        UINT64 best = ~0ull;
        DWORD at = 0;
        Ref<IMFMediaType> chosen;
        for (DWORD i = 0;; i++) {
            Ref<IMFMediaType> type;
            if (FAILED(reader->GetNativeMediaType(VIDEO, i, type.out()))) break;
            UINT64 d = distance(type.p, width, height);
            if (any && (d < past || (d == past && i <= past_at))) continue;
            if (d < best) {
                best = d;
                at = i;
                chosen.clear();
                chosen.p = type.p;
                type.p = nullptr;
            }
        }
        if (!chosen) return MF_E_INVALIDMEDIATYPE;
        if (SUCCEEDED(choose(reader, chosen.p))) return S_OK;
        past = best;
        past_at = at;
        any = true;
    }
}

} // namespace

struct brahma_webcam {
    Ref<IMFMediaSource> source;
    Ref<IMFSourceReader> reader;
    UINT32 width = 0, height = 0;
    LONG stride = 0;

    // After the format was chosen, or changed by itself.
    HRESULT measure() {
        Ref<IMFMediaType> type;
        HRESULT hr = reader->GetCurrentMediaType(VIDEO, type.out());
        if (SUCCEEDED(hr)) hr = MFGetAttributeSize(type.p, MF_MT_FRAME_SIZE, &width, &height);
        if (FAILED(hr)) return hr;
        UINT32 s = 0;
        if (SUCCEEDED(type->GetUINT32(MF_MT_DEFAULT_STRIDE, &s)) && s)
            stride = (LONG)s;
        else
            hr = mf.stride(MFVideoFormat_RGB32.Data1, width, &stride);
        return hr;
    }

    ~brahma_webcam() {
        reader.clear();
        if (source) source->Shutdown();
    }
};

brahma_webcam *brahma_webcam_open(size_t n, size_t width, size_t height, char *error, size_t size) {
    HRESULT hr = ready();
    if (FAILED(hr)) {
        say(error, size, "Windows has no Media Foundation; on an N edition, install the Media Feature Pack", hr);
        return nullptr;
    }
    brahma_webcam *cam = new brahma_webcam;
    hr = device(n, cam->source.out());
    if (hr == MF_E_NOT_FOUND) {
        snprintf(error, size, "none found");
        delete cam;
        return nullptr;
    }
    Ref<IMFAttributes> how;
    if (SUCCEEDED(hr)) hr = mf.attributes(how.out(), 1);
    // decodes, and turns any format into the one asked for
    if (SUCCEEDED(hr)) hr = how->SetUINT32(MF_SOURCE_READER_ENABLE_ADVANCED_VIDEO_PROCESSING, TRUE);
    if (SUCCEEDED(hr)) hr = mf.reader(cam->source.p, how.p, cam->reader.out());
    if (SUCCEEDED(hr)) hr = cam->reader->SetStreamSelection((DWORD)MF_SOURCE_READER_ALL_STREAMS, FALSE);
    if (SUCCEEDED(hr)) hr = cam->reader->SetStreamSelection(VIDEO, TRUE);
    if (SUCCEEDED(hr)) hr = nearest(cam->reader.p, (UINT32)width, (UINT32)height);
    if (SUCCEEDED(hr)) hr = cam->measure();
    if (FAILED(hr)) {
        say(error, size, "it did not start", hr);
        delete cam;
        return nullptr;
    }
    return cam;
}

int brahma_webcam_next(brahma_webcam *cam, brahma_webcam_take take, void *to, char *error, size_t size) {
    DWORD flags = 0;
    Ref<IMFSample> sample;
    HRESULT hr = cam->reader->ReadSample(VIDEO, 0, nullptr, &flags, nullptr, sample.out());
    if (SUCCEEDED(hr) && (flags & MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED)) hr = cam->measure();
    if (FAILED(hr) || (flags & (MF_SOURCE_READERF_ERROR | MF_SOURCE_READERF_ENDOFSTREAM))) {
        char why[256];
        say(why, sizeof why, "it stopped", FAILED(hr) ? hr : E_FAIL);
        snprintf(error, size, "The camera stopped: %s.", why);
        return -1;
    }
    if (!sample) return 0;
    Ref<IMFMediaBuffer> buffer;
    if (FAILED(sample->ConvertToContiguousBuffer(buffer.out()))) return 0;
    BYTE *bytes = nullptr;
    DWORD length = 0;
    if (FAILED(buffer->Lock(&bytes, nullptr, &length))) return 0;
    size_t row = (size_t)(cam->stride < 0 ? -(ptrdiff_t)cam->stride : cam->stride);
    bool whole = row >= (size_t)cam->width * 4 && length >= row * cam->height;
    if (whole) {
        // a negative stride: the bottom row comes first
        const BYTE *top = cam->stride < 0 ? bytes + row * (cam->height - 1) : bytes;
        take(to, top, cam->stride, cam->width, cam->height);
    }
    buffer->Unlock();
    return whole ? 1 : 0;
}

void brahma_webcam_close(brahma_webcam *cam) { delete cam; }
