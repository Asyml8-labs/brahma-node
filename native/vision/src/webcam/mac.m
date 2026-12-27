// SPDX-License-Identifier: AGPL-3.0-only
// A webcam on a Mac, over AVFoundation.
#import <AVFoundation/AVFoundation.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>

#include "webcam.h"

// How long the question about using the camera may stay open.
static const int64_t ANSWER_S = 20;
// How long one wait for a picture is.
static const double WAIT_S = 0.25;

@interface BrahmaWebcam : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
@property(nonatomic, strong) AVCaptureDevice *device;
@property(nonatomic, strong) AVCaptureSession *session;
@property(nonatomic, strong) AVCaptureVideoDataOutput *output;
@property(nonatomic, strong) NSCondition *came;
@property(nonatomic) CVPixelBufferRef newest; // retained; only touched while `came` is locked
@end

@implementation BrahmaWebcam

- (void)captureOutput:(AVCaptureOutput *)output
    didOutputSampleBuffer:(CMSampleBufferRef)sample
           fromConnection:(AVCaptureConnection *)connection {
    CVPixelBufferRef picture = CMSampleBufferGetImageBuffer(sample);
    if (!picture) return;
    CVPixelBufferRetain(picture);
    [self.came lock];
    CVPixelBufferRef old = self.newest;
    self.newest = picture;
    [self.came signal];
    [self.came unlock];
    CVPixelBufferRelease(old);
}

// The newest picture, which the caller releases, or NULL when none came in time.
- (CVPixelBufferRef)take {
    NSDate *end = [NSDate dateWithTimeIntervalSinceNow:WAIT_S];
    [self.came lock];
    while (!self.newest && [self.came waitUntilDate:end]) {
    }
    CVPixelBufferRef picture = self.newest;
    self.newest = NULL;
    [self.came unlock];
    return picture;
}

- (void)dealloc {
    CVPixelBufferRelease(_newest);
}

@end

static void say(char *error, size_t size, NSString *why) {
    snprintf(error, size, "%s", why.UTF8String ?: "unknown error");
}

static BOOL allowed(void) {
    AVAuthorizationStatus status = [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo];
    if (status != AVAuthorizationStatusNotDetermined) return status == AVAuthorizationStatusAuthorized;
    dispatch_semaphore_t answered = dispatch_semaphore_create(0);
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                             completionHandler:^(BOOL granted) {
                               dispatch_semaphore_signal(answered);
                             }];
    dispatch_semaphore_wait(answered, dispatch_time(DISPATCH_TIME_NOW, ANSWER_S * NSEC_PER_SEC));
    return [AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeVideo] ==
           AVAuthorizationStatusAuthorized;
}

// The system's own choice first, then the others by their ids, which stay the same.
static AVCaptureDevice *device(size_t n) {
    AVCaptureDevice *first = [AVCaptureDevice defaultDeviceWithMediaType:AVMediaTypeVideo];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    // its replacement lists only the kinds of camera it is asked for by name
    NSArray<AVCaptureDevice *> *all = [AVCaptureDevice devicesWithMediaType:AVMediaTypeVideo];
#pragma clang diagnostic pop
    all = [all sortedArrayUsingComparator:^NSComparisonResult(AVCaptureDevice *a, AVCaptureDevice *b) {
      BOOL a_first = [a.uniqueID isEqualToString:first.uniqueID];
      BOOL b_first = [b.uniqueID isEqualToString:first.uniqueID];
      if (a_first != b_first) return a_first ? NSOrderedAscending : NSOrderedDescending;
      return [a.uniqueID compare:b.uniqueID];
    }];
    return n < all.count ? all[n] : nil;
}

static BrahmaWebcam *begin(size_t n, size_t width, size_t height, NSString **why) {
    if (!allowed()) {
        *why = @"it is not allowed";
        return nil;
    }
    BrahmaWebcam *cam = [BrahmaWebcam new];
    cam.came = [NSCondition new];
    cam.device = device(n);
    if (!cam.device) {
        *why = @"none found";
        return nil;
    }
    NSError *error = nil;
    AVCaptureDeviceInput *input = [AVCaptureDeviceInput deviceInputWithDevice:cam.device error:&error];
    if (!input) {
        *why = error.localizedDescription;
        return nil;
    }
    cam.session = [AVCaptureSession new];
    cam.output = [AVCaptureVideoDataOutput new];
    cam.output.alwaysDiscardsLateVideoFrames = YES;
    cam.output.videoSettings = @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_32BGRA)};
    [cam.output setSampleBufferDelegate:cam queue:dispatch_queue_create("com.mybrahma.webcam", DISPATCH_QUEUE_SERIAL)];
    if (![cam.session canAddInput:input] || ![cam.session canAddOutput:cam.output]) {
        *why = @"another app may be using it";
        return nil;
    }
    [cam.session beginConfiguration];
    [cam.session addInput:input];
    [cam.session addOutput:cam.output];
    BOOL hd = width == 1280 && height == 720 && [cam.session canSetSessionPreset:AVCaptureSessionPreset1280x720];
    cam.session.sessionPreset = hd ? AVCaptureSessionPreset1280x720 : AVCaptureSessionPresetHigh;
    [cam.session commitConfiguration];
    [cam.session startRunning];
    if (!cam.session.running) {
        *why = @"it did not start";
        return nil;
    }
    return cam;
}

brahma_webcam *brahma_webcam_open(size_t n, size_t width, size_t height, char *error, size_t size) {
    @autoreleasepool {
        NSString *why = nil;
        BrahmaWebcam *cam = nil;
        @try {
            cam = begin(n, width, height, &why);
        } @catch (NSException *e) {
            why = e.reason;
        }
        if (!cam) {
            say(error, size, why);
            return NULL;
        }
        return (brahma_webcam *)CFBridgingRetain(cam);
    }
}

int brahma_webcam_next(brahma_webcam *handle, brahma_webcam_take take, void *to, char *error, size_t size) {
    @autoreleasepool {
        BrahmaWebcam *cam = (__bridge BrahmaWebcam *)handle;
        CVPixelBufferRef picture = [cam take];
        if (!picture) {
            if (!cam.device.connected) {
                say(error, size, @"The camera was unplugged.");
                return -1;
            }
            if (!cam.session.running) {
                say(error, size, @"The camera stopped.");
                return -1;
            }
            return 0;
        }
        int got = 0;
        if (CVPixelBufferLockBaseAddress(picture, kCVPixelBufferLock_ReadOnly) == kCVReturnSuccess) {
            const uint8_t *top = CVPixelBufferGetBaseAddress(picture);
            if (top) {
                take(to, top, (ptrdiff_t)CVPixelBufferGetBytesPerRow(picture), CVPixelBufferGetWidth(picture),
                     CVPixelBufferGetHeight(picture));
                got = 1;
            }
            CVPixelBufferUnlockBaseAddress(picture, kCVPixelBufferLock_ReadOnly);
        }
        CVPixelBufferRelease(picture);
        return got;
    }
}

void brahma_webcam_close(brahma_webcam *handle) {
    @autoreleasepool {
        BrahmaWebcam *cam = CFBridgingRelease(handle);
        [cam.output setSampleBufferDelegate:nil queue:NULL];
        [cam.session stopRunning];
    }
}
