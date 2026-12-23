// Pictures for the image encoders (vit.m): decoding with ImageIO, resizing as Pillow (llama.cpp tools/mtmd/mtmd-image.cpp).
#include "vision.h"
#include <ImageIO/ImageIO.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

uint8_t *vision_decode(const void *data, size_t len, int *w, int *h) {
    CFDataRef d = CFDataCreate(NULL, data, (CFIndex)len);
    CGImageSourceRef src = d ? CGImageSourceCreateWithData(d, NULL) : NULL;
    // a "thumbnail" of the full size: the picture with its EXIF orientation applied, as a viewer shows a photo
    const void *k[] = { kCGImageSourceCreateThumbnailFromImageAlways, kCGImageSourceCreateThumbnailWithTransform };
    const void *yes[] = { kCFBooleanTrue, kCFBooleanTrue };
    CFDictionaryRef opt = CFDictionaryCreate(NULL, k, yes, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    CGImageRef img = src ? CGImageSourceCreateThumbnailAtIndex(src, 0, opt) : NULL;
    uint8_t *rgb = NULL;
    if (img) {
        size_t W = CGImageGetWidth(img), H = CGImageGetHeight(img);
        uint8_t *rgba = W && H && W <= 16384 && H <= 16384 ? malloc(W * H * 4) : NULL;
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        // no alpha in the encoder: draw over opaque white, as a viewer shows a transparent image
        CGContextRef c = rgba ? CGBitmapContextCreate(rgba, W, H, 8, W * 4, cs, kCGImageAlphaNoneSkipLast) : NULL;
        if (c) {
            CGContextSetRGBFillColor(c, 1, 1, 1, 1);
            CGContextFillRect(c, CGRectMake(0, 0, W, H));
            CGContextDrawImage(c, CGRectMake(0, 0, W, H), img);
            rgb = malloc(W * H * 3);
            if (rgb) for (size_t i = 0; i < W * H; i++) memcpy(rgb + 3 * i, rgba + 4 * i, 3);
            *w = (int)W; *h = (int)H;
            CGContextRelease(c);
        }
        CGColorSpaceRelease(cs); free(rgba); CGImageRelease(img);
    }
    CFRelease(opt);
    if (src) CFRelease(src);
    if (d) CFRelease(d);
    return rgb;
}

// Pillow's bicubic (a = -0.5) or Lanczos resampling with 22-bit fixed-point weights, horizontal then vertical (mtmd resize_pillow)
enum { PREC = 22 };
static double sinc(double x) { return x == 0 ? 1 : sin(M_PI * x) / (M_PI * x); }
static double lanczos3(double x) { return -3 <= x && x < 3 ? sinc(x) * sinc(x / 3) : 0; }
static double cubic(double x) {
    const double a = -0.5;
    if (x < 0) x = -x;
    if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
    return 0;
}
static int weights(int in, int out, int lanczos, int **bounds, int32_t **kk) {
    double scale = (double)in / out, fs = scale < 1 ? 1 : scale, support = (lanczos ? 3 : 2) * fs;
    int ks = (int)ceil(support) * 2 + 1;
    *bounds = malloc(out * 2 * sizeof(int)); *kk = calloc((size_t)out * ks, sizeof(int32_t));
    double *pw = malloc(ks * sizeof(double));
    for (int xx = 0; xx < out; xx++) {
        double c = (xx + 0.5) * scale, ww = 0;
        int xmin = (int)(c - support + 0.5), xmax = (int)(c + support + 0.5);
        if (xmin < 0) xmin = 0;
        if (xmax > in) xmax = in;
        xmax -= xmin;
        for (int x = 0; x < xmax; x++) ww += pw[x] = (lanczos ? lanczos3 : cubic)((x + xmin - c + 0.5) / fs);
        for (int x = 0; x < xmax; x++) {
            double q = ww != 0 ? pw[x] / ww : pw[x];
            (*kk)[(size_t)xx * ks + x] = (int32_t)(q * (1 << PREC) + (q < 0 ? -0.5 : 0.5));
        }
        (*bounds)[2 * xx] = xmin; (*bounds)[2 * xx + 1] = xmax;
    }
    free(pw);
    return ks;
}
static uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t)v; }
uint8_t *vision_resample(const uint8_t *src, int W, int H, int ow, int oh, int lanczos) {
    uint8_t *cur = (uint8_t *)src, *tmp = NULL;
    if (ow != W) {
        int *b; int32_t *k; int ks = weights(W, ow, lanczos, &b, &k);
        tmp = malloc((size_t)ow * H * 3);
        for (int y = 0; y < H; y++) for (int xx = 0; xx < ow; xx++) for (int c = 0; c < 3; c++) {
            int32_t s = 1 << (PREC - 1);
            for (int x = 0; x < b[2 * xx + 1]; x++) s += cur[((size_t)y * W + b[2 * xx] + x) * 3 + c] * k[(size_t)xx * ks + x];
            tmp[((size_t)y * ow + xx) * 3 + c] = clip8(s >> PREC);
        }
        free(b); free(k); cur = tmp; W = ow;
    }
    uint8_t *out = malloc((size_t)W * oh * 3);
    if (oh != H) {
        int *b; int32_t *k; int ks = weights(H, oh, lanczos, &b, &k);
        for (int yy = 0; yy < oh; yy++) for (int i = 0; i < W * 3; i++) {
            int32_t s = 1 << (PREC - 1);
            for (int y = 0; y < b[2 * yy + 1]; y++) s += cur[(size_t)(b[2 * yy] + y) * W * 3 + i] * k[(size_t)yy * ks + y];
            out[(size_t)yy * W * 3 + i] = clip8(s >> PREC);
        }
        free(b); free(k);
    } else memcpy(out, cur, (size_t)W * oh * 3);
    free(tmp);
    return out;
}
