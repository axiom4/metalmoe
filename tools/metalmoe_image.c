// metalmoe_image: pictures from a description, or changed as a description says, with FLUX.2 [klein] 4B (flux2.m).
// usage: metalmoe_image -p "a lighthouse at sunset" [-i picture.jpg]... [--mask mask.png] [--size 1024x768] [--seed n] [--steps 4]
//                       [-o out.png]
//        metalmoe_image --json     another program asks: a JSON object a line on stdin, events on stdout (the weights stay loaded)
//        metalmoe_image --selftest the parts that need no model
//   -i      up to 4: the first one is changed, the others are looked at ("the person of picture 1 with the hat of picture 2")
//   --mask  white where the first picture may change; the rest keeps its pixels, at its full size
//   --size  without it: the first picture's proportions at 1 megapixel, or 1024x1024
//   --models dir   where the three files are (models/ beside build/)
// JSON: in  {"op": "draw", "prompt": "...", "images": ["path"], "mask": "path", "width": 0, "height": 0, "seed": 1, "steps": 4, "out": "path"}
//           {"op": "stop"}: the drawing in progress; {"op": "quit"} or the end of stdin
//       out {"ev": "ready"}, {"ev": "stage", "name": "step", "i": 0, "n": 4}, {"ev": "done", "out": "...", "width": 1024, "height": 1024,
//           "seed": 1, "seconds": 12.3}, {"ev": "error", "text": "..."}
#include "flux2.h"
#include "json.h"
#include "vision.h"
#include <ImageIO/ImageIO.h>
#include <libgen.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int json;
static volatile int stop;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void ev(const char *kind, const char *key, const char *val) {   // one with a text
    sb s = {0}; sb_puts(&s, "{\"ev\": \""); sb_puts(&s, kind); sb_puts(&s, "\"");
    if (key) { sb_puts(&s, ", \""); sb_puts(&s, key); sb_puts(&s, "\": "); jw_str(&s, val, strlen(val)); }
    sb_puts(&s, "}"); puts(s.p); fflush(stdout); free(s.p);
}
static int progress(void *u, const char *stage, int i, int n) {
    (void)u;
    if (json) { printf("{\"ev\": \"stage\", \"name\": \"%s\", \"i\": %d, \"n\": %d}\n", stage, i, n); fflush(stdout); }
    else fprintf(stderr, !strcmp(stage, "step") ? "%s %d of %d\n" : "%s\n", stage, i + 1, n);
    return stop;
}

typedef struct { uint8_t *p; int w, h; } pic;
static int pic_read(const char *path, pic *o) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    char *d = NULL; size_t n = 0, cap = 0, k;
    do { if (n + 65536 > cap && !(d = realloc(d, cap = cap * 2 + 65536))) abort(); n += k = fread(d + n, 1, 65536, f); } while (k && n < 1u << 28);
    fclose(f);
    o->p = vision_decode(d, n, &o->w, &o->h); free(d);
    return o->p ? 0 : -1;
}
// PNG, marked as made by a model (IPTC's digital source type), with its description and seed, to make it again
static const char *made_by = "FLUX.2 [klein] 4B";   // written into the pictures
static int pic_write(const char *path, const uint8_t *rgb, int w, int h, const char *prompt, uint64_t seed) {
    CFURLRef u = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, strlen(path), 0);
    CFDataRef d = CFDataCreate(NULL, rgb, (CFIndex)w * h * 3);
    CGDataProviderRef pr = CGDataProviderCreateWithCFData(d);
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGImageRef im = CGImageCreate(w, h, 8, 24, (size_t)w * 3, cs, kCGBitmapByteOrderDefault, pr, NULL, 0, kCGRenderingIntentDefault);
    CGImageDestinationRef to = u ? CGImageDestinationCreateWithURL(u, CFSTR("public.png"), 1, NULL) : NULL;
    int ok = 0;
    if (im && to) {
        const void *k[] = { kCGImagePropertyIPTCExtDigitalSourceType }, *v[] = { CFSTR("http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia") };
        CFDictionaryRef ip = CFDictionaryCreate(NULL, k, v, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CFStringRef text = CFStringCreateWithCString(NULL, prompt, kCFStringEncodingUTF8), by = CFStringCreateWithFormat(NULL, NULL, CFSTR("MetalMoE, %s, seed %llu"), made_by, seed);
        const void *k1[] = { kCGImagePropertyPNGSoftware, kCGImagePropertyPNGDescription }, *v1[] = { by, text };
        CFDictionaryRef png = CFDictionaryCreate(NULL, k1, v1, text ? 2 : 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);   // no text: not UTF-8
        const void *k2[] = { kCGImagePropertyIPTCDictionary, kCGImagePropertyPNGDictionary }, *v2[] = { ip, png };
        CFDictionaryRef pp = CFDictionaryCreate(NULL, k2, v2, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        CGImageDestinationAddImage(to, im, pp); ok = CGImageDestinationFinalize(to);
        CFRelease(pp); CFRelease(ip); CFRelease(png); CFRelease(by); if (text) CFRelease(text);
    }
    if (to) CFRelease(to);
    CGImageRelease(im); CGColorSpaceRelease(cs); CGDataProviderRelease(pr); CFRelease(d); if (u) CFRelease(u);
    return ok ? 0 : -1;
}
// w x h with these proportions, about px pixels at most, in sixteens
static void fit(int w, int h, double px, int *ow, int *oh) {
    double k = fmin(1, sqrt(px / ((double)w * h)));
    *ow = (int)(w * k / 16 + 0.5) * 16; *oh = (int)(h * k / 16 + 0.5) * 16;
    while ((double)*ow * *oh > px * 1.02) { if (*ow > *oh) *ow -= 16; else *oh -= 16; }
    if (*ow < 64) *ow = 64;
    if (*oh < 64) *oh = 64;
}
// the mask with soft edges: a mean over 2r + 1 pixels each way
static uint8_t *soften(const uint8_t *m, int w, int h, int r) {
    uint8_t *a = malloc((size_t)w * h), *b = malloc((size_t)w * h); if (!a || !b) abort();
    for (int pass = 0; pass < 2; pass++) {
        const uint8_t *s = pass ? a : m; uint8_t *o = pass ? b : a; int n = pass ? h : w, lines = pass ? w : h; size_t st = pass ? w : 1, ln = pass ? 1 : w;
        for (int l = 0; l < lines; l++) {
            long sum = 0; const uint8_t *x = s + l * ln; uint8_t *y = o + l * ln;
            #define PX(i) x[(size_t)((i) < 0 ? 0 : (i) >= n ? n - 1 : (i)) * st]
            for (int i = -r; i <= r; i++) sum += PX(i);
            for (int i = 0; i < n; i++) { y[i * st] = sum / (2 * r + 1); sum += PX(i + r + 1) - PX(i - r); }
        }
    }
    free(a); return b;
}

typedef struct { char *prompt, *img[FLUX2_REFS], *mask, *out; int n_img, w, h, steps; uint64_t seed; } ask;
static int draw(flux2 *f, const ask *a) {
    char err[256] = ""; double t0 = now();
    flux2_job j = { .prompt = a->prompt, .steps = a->steps, .seed = a->seed, .n_ref = a->n_img, .progress = progress };
    pic full[FLUX2_REFS] = {{0}}, ref[FLUX2_REFS] = {{0}}, mask = {0}; uint8_t *m1 = NULL, *m = NULL, *rgb = NULL, *big = NULL; int ok = 0, W, H;
    #define NO(...) do { snprintf(err, sizeof err, __VA_ARGS__); goto end; } while (0)
    if (!a->prompt || !*a->prompt) NO("no description");
    for (int i = 0; i < a->n_img; i++) if (pic_read(a->img[i], &full[i])) NO("%.200s is not a picture that can be read", a->img[i]);
    if (a->w && a->h) j.w = (a->w + 8) / 16 * 16, j.h = (a->h + 8) / 16 * 16;
    if (!a->w || !a->h || a->mask) { if (a->n_img) fit(full[0].w, full[0].h, 1 << 20, &j.w, &j.h); else j.w = j.h = 1024; }
    for (int i = 0; i < a->n_img; i++) {
        if (i || !a->mask) fit(full[i].w, full[i].h, 1 << 20, &ref[i].w, &ref[i].h); else ref[i].w = j.w, ref[i].h = j.h;
        if (!(ref[i].p = vision_resample(full[i].p, full[i].w, full[i].h, ref[i].w, ref[i].h, 1))) NO("not enough memory");
        j.ref[i] = (flux2_pic){ ref[i].p, ref[i].w, ref[i].h };
    }
    W = j.w; H = j.h;
    if (a->mask) {   // at the picture's own size, one byte a pixel
        if (!a->n_img) NO("a mask needs a picture");
        if (pic_read(a->mask, &mask)) NO("the mask cannot be read");
        W = full[0].w; H = full[0].h;
        uint8_t *r = vision_resample(mask.p, mask.w, mask.h, W, H, 0), *s; if (!r) NO("not enough memory");
        if (!(m1 = malloc((size_t)W * H))) abort();
        for (size_t i = 0; i < (size_t)W * H; i++) m1[i] = r[i * 3] > 127 ? 255 : 0;
        free(r);
        s = soften(m1, W, H, (W > H ? W : H) / 200 + 1); free(m1); m1 = s;
        if (!(m = calloc((size_t)j.w * j.h, 1))) abort();
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) if (m1[(size_t)y * W + x]) m[(size_t)((long)y * j.h / H) * j.w + (long)x * j.w / W] = 255;
        j.mask = m;
    }
    if (!(rgb = flux2_run(f, &j, err, sizeof err))) goto end;
    if (m1) {   // what the mask keeps are the picture's own pixels
        if (!(big = vision_resample(rgb, j.w, j.h, W, H, 1))) NO("not enough memory");
        for (size_t i = 0; i < (size_t)W * H; i++) for (int c = 0; c < 3; c++) big[i * 3 + c] = (big[i * 3 + c] * m1[i] + full[0].p[i * 3 + c] * (255 - m1[i]) + 127) / 255;
    }
    if (pic_write(a->out, big ? big : rgb, W, H, a->prompt, a->seed)) NO("%.200s cannot be written", a->out);
    ok = 1;
end:
    for (int i = 0; i < a->n_img; i++) free(full[i].p), free(ref[i].p);
    free(mask.p); free(m1); free(m); free(rgb); free(big);
    if (!ok) { if (json) ev("error", "text", err); else fprintf(stderr, "%s\n", err); return -1; }
    if (json) {
        sb s = {0}; sb_puts(&s, "{\"ev\": \"done\", \"out\": "); jw_str(&s, a->out, strlen(a->out));
        printf("%s, \"width\": %d, \"height\": %d, \"seed\": %llu, \"seconds\": %.1f}\n", s.p, W, H, a->seed, now() - t0); fflush(stdout); free(s.p);
    } else fprintf(stderr, "%s: %dx%d, seed %llu, %.1f s\n", a->out, W, H, a->seed, now() - t0);
    return 0;
}

// --json: stdin is read beside the drawing, so that a stop arrives
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
static char *next; static int ended;
static void *reader(void *u) {
    (void)u; char *l = NULL; size_t cap = 0; ssize_t n;
    while ((n = getline(&l, &cap, stdin)) > 0) {
        jv q; if (jparse_all(l, n, &q)) { ev("error", "text", "not JSON"); continue; }
        const char *op = jgets(&q, "op");
        int quit = op && !strcmp(op, "quit");
        pthread_mutex_lock(&mu);
        if (op && !strcmp(op, "stop")) { stop = 1; free(next); next = NULL; }
        else if (!quit) { free(next); next = strdup(l); pthread_cond_signal(&cv); }
        pthread_mutex_unlock(&mu); jfree(&q);
        if (quit) break;
    }
    pthread_mutex_lock(&mu); ended = stop = 1; pthread_cond_signal(&cv); pthread_mutex_unlock(&mu);
    return NULL;
}
static double num(const jv *q, const char *k, double d) { const jv *v = jget(q, k); return v && v->t == J_NUM ? strtod(v->s, NULL) : d; }
static int serve(flux2 *f) {
    pthread_t t; pthread_create(&t, NULL, reader, NULL);
    ev("ready", NULL, NULL);
    for (;;) {
        pthread_mutex_lock(&mu);
        while (!next && !ended) pthread_cond_wait(&cv, &mu);
        char *l = next; next = NULL; int e = ended; if (!e) stop = 0;
        pthread_mutex_unlock(&mu);
        if (e) { free(l); return 0; }
        jv q; if (jparse_all(l, strlen(l), &q)) { free(l); continue; }
        const jv *im = jget(&q, "images"); const char *mask = jgets(&q, "mask"), *out = jgets(&q, "out");
        ask a = { .prompt = (char *)jgets(&q, "prompt"), .mask = mask && *mask ? (char *)mask : NULL, .out = (char *)out, .w = num(&q, "width", 0), .h = num(&q, "height", 0), .steps = num(&q, "steps", 0), .seed = num(&q, "seed", 1) };
        for (int i = 0; im && im->t == J_ARR && i < im->n && i < FLUX2_REFS; i++) if (im->a[i].t == J_STR) a.img[a.n_img++] = im->a[i].s;
        if (!out) ev("error", "text", "no \"out\""); else draw(f, &a);
        jfree(&q); free(l);
    }
}
static int selftest(void) {
    int bad = 0, w, h; float t[5];
    #define OK(c, s) do { int k = (c); printf("%s: %s\n", s, k ? "ok" : "WRONG"); bad |= !k; } while (0)
    flux2_schedule(4, 4096, t);   // the reference's get_schedule(4, 4096)
    OK(t[0] == 1 && fabs(t[1] - 0.96738) < 2e-5 && fabs(t[2] - 0.90814) < 2e-5 && fabs(t[3] - 0.76720) < 2e-5 && t[4] == 0, "times of the steps");
    fit(4000, 3000, 1 << 20, &w, &h); OK(w == 1184 && h == 880, "a photo at 1 megapixel");
    fit(500, 300, 1 << 20, &w, &h); OK(w == 496 && h == 304, "a small picture");
    uint8_t m[64 * 8]; for (int i = 0; i < 64 * 8; i++) m[i] = i % 64 < 32 ? 0 : 255;
    uint8_t *s = soften(m, 64, 8, 2); OK(s[0] == 0 && s[29] == 0 && s[31] == 102 && s[32] == 153 && s[63] == 255 && s[64 * 7 + 32] == 153, "soft edges of a mask"); free(s);
    char p[] = "/tmp/metalmoe-image-XXXXXX"; int fd = mkstemp(p); close(fd);
    uint8_t px[16 * 9 * 3]; for (int i = 0; i < 16 * 9 * 3; i++) px[i] = i * 7;
    pic r = {0}; OK(!pic_write(p, px, 16, 9, "a \"red\" fox, è", 7) && !pic_read(p, &r) && r.w == 16 && r.h == 9 && !memcmp(px, r.p, sizeof px), "a picture written and read"); free(r.p);
    char raw[4096]; FILE *pf = fopen(p, "rb"); size_t rn = pf ? fread(raw, 1, sizeof raw, pf) : 0; if (pf) fclose(pf); unlink(p);
    OK(memmem(raw, rn, "seed 7", 6) && memmem(raw, rn, "trainedAlgorithmicMedia", 23), "its seed and its mark");
    return bad;
}

static const char *FILES[] = { "flux-2-klein-4b-Q8_0.gguf", "Qwen3-4B-Q8_0.gguf", "flux2-vae.safetensors" };
int main(int argc, char **argv) {
    ask a = { .out = "picture.png" }; char dir[PATH_MAX] = "", path[3][PATH_MAX + 64]; const char *model = NULL; int seeded = 0;
    #define ARG(s) (!strcmp(argv[i], s) && i + 1 < argc)
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--json")) json = 1;
        else if (!strcmp(argv[i], "--selftest")) return selftest();
        else if (ARG("-p")) a.prompt = argv[++i];
        else if (ARG("-i") && a.n_img < FLUX2_REFS) a.img[a.n_img++] = argv[++i];
        else if (ARG("--mask")) a.mask = argv[++i];
        else if (ARG("--size")) { if (sscanf(argv[++i], "%dx%d", &a.w, &a.h) != 2) { fprintf(stderr, "--size 1024x768\n"); return 2; } }
        else if (ARG("--seed")) a.seed = strtoull(argv[++i], NULL, 10), seeded = 1;
        else if (ARG("--steps")) a.steps = atoi(argv[++i]);
        else if (ARG("--model")) model = argv[++i];
        else if (ARG("--models")) snprintf(dir, sizeof dir, "%s", argv[++i]);
        else if (ARG("-o")) a.out = argv[++i];
        else { fprintf(stderr, "usage: metalmoe_image -p \"description\" [-i picture]... [--mask mask.png] [--size WxH] [--seed n] [--steps 4] [--models dir] [--model transformer.gguf] [-o out.png] | --json | --selftest\n"); return 2; }
    }
    if (!json && !a.prompt) { fprintf(stderr, "metalmoe_image -p \"description\"\n"); return 2; }
    if (!*dir) {
        char exe[PATH_MAX], real[PATH_MAX]; uint32_t n = sizeof exe;
        if (_NSGetExecutablePath(exe, &n) || !realpath(exe, real)) return 1;
        snprintf(dir, sizeof dir, "%s/../models", dirname(real));
    }
    if (model && strstr(model, ".safetensors")) made_by = "FLUX 3 Image Klein";
    for (int i = 0; i < 3; i++) {
        if (!i && model) snprintf(path[i], sizeof path[i], "%s", model);
        else snprintf(path[i], sizeof path[i], "%s/%s", dir, FILES[i]);
        if (access(path[i], R_OK)) { char e[PATH_MAX + 96]; snprintf(e, sizeof e, "%s is missing", path[i]); if (json) ev("error", "text", e); else fprintf(stderr, "%s\n", e); return 1; }
    }
    flux2 *f = flux2_load(path[0], path[1], path[2]);
    if (!f) { if (json) ev("error", "text", "the picture model could not be opened"); return 1; }
    if (!seeded) a.seed = arc4random();
    return json ? serve(f) : draw(f, &a) != 0;
}
