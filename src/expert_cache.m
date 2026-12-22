// Expert cache (METALMOE_EXPERT_CACHE_GB=n): the routed experts of the main layers are not wired from the mmap. They are
// copied on demand into a pool of n GB of slots, least recently used out. After each layer's router the command
// buffer signals a shared event and waits; a service thread reads the picks, loads the missing experts, writes the
// slot table and releases the GPU. The expert matmuls read weights through the table: output is unchanged.
// Prefetch: the GPU also runs the next layer's router on this layer's input; after releasing the GPU the thread
// starts loading those guesses in the background; a later handshake waits only for the guesses it picked.
// Shadow experts (METALMOE_SHADOW): prefill blocks work as above (exact). A decode-sized handshake does not wait: a
// pick without a usable slot runs from the low-bit copy while its load goes on in the background. Determinism: that
// load becomes usable exactly 2 tokens of handshakes later (waited for if late), victims are chosen by use alone
// (waiting for a load in flight rather than skipping its slot) and decode does not prefetch, so which pick runs on
// which copy depends on the picks, not on timing. The GPU's table is written only at its layer's handshake, so the
// two passes of one layer always see the same table.
#include "metal_gpu.h"
#include "quant.h"
#include <dispatch/dispatch.h>
#include <mach/mach.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define RING 256   // outstanding handshakes: two prefill blocks of n_layer each fit
enum { PF_LOADING = 1, PF_READY = 2, PF_MISS = 3 };   // PF_MISS: a shadow-mode load of a pick in flight

struct ecache {
    id<MTLSharedEvent> ev;
    int n_slot, NE, L;
    size_t mb;                          // bytes of one expert matrix (gate, up and down are the same size)
    int32_t *tbl;                       // I + i_tbl, what the GPU reads: [layer * NE + e] -> slot, -1 absent (or loading)
    int32_t *map;                       // the same with the slots still loading
    int shadow;                         // misses run from the shadow experts
    const int32_t *ids, *pred;          // router picks, I + i_ids; next layer's guessed picks, I + i_pred
    _Atomic uint8_t *pref;              // per slot: 0, PF_LOADING (prefetch in flight), PF_READY (prefetched, unused)
    uint64_t *ready;                    // shadow mode, per slot: the tick from which the GPU may use it
    int lag;                            // shadow mode: ticks from a background load to its use (2 tokens)
    dispatch_queue_t pf_queue;
    int32_t *owner; uint64_t *used, tick;
    uint8_t *pool;
    int fd[MAX_LAYERS][3]; off_t off[MAX_LAYERS][3];   // gate, up, down tensors: file and offset (read, not mmap:
                                                       // faulting 16 KB pages one by one ran ~4 ms per expert)
    struct { int il, n, pf; } req[RING];
    uint64_t issued, served;            // handshake r waits for event 2r + 1, released at 2r + 2
    uint64_t hits, loads, pre, pre_used, shadowed;
    pthread_mutex_t mu; pthread_cond_t cv;
};

size_t ecache_bytes(void) {
    const char *s = getenv("METALMOE_EXPERT_CACHE_GB");
    if (s && !strcmp(s, "auto")) return 1;   // on; ecache_init measures the size
    return s ? (size_t)(atof(s) * 1e9) : 0;
}

// METALMOE_EXPERT_CACHE_GB=auto: what is free once every other buffer exists, the smaller of the GPU working set left
// and the pages macOS can hand out (free, inactive, purgeable, speculative), minus a reserve for the page cache the
// misses are read through, the prompt snapshots and other apps
static size_t ecache_auto_bytes(gpu *g) {
    const size_t reserve = 6000000000ull;
    size_t gpu_left = g->dev.recommendedMaxWorkingSetSize > g->dev.currentAllocatedSize
                    ? g->dev.recommendedMaxWorkingSetSize - g->dev.currentAllocatedSize : 0;
    vm_statistics64_data_t v; mach_msg_type_number_t n = HOST_VM_INFO64_COUNT; vm_size_t page;
    size_t sys = gpu_left;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) == KERN_SUCCESS &&
        host_page_size(mach_host_self(), &page) == KERN_SUCCESS)
        sys = (size_t)(v.free_count + v.inactive_count + v.purgeable_count + v.speculative_count) * page;
    size_t avail = gpu_left < sys ? gpu_left : sys, bytes = avail > reserve ? avail - reserve : 0;
    fprintf(stderr, "expert cache auto: GPU working set left %.1f GB, reclaimable memory %.1f GB, reserve %.1f GB\n",
            gpu_left / 1e9, sys / 1e9, reserve / 1e9);
    return bytes;
}

int ecache_is_expert(const metalmoe *m, const void *d) {
    for (int il = 0; il < m->n_layer; il++) {
        const layer *l = &m->L[il];
        if (d == l->gate_exps.d || d == l->up_exps.d || d == l->down_exps.d) return 1;
    }
    return 0;
}

static void load(ecache *c, int il, int e, int slot) {
    for (int mat = 0; mat < 3; mat++) {
        uint8_t *dst = c->pool + (3 * (size_t)slot + mat) * c->mb;
        off_t at = c->off[il][mat] + (off_t)e * c->mb;
        for (size_t got = 0; got < c->mb;) {
            ssize_t r = pread(c->fd[il][mat], dst + got, c->mb - got, at + got);
            if (r <= 0) { perror("expert cache: pread"); exit(1); }   // the file was validated: only I/O errors land here
            got += r;
        }
    }
}

// Give the missing experts among n picks of layer il slots: least recently used, not picked in this tick (those
// the GPU reads now or next). Returns how many got one (all, unless the slots run out); their experts and slots in
// miss / slot, the table already updated.
static int place(ecache *c, int il, const int32_t *ids, int n, int *miss, int *slot, int must) {
    int NE = c->NE, nm = 0;
    int32_t *t = c->map + (size_t)il * NE;
    for (int i = 0; i < n; i++) {
        int e = ids[i];
        if (t[e] >= 0) c->used[t[e]] = c->tick;
        else if (t[e] == -1) { t[e] = -2; miss[nm++] = e; }   // -2: queued, so a repeat is skipped
    }
    for (int k = 0; k < nm; k++) {
        int v = -1;
        for (int s = 0; s < c->n_slot; s++)   // a slot still being prefetched into is not free (shadow: waited for)
            if (c->used[s] < c->tick && (c->shadow || c->pref[s] != PF_LOADING) && (v < 0 || c->used[s] < c->used[v])) v = s;
        if (v < 0 && must) { __builtin_arm_yield(); k--; continue; }   // the rest are prefetch loads in flight: one ends
        if (v < 0) {   // a prefetch keeps what fits
            for (int j = k; j < nm; j++) t[miss[j]] = -1;
            return k;
        }
        while (c->pref[v] == PF_MISS || c->pref[v] == PF_LOADING) __builtin_arm_yield();
        if (c->owner[v] >= 0) c->map[c->owner[v]] = c->tbl[c->owner[v]] = -1;
        c->owner[v] = il * NE + miss[k]; c->used[v] = c->tick; c->pref[v] = 0; c->ready[v] = c->tick; slot[k] = v;
        t[miss[k]] = v;
    }
    return nm;
}

// handshake r: load the experts its layer picked and release the GPU; then prefetch the next layer's guesses
static void serve(ecache *c, uint64_t r) {
    int il = c->req[r % RING].il, n = c->req[r % RING].n, miss[256], slot[256], NE = c->NE;
    c->tick++;
    int32_t *t = c->map + (size_t)il * NE;
    for (int i = 0; i < n; i++) {   // picks a prefetch got right: wait for that load only
        int s = t[c->ids[i]];
        if (s < 0 || (c->pref[s] != PF_LOADING && c->pref[s] != PF_READY)) continue;
        while (c->pref[s] == PF_LOADING) __builtin_arm_yield();
        c->pref[s] = 0; c->pre_used++;
    }
    int bg = c->shadow && n <= SHADOW_LOAD_MAX;   // load in the background, usable c->lag ticks later
    int nm = place(c, il, c->ids, n, miss, slot, 1);
    c->hits += n; c->loads += nm;
    const int *ms = miss, *sl = slot;   // blocks capture pointers
    if (!bg) dispatch_apply((size_t)nm, DISPATCH_APPLY_AUTO, ^(size_t k) { load(c, il, ms[k], sl[k]); });
    else for (int k = 0; k < nm; k++) {
        int e = miss[k], s = slot[k];
        c->pref[s] = PF_MISS; c->ready[s] = c->tick + c->lag;
        dispatch_async(c->pf_queue, ^{ load(c, il, e, s); c->pref[s] = 0; });
    }
    int32_t *gt = c->tbl + (size_t)il * NE;   // the GPU's table of this layer: the usable slots
    for (int e = 0; e < NE; e++) {
        int s = t[e];
        gt[e] = s >= 0 && c->ready[s] <= c->tick ? s : -1;
        if (gt[e] >= 0) while (c->pref[s] == PF_MISS) __builtin_arm_yield();   // due now: wait for a late load
    }
    if (c->shadow) for (int i = 0; i < n; i++) c->shadowed += gt[c->ids[i]] < 0;
    c->served = r + 1;
    c->ev.signaledValue = 2 * r + 2;
    if (!c->req[r % RING].pf || bg) return;   // a decode prefetch's timing would pick the copy
    // guesses: slots of this tick are protected, the GPU is now reading this layer's experts
    int pm[256], ps[256], np = place(c, il + 1, c->pred, n, pm, ps, 0);
    c->pre += np;
    for (int k = 0; k < np; k++) {
        int e = pm[k], s = ps[k], l1 = il + 1;
        c->pref[s] = PF_LOADING;
        dispatch_async(c->pf_queue, ^{ load(c, l1, e, s); c->pref[s] = PF_READY; });
    }
}

static void *service(void *arg) {
    ecache *c = arg;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        while (c->served == c->issued) pthread_cond_wait(&c->cv, &c->mu);
        uint64_t r = c->served;
        pthread_mutex_unlock(&c->mu);
        while (c->ev.signaledValue < 2 * r + 1) __builtin_arm_yield();
        pthread_mutex_lock(&c->mu);
        if (c->served == r) serve(c, r);   // else ecache_release dropped it
        pthread_mutex_unlock(&c->mu);
    }
    return NULL;
}

void ecache_init(gpu *g, metalmoe *m) {
    size_t bytes = ecache_bytes();
    if (!bytes) return;
    ecache *c = calloc(1, sizeof *c);
    c->NE = m->n_expert; c->L = m->n_layer;
    c->mb = row_bytes(m->L[0].gate_exps.type, m->n_embd) * m->n_ff_exp;
    for (int il = 0; il < m->n_layer; il++) {
        const layer *l = &m->L[il];
        if (row_bytes(l->gate_exps.type, m->n_embd) * m->n_ff_exp != c->mb || row_bytes(l->up_exps.type, m->n_embd) * m->n_ff_exp != c->mb ||
            row_bytes(l->down_exps.type, m->n_ff_exp) * m->n_embd != c->mb) {
            fprintf(stderr, "expert cache: expert matrices of different sizes, cache off\n"); free(c); return;
        }
        const void *src[3] = { l->gate_exps.d, l->up_exps.d, l->down_exps.d };
        for (int k = 0; k < 3; k++)
            for (int s = 0; s < m->n_shards; s++) {
                const gguf *f = &m->shard[s];
                if ((const uint8_t *)src[k] >= f->map && (const uint8_t *)src[k] < f->map + f->size)
                    c->fd[il][k] = f->fd, c->off[il][k] = (const uint8_t *)src[k] - f->map;
            }
    }
    int all = m->n_layer * m->n_expert;
    if (bytes == 1) bytes = ecache_auto_bytes(g);   // auto: clamped below to one layer .. every expert
    c->n_slot = (int)(bytes / (3 * c->mb));
    if (c->n_slot < m->n_expert) c->n_slot = m->n_expert;   // one layer's picks must fit at once
    if (c->n_slot > all) c->n_slot = all;
    g->pool = [g->dev newBufferWithLength:3 * c->mb * c->n_slot options:MTLResourceStorageModeShared];
    if (!g->pool) { fprintf(stderr, "expert cache: no pool of %d slots\n", c->n_slot); exit(1); }
    c->pool = g->pool.contents;
    c->tbl = (int32_t *)g->I.contents + g->i_tbl; c->ids = (const int32_t *)g->I.contents + g->i_ids;
    c->pred = (const int32_t *)g->I.contents + g->i_pred; c->pref = calloc(c->n_slot, 1);
    c->pf_queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    c->map = malloc(sizeof *c->map * all); c->shadow = g->shadow;
    c->ready = calloc(c->n_slot, sizeof *c->ready); c->lag = 2 * m->n_layer;
    for (int i = 0; i < all; i++) c->tbl[i] = c->map[i] = -1;
    c->owner = malloc(sizeof *c->owner * c->n_slot); c->used = calloc(c->n_slot, sizeof *c->used);
    for (int s = 0; s < c->n_slot; s++) c->owner[s] = -1;
    c->ev = [g->dev newSharedEvent];
    pthread_mutex_init(&c->mu, NULL); pthread_cond_init(&c->cv, NULL);
    pthread_t th;
    pthread_create(&th, NULL, service, c);
    pthread_detach(th);
    g->ec = c;
    fprintf(stderr, "expert cache: %d of %d experts (%.1f GB)\n", c->n_slot, all, 3.0 * c->mb * c->n_slot / 1e9);
}

// Encode the handshake of layer il, whose router picked n entries: end the encoder, signal, wait, open a new encoder.
id<MTLComputeCommandEncoder> ecache_handshake(gpu *g, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> e, int il, int n, int pf) {
    ecache *c = g->ec;
    [e endEncoding];
    pthread_mutex_lock(&c->mu);
    while (c->issued - c->served >= RING) { pthread_mutex_unlock(&c->mu); __builtin_arm_yield(); pthread_mutex_lock(&c->mu); }
    uint64_t r = c->issued++;
    c->req[r % RING].il = il; c->req[r % RING].n = n; c->req[r % RING].pf = pf;
    pthread_cond_signal(&c->cv);
    pthread_mutex_unlock(&c->mu);
    [cb encodeSignalEvent:c->ev value:2 * r + 1];
    [cb encodeWaitForEvent:c->ev value:2 * r + 2];
    return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}

// After a failed command buffer its handshakes never signal: drop them and release any waiter.
void ecache_release(gpu *g) {
    ecache *c = g->ec;
    if (!c) return;
    pthread_mutex_lock(&c->mu);
    c->served = c->issued;
    if (c->ev.signaledValue < 2 * c->issued) c->ev.signaledValue = 2 * c->issued;
    pthread_mutex_unlock(&c->mu);
}

uint64_t metalmoe_gpu_expert_shadowed(const metalmoe *m) { gpu *g = m->gpu; return g && g->ec ? g->ec->shadowed : 0; }

void metalmoe_gpu_expert_cache_stats(const metalmoe *m, uint64_t *hits, uint64_t *loads, int *slots, uint64_t *pre, uint64_t *pre_used) {
    gpu *g = m->gpu; ecache *c = g ? g->ec : NULL;
    *hits = c ? c->hits : 0; *loads = c ? c->loads : 0; *slots = c ? c->n_slot : 0;
    if (pre) *pre = c ? c->pre : 0;
    if (pre_used) *pre_used = c ? c->pre_used : 0;
}
