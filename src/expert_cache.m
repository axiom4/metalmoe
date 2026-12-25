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
#include <fcntl.h>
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
    int n_slot, NE, L, nm, scan;        // nm: matrices per expert; scan: see ecache_src
    size_t mb;                          // bytes of one expert matrix (gate, up and down are the same size)
    size_t st;                          // from one matrix to the next in the pool: mb, nocache: a page more (see load)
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
    int fd[MAX_LAYERS][3]; int64_t off[MAX_LAYERS][3];   // gate, up, down tensors: file and offset (read, not mmap:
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

// the pages macOS can hand out without swapping: free, of files, purgeable. 0: not known
static size_t reclaimable(void) {
    vm_statistics64_data_t v; mach_msg_type_number_t n = HOST_VM_INFO64_COUNT; vm_size_t page;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&v, &n) != KERN_SUCCESS ||
        host_page_size(mach_host_self(), &page) != KERN_SUCCESS) return 0;
    return (size_t)(v.free_count + v.external_page_count + v.purgeable_count) * page;
}
// a server that just ended gives its memory back within some 0.3 s: read again while it grows
size_t metalmoe_free_memory(void) {
    size_t sys = reclaimable(), now;
    while (usleep(300000), (now = reclaimable()) > sys + 500000000) sys = now;
    return sys;
}
// METALMOE_EXPERT_CACHE_GB=auto: what is free once every other buffer exists, the smaller of the GPU working set left
// and the reclaimable memory, minus a reserve for the page cache the misses are read through, the prompt snapshots and
// other apps
static size_t ecache_auto_bytes(gpu *g, size_t pending) {
    const size_t reserve = 6000000000ull;
    size_t gpu_left = g->dev.recommendedMaxWorkingSetSize > g->dev.currentAllocatedSize
                    ? g->dev.recommendedMaxWorkingSetSize - g->dev.currentAllocatedSize : 0;
    size_t sys = metalmoe_free_memory();
    if (!sys) sys = gpu_left;
    sys = sys > pending ? sys - pending : 0;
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

// nocache: macOS reads past its page cache only whole pages of the file into whole pages of memory, so the matrix starts
// in its slot as far into a page as in the file (mb is a multiple of the page: the same for every expert of a tensor)
static size_t lead(const ecache *c, int il, int mat) { return c->st > c->mb ? (size_t)c->off[il][mat] % PAGE : 0; }
uint64_t ecache_at(const gpu *g, int il, int mat, uint64_t *stride) {
    const ecache *c = g->ec;
    *stride = c->nm * c->st;
    return mat * c->st + lead(c, il, mat);
}
static void load_mat(ecache *c, int il, int e, int slot, int mat) {
    size_t skip = lead(c, il, mat), len = skip ? c->st : c->mb;   // the last page may end with the file
    uint8_t *dst = c->pool + (c->nm * (size_t)slot + mat) * c->st;
    off_t at = c->off[il][mat] + (off_t)e * c->mb - skip;
    for (size_t got = 0; got < skip + c->mb;) {
        ssize_t r = pread(c->fd[il][mat], dst + got, len - got, at + got);
        if (r <= 0) { perror("expert cache: pread"); exit(1); }   // the file was validated: only I/O errors land here
        got += r;
    }
}
static void load(ecache *c, int il, int e, int slot) { for (int mat = 0; mat < c->nm; mat++) load_mat(c, il, e, slot, mat); }

// Give the missing experts among n picks of layer il slots: least recently used, not picked in this tick (those
// the GPU reads now or next). Returns how many got one (all, unless the slots run out); their experts and slots in
// miss / slot, the table already updated.
static int place(ecache *c, int il, const int32_t *ids, int n, int *miss, int *slot, int must) {
    int NE = c->NE, nm = 0, last = c->scan && n > NE;   // last: a prefill block, the slots used last go first
    int32_t *t = c->map + (size_t)il * NE;
    for (int i = 0; i < n; i++) {
        int e = ids[i];
        if (t[e] >= 0) c->used[t[e]] = c->tick;
        else if (t[e] == -1) { t[e] = -2; miss[nm++] = e; }   // -2: queued, so a repeat is skipped
    }
    for (int k = 0; k < nm; k++) {
        int v = -1;
        uint64_t best = UINT64_MAX;
        for (int s = 0; s < c->n_slot; s++) {   // a slot still being prefetched into is not free (shadow: waited for)
            if (c->used[s] >= c->tick || (!c->shadow && c->pref[s] == PF_LOADING)) continue;
            uint64_t key = c->owner[s] < 0 ? 0 : last ? UINT64_MAX - 1 - c->used[s] : c->used[s];
            if (key < best) best = key, v = s;
        }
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
    int il = c->req[r % RING].il, n = c->req[r % RING].n, miss[1024], slot[1024], NE = c->NE;   // at most NE distinct picks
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
    size_t mats = c->nm;   // an expert's matrices together: 0.49 instead of 0.63 ms for one of Mistral 5's
    if (!bg) dispatch_apply(nm * mats, DISPATCH_APPLY_AUTO, ^(size_t k) { load_mat(c, il, ms[k / mats], sl[k / mats], (int)(k % mats)); });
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
    int pm[1024], ps[1024], np = place(c, il + 1, c->pred, n, pm, ps, 0);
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

void ecache_start(gpu *g, const ecache_src *src, size_t bytes) {
    ecache *c = calloc(1, sizeof *c);
    c->NE = src->NE; c->L = src->n_layer; c->nm = src->nm; c->mb = src->mb; c->scan = src->scan;
    memcpy(c->fd, src->fd, sizeof c->fd); memcpy(c->off, src->off, sizeof c->off);
    c->st = c->mb;
    if (src->nocache && c->mb % PAGE == 0) {
        c->st += PAGE;
        for (int il = 0; il < c->L; il++) for (int k = 0; k < c->nm; k++) fcntl(c->fd[il][k], F_NOCACHE, 1);
    }
    if (c->NE > 1024) { fprintf(stderr, "expert cache: more than 1024 experts per layer\n"); exit(1); }
    int all = c->L * c->NE;
    if (bytes == 1) bytes = ecache_auto_bytes(g, src->pending);   // auto: clamped below to one layer .. every expert
    size_t eb = c->nm * c->st, slots = bytes / eb;
    c->n_slot = slots > (size_t)all ? all : (int)slots;
    if (c->n_slot < c->NE) c->n_slot = c->NE;   // one layer's picks must fit at once
    g->pool = [g->dev newBufferWithLength:eb * c->n_slot options:MTLResourceStorageModeShared];
    if (!g->pool) { fprintf(stderr, "expert cache: no pool of %d slots\n", c->n_slot); exit(1); }
    c->pool = g->pool.contents;
    c->tbl = (int32_t *)g->I.contents + g->i_tbl; c->ids = (const int32_t *)g->I.contents + g->i_ids;
    c->pred = (const int32_t *)g->I.contents + g->i_pred; c->pref = calloc(c->n_slot, 1);
    c->pf_queue = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    c->map = malloc(sizeof *c->map * all); c->shadow = g->shadow;
    c->ready = calloc(c->n_slot, sizeof *c->ready); c->lag = 2 * c->L;
    for (int i = 0; i < all; i++) c->tbl[i] = c->map[i] = -1;
    c->owner = malloc(sizeof *c->owner * c->n_slot); c->used = calloc(c->n_slot, sizeof *c->used);
    for (int s = 0; s < c->n_slot; s++) c->owner[s] = -1;
    c->ev = [g->dev newSharedEvent];
    pthread_mutex_init(&c->mu, NULL); pthread_cond_init(&c->cv, NULL);
    pthread_t th;
    pthread_create(&th, NULL, service, c);
    pthread_detach(th);
    g->ec = c;
    fprintf(stderr, "expert cache: %d of %d experts (%.1f GB)\n", c->n_slot, all, (double)eb * c->n_slot / 1e9);
}

void ecache_init(gpu *g, metalmoe *m) {
    size_t bytes = ecache_bytes();
    if (!bytes) return;
    ecache_src c = { .n_layer = m->n_layer, .NE = m->n_expert, .nm = 3, .mb = row_bytes(m->L[0].gate_exps.type, m->n_embd) * m->n_ff_exp };
    for (int il = 0; il < m->n_layer; il++) {
        const layer *l = &m->L[il];
        if (row_bytes(l->gate_exps.type, m->n_embd) * m->n_ff_exp != c.mb || row_bytes(l->up_exps.type, m->n_embd) * m->n_ff_exp != c.mb ||
            row_bytes(l->down_exps.type, m->n_ff_exp) * m->n_embd != c.mb) {
            fprintf(stderr, "expert cache: expert matrices of different sizes, cache off\n"); return;
        }
        const void *src[3] = { l->gate_exps.d, l->up_exps.d, l->down_exps.d };
        for (int k = 0; k < 3; k++)
            for (int s = 0; s < m->n_shards; s++) {
                const gguf *f = &m->shard[s];
                if ((const uint8_t *)src[k] >= f->map && (const uint8_t *)src[k] < f->map + f->size)
                    c.fd[il][k] = f->fd, c.off[il][k] = (const uint8_t *)src[k] - f->map;
            }
    }
    // auto: 12 GB hold what about 99% of the routings use. A larger pool gains little, and one that takes the memory other
    // apps were just pushed out of stalls every command buffer (measured with a full swap: 46-49 s a request instead of 8-10)
    if (bytes == 1) { bytes = ecache_auto_bytes(g, 0); if (bytes > 12000000000ull) bytes = 12000000000ull; }
    ecache_start(g, &c, bytes);
}

// Encode the handshake of layer il, whose router picked n entries: end the encoder, signal, wait, open a new encoder.
id<MTLComputeCommandEncoder> ecache_handshake(gpu *g, id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> e, int il, int n, int pf) {
    [e endEncoding];
    ecache_wait(g, cb, ecache_signal(g, cb, il, n, pf));
    return [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
}
uint64_t ecache_signal(gpu *g, id<MTLCommandBuffer> cb, int il, int n, int pf) {
    ecache *c = g->ec;
    pthread_mutex_lock(&c->mu);
    while (c->issued - c->served >= RING) { pthread_mutex_unlock(&c->mu); __builtin_arm_yield(); pthread_mutex_lock(&c->mu); }
    uint64_t r = c->issued++;
    c->req[r % RING].il = il; c->req[r % RING].n = n; c->req[r % RING].pf = pf;
    pthread_cond_signal(&c->cv);
    pthread_mutex_unlock(&c->mu);
    [cb encodeSignalEvent:c->ev value:2 * r + 1];
    return r;
}
void ecache_wait(gpu *g, id<MTLCommandBuffer> cb, uint64_t r) { [cb encodeWaitForEvent:g->ec->ev value:2 * r + 2]; }

// After a failed command buffer its handshakes never signal: drop them and release any waiter.
void ecache_release(gpu *g) {
    ecache *c = g->ec;
    if (!c) return;
    pthread_mutex_lock(&c->mu);
    c->served = c->issued;
    if (c->ev.signaledValue < 2 * c->issued) c->ev.signaledValue = 2 * c->issued;
    pthread_mutex_unlock(&c->mu);
}

void ecache_stats(const gpu *g, uint64_t *hits, uint64_t *loads, int *slots) {
    const ecache *c = g ? g->ec : NULL;
    *hits = c ? c->hits : 0; *loads = c ? c->loads : 0; *slots = c ? c->n_slot : 0;
}
uint64_t metalmoe_gpu_expert_shadowed(const metalmoe *m) { gpu *g = m->gpu; return g && g->ec ? g->ec->shadowed : 0; }

void metalmoe_gpu_expert_cache_stats(const metalmoe *m, uint64_t *hits, uint64_t *loads, int *slots, uint64_t *pre, uint64_t *pre_used) {
    gpu *g = m->gpu; ecache *c = g ? g->ec : NULL;
    ecache_stats(g, hits, loads, slots);
    if (pre) *pre = c ? c->pre : 0;
    if (pre_used) *pre_used = c ? c->pre_used : 0;
}
