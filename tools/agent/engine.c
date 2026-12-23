// The inference engine in this process: metalmoe_server's request path built with METALMOE_EMBED. The model loads on
// a thread at startup (the screen is up meanwhile); requests then run one at a time (api.c, through a socketpair).
#include "agent.h"
#include <mach-o/dyld.h>
#include <pthread.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

int metalmoe_engine_load(const char *path, const char *mtp, const char *mmproj, int n_ctx, const char *snapdir, const char *searx);

static volatile int state;   // 0 loading, 1 ready, -1 failed
static char err[512], *model, *mtp, *mmproj, *snap;

static char *repo_root(void) {   // the binary is <repo>/build/metalmoe_agent
    char exe[4096], real[4096]; uint32_t n = sizeof exe;
    if (_NSGetExecutablePath(exe, &n) || !realpath(exe, real)) return xstrdup(".");
    char *s = strrchr(real, '/'); if (s) *s = 0;
    s = strrchr(real, '/'); if (s) *s = 0;
    return xstrdup(real);
}
static void *loader(void *a) {
    (void)a;
    const char *sx = getenv("METALMOE_SEARXNG");
    if (metalmoe_engine_load(model, mtp, mmproj, C.ctx, snap, sx && *sx ? sx : NULL)) {
        snprintf(err, sizeof err, "cannot load %s (details in ~/.metalmoe/logs/engine.log)", model);
        state = -1;
    } else state = 1;
    return NULL;
}
int engine_start(const char *name) {
    char *root = repo_root();
    int ablated = 0; char base[64];
    snprintf(base, sizeof base, "%s", name);
    char *dash = strstr(base, "-ablated"); if (dash && !dash[8]) { *dash = 0; ablated = 1; }
    const char *home = getenv("HOME");
    if (!strcmp(base, "qwen")) {
        model = xasprintf("%s/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", root);
        mtp = xasprintf("%s/models/mtp-Qwen4-35B-A3B-Q8_0.gguf", root);
        mmproj = xasprintf("%s/models/mmproj-Qwen4-35B-A3B-BF16.gguf", root);   // image encoder, optional
        snap = xasprintf("%s/.cache/metalmoe", home);
        setenv("METALMOE_EXPERT_CACHE_GB", "auto", 0);   // the experts in a pool sized to the memory free at load
        if (ablated) { char *a = xasprintf("%s/models/uncensored-edit.safetensors", root); setenv("METALMOE_ABLATE", a, 1); free(a); }
        if (!strcmp(C.model, "local")) { free(C.model); C.model = xstrdup("qwen4"); }
    } else if (!strcmp(base, "inkling")) {
        model = xasprintf("%s/models/Inkling-2-Mini-UD-Q4_K_M.gguf", root);
        mtp = xasprintf("%s/models/Inkling-2-Mini-mtp.safetensors", root);   // DSpark drafter, optional
        mmproj = xasprintf("%s/models/mmproj-Inkling-2-Mini-BF16.gguf", root);
        snap = xasprintf("%s/.cache/metalmoe-inkling", home);
        if (ablated) { char *a = xasprintf("%s/models/inkling-uncensored-edit.safetensors", root); setenv("METALMOE_ABLATE", a, 1); free(a); }
        if (!strcmp(C.model, "local")) { free(C.model); C.model = xstrdup("inkling"); }
    } else if (!strcmp(name, "glimmer")) {   // no drafter, no ablation edit
        model = xasprintf("%s/models/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", root);
        mmproj = xasprintf("%s/models/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf", root);
        snap = xasprintf("%s/.cache/metalmoe-glimmer", home);
        if (!strcmp(C.model, "local")) { free(C.model); C.model = xstrdup("glimmer"); }
    } else if (!strcmp(name, "mistral")) {   // experts from the file through the cache; no ablation edit
        model = xasprintf("%s/models/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", root);
        mtp = xasprintf("%s/models/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf", root);   // optional, as the image encoder
        mmproj = xasprintf("%s/models/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", root);
        snap = xasprintf("%s/.cache/metalmoe-mistral", home);
        if (!strcmp(C.model, "local")) { free(C.model); C.model = xstrdup("mistral"); }
    } else if (strstr(name, ".gguf")) model = abs_path(name);   // any GGUF the engine reads, no MTP
    else { snprintf(err, sizeof err, "unknown model %s: qwen, inkling, qwen-ablated, inkling-ablated, glimmer, mistral or a .gguf path", name); free(root); return -1; }
    free(root);
    struct stat st;
    if (stat(model, &st)) { snprintf(err, sizeof err, "model file not found: %s", model); return -1; }
    if (mtp && stat(mtp, &st)) { free(mtp); mtp = NULL; }
    if (!mmproj) C.no_images = "no image encoder for this model";
    else if (stat(mmproj, &st)) { C.no_images = xasprintf("the model's image encoder is missing: %s", mmproj); mmproj = NULL; }
    // two models do not fit in 36 GB: swap, then GPU resets
    char *argv[] = { "pgrep", "-f", "build/metalmoe_server", NULL };
    proc_res r;
    if (!proc_run(argv, NULL, NULL, 5000, 0, 0, &r) && r.status == 0) {
        snprintf(err, sizeof err, "a metalmoe_server is running (pid %.*s): stop it first (tools/cc.sh stop), or connect to it with --url",
                 (int)strcspn(r.out.p, "\n"), r.out.p);
        proc_res_free(&r); return -1;
    }
    proc_res_free(&r);
    // one model per machine: a lock held while this process lives, and agents started before the lock existed
    mkdirs(C.home_dir);
    char *lf = xasprintf("%s/engine.lock", C.home_dir);
    int fd = open(lf, O_RDWR | O_CREAT, 0600);
    free(lf);
    if (fd < 0 || flock(fd, LOCK_EX | LOCK_NB)) { snprintf(err, sizeof err, "another metalmoe_agent has the model loaded: close it first"); return -1; }
    char *argv2[] = { "pgrep", "-f", "build/metalmoe_agent", NULL };
    if (!proc_run(argv2, NULL, NULL, 5000, 0, 0, &r)) {
        for (char *l = r.out.p; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL)
            if (atoi(l) > 0 && atoi(l) != (int)getpid()) {
                snprintf(err, sizeof err, "another metalmoe_agent is running (pid %d): close it first", atoi(l));
                proc_res_free(&r); return -1;
            }
        proc_res_free(&r);
    }
    pthread_t th;
    if (pthread_create(&th, NULL, loader, NULL)) { snprintf(err, sizeof err, "cannot start the loader"); return -1; }
    pthread_detach(th);
    return 0;
}
const char *engine_error(void) { return err; }
int engine_wait(void) {
    if (state) return state;
    tui_busy("Loading the model");
    while (!state) { if (tui_active) tui_pump(); usleep(50000); }
    tui_busy(state > 0 ? "Thinking" : NULL);
    return state;
}
