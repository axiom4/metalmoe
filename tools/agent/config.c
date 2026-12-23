// Utilities, settings, permission rules, hooks, sessions, memory files, custom commands and agents, processes.
#include "agent.h"
#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <fnmatch.h>
#include <poll.h>
#include <regex.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

config C;

// ---------------------------------------------------------------- JSON values
jv jstrn(const char *s, size_t n) { jv v = { .t = J_STR, .len = n }; v.s = malloc(n + 1); if (!v.s) abort(); memcpy(v.s, s, n); v.s[n] = 0; return v; }
jv jstrv(const char *s) { return jstrn(s ? s : "", s ? strlen(s) : 0); }
jv jnumv(double x) {
    char t[64];
    if (x == (long long)x) snprintf(t, sizeof t, "%lld", (long long)x); else snprintf(t, sizeof t, "%.17g", x);
    jv v = { .t = J_NUM }; v.s = xstrdup(t); v.len = strlen(t); return v;
}
jv jboolv(int b) { jv v = { .t = b ? J_TRUE : J_FALSE }; return v; }
jv jobj(void) { jv v = { .t = J_OBJ }; return v; }
jv jarr(void) { jv v = { .t = J_ARR }; return v; }
jv jcopy(const jv *v) {
    jv c = { .t = v->t, .len = v->len };
    if (v->s) { c.s = malloc(v->len + 1); if (!c.s) abort(); memcpy(c.s, v->s, v->len + 1); }
    for (int i = 0; i < v->n; i++) {
        jv *x = jpush(&c); *x = jcopy(&v->a[i]);
        if (c.t == J_OBJ) c.k[i] = xstrdup(v->k[i]);
    }
    return c;
}
void jset(jv *o, const char *key, jv val) {
    jv *x = jget(o, key);
    if (x) { jfree(x); *x = val; return; }
    x = jpush(o); *x = val; o->k[o->n - 1] = xstrdup(key);
}
void jappend(jv *a, jv val) { *jpush(a) = val; }
void jdel(jv *o, const char *key) {
    for (int i = 0; i < o->n; i++) if (!strcmp(o->k[i], key)) {
        jfree(&o->a[i]); free(o->k[i]);
        memmove(&o->a[i], &o->a[i + 1], (o->n - i - 1) * sizeof *o->a);
        memmove(&o->k[i], &o->k[i + 1], (o->n - i - 1) * sizeof *o->k);
        o->n--; return;
    }
}
int jgeti(const jv *o, const char *key, int def) { jv *v = jget(o, key); return v && v->t == J_NUM ? atoi(v->s) : def; }
int jgetb(const jv *o, const char *key, int def) { jv *v = jget(o, key); return v ? v->t == J_TRUE : def; }
jv *jparse_str(const char *s) {
    jv *v = calloc(1, sizeof *v);
    if (!v || jparse_all(s, strlen(s), v)) { free(v); return NULL; }
    return v;
}
void jfree_p(jv *v) { if (v) { jfree(v); free(v); } }
char *jdump(const jv *v) { sb b = {0}; jw(&b, v); return b.p; }

// ---------------------------------------------------------------- files and strings
char *xstrdup(const char *s) { char *d = strdup(s ? s : ""); if (!d) abort(); return d; }
char *xasprintf(const char *f, ...) {
    va_list a; va_start(a, f); char *s = NULL;
    if (vasprintf(&s, f, a) < 0) abort();
    va_end(a); return s;
}
char *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    sb b = {0}; char t[65536]; size_t k;
    while ((k = fread(t, 1, sizeof t, f)) > 0) sb_put(&b, t, k);
    fclose(f);
    if (!b.p) sb_put(&b, "", 0);
    if (n) *n = b.n;
    return b.p;
}
int mkdirs(const char *dir) {
    char *d = xstrdup(dir);
    for (char *p = d + 1; *p; p++) if (*p == '/') { *p = 0; mkdir(d, 0755); *p = '/'; }
    int r = mkdir(d, 0755) && errno != EEXIST ? -1 : 0;
    free(d); return r;
}
// through a file beside it: a full disk or a kill leaves the old content. A symlink to a file stays; one to nothing is replaced,
// not followed
int write_file(const char *path, const char *s, size_t n) {
    char *d = xstrdup(path), *sl = strrchr(d, '/'), real[4096]; struct stat st;
    if (sl && sl != d) { *sl = 0; mkdirs(d); }
    free(d);
    const char *to = realpath(path, real) ? real : path;
    int old = !stat(to, &st);
    if (old && access(to, W_OK)) return -1;
    char *tmp = xasprintf("%s.%d.tmp", to, (int)getpid()); unlink(tmp);
    int fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL, 0666);
    if (fd >= 0 && old) fchmod(fd, st.st_mode & 07777);
    FILE *f = fd < 0 ? NULL : fdopen(fd, "wb");
    int ok = f && fwrite(s, 1, n, f) == n;
    if (f && fclose(f)) ok = 0;
    if (ok && rename(tmp, to)) ok = 0;
    if (!ok) { int e = errno; unlink(tmp); errno = e; }
    free(tmp);
    return ok ? 0 : -1;
}
// keeps the head and the tail: errors usually sit at the end of a long output
void truncate_middle(sb *s, size_t max) {
    if (s->n <= max) return;
    size_t h = max / 2, t = max - h, cut = s->n - h - t;
    while (h > 0 && (s->p[h] & 0xC0) == 0x80) h--;   // whole UTF-8 characters
    size_t ts = s->n - t; while (ts < s->n && (s->p[ts] & 0xC0) == 0x80) ts++;
    char note[96]; int k = snprintf(note, sizeof note, "\n\n... [%zu characters truncated] ...\n\n", cut);
    sb o = {0}; sb_put(&o, s->p, h); sb_put(&o, note, k); sb_put(&o, s->p + ts, s->n - ts);
    free(s->p); *s = o;
}
char *abs_path(const char *p) {
    char *raw = p[0] == '/' ? xstrdup(p) : p[0] == '~' && (p[1] == '/' || !p[1]) ? xasprintf("%s%s", getenv("HOME"), p + 1)
                                                                               : xasprintf("%s/%s", C.cwd, p);
    // normalize . and .. without touching the file system
    char **part = calloc(strlen(raw) + 1, sizeof *part); int n = 0;
    for (char *s = strtok(raw, "/"); s; s = strtok(NULL, "/")) {
        if (!strcmp(s, ".")) continue;
        if (!strcmp(s, "..")) { if (n) n--; continue; }
        part[n++] = s;
    }
    sb o = {0};
    for (int i = 0; i < n; i++) { sb_puts(&o, "/"); sb_puts(&o, part[i]); }
    if (!o.p) sb_puts(&o, "/");
    free(part); free(raw);
    return o.p;
}
static int under(const char *path, const char *dir) {
    size_t n = strlen(dir);
    while (n > 1 && dir[n - 1] == '/') n--;
    return !strncmp(path, dir, n) && (path[n] == '/' || !path[n] || n == 1);
}
// symlinks resolved: the real path of the longest existing prefix, then the rest
static char *resolve(const char *abs) {
    char buf[4096];
    if (realpath(abs, buf)) return xstrdup(buf);
    char *d = xstrdup(abs), *sl = strrchr(d, '/');
    if (!sl || sl == d) { free(d); return xstrdup(abs); }
    *sl = 0;
    char *rp = resolve(d), *r = xasprintf("%s/%s", rp, sl + 1);
    free(d); free(rp); return r;
}
// the agent works only inside the working directory (a symlink there that leads out does not count)
int path_inside_workdirs(const char *abs) {
    char *r = resolve(abs); int in = under(r, C.cwd); free(r); return in;
}
// a file outside that the user showed the model: it may Read it again, such as a PDF's other pages. By its real path: a symlink
// put there later does not count
static jv shown = { .t = J_ARR };
void path_show(const char *abs) { char *r = resolve(abs); jappend(&shown, jstrv(r)); free(r); }
static int path_shown(const char *abs) {
    char *r = resolve(abs); int in = 0;
    for (int i = 0; i < shown.n; i++) in |= !strcmp(shown.a[i].s, r);
    free(r); return in;
}

// ---------------------------------------------------------------- processes
static double now_ms(void) { struct timeval t; gettimeofday(&t, NULL); return t.tv_sec * 1e3 + t.tv_usec / 1e3; }
void proc_res_free(proc_res *r) { free(r->out.p); free(r->err.p); free(r->fd3.p); memset(r, 0, sizeof *r); }
// posix_spawn, not fork: this process holds the model, and fork copies the memory wired for the GPU. With Mistral 5's expert
// pool every command cost 54 s.
int proc_spawn(pid_t *pid, char *const argv[], const char *cwd, char *const env[], int in, int out, int err, int f3) {
    extern char **environ;
    posix_spawn_file_actions_t fa; posix_spawnattr_t at;
    int fd[4] = { in, out, err, f3 };
    posix_spawn_file_actions_init(&fa); posix_spawnattr_init(&at);
    posix_spawnattr_setflags(&at, POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_CLOEXEC_DEFAULT);
    posix_spawnattr_setpgroup(&at, 0);
    for (int i = 0; i < 4; i++) if (fd[i] >= 0) posix_spawn_file_actions_adddup2(&fa, fd[i], i);
    if (cwd) posix_spawn_file_actions_addchdir(&fa, cwd);
    int e = posix_spawnp(pid, argv[0], &fa, &at, argv, env ? env : environ);
    posix_spawn_file_actions_destroy(&fa); posix_spawnattr_destroy(&at);
    return e;
}
// the commands proc_run waits for: more than one when tui_pump, called from here, runs another
static pid_t running[8]; static int nrunning;
void proc_kill_all(void) { for (int i = 0; i < nrunning && i < 8; i++) kill(-running[i], SIGTERM); }
int proc_run(char *const argv[], const char *cwd, const char *stdin_data, int timeout_ms, int merge_err, int want_fd3, proc_res *r) {
    memset(r, 0, sizeof *r);
    int pin[2], pout[2], perr[2], p3[2] = { -1, -1 };
    if (pipe(pin) || pipe(pout) || pipe(perr) || (want_fd3 && pipe(p3))) return -1;
    pid_t pid;
    int e = proc_spawn(&pid, argv, cwd, NULL, pin[0], pout[1], merge_err ? pout[1] : perr[1], p3[1]);
    close(pin[0]); close(pout[1]); close(perr[1]); if (want_fd3) close(p3[1]);
    if (e) {   // not started: the status a shell gives
        close(pin[1]); close(pout[0]); close(perr[0]); if (want_fd3) close(p3[0]);
        r->status = e == ENOENT && (!cwd || !access(cwd, F_OK)) ? 127 : 126;
        sb_puts(&r->out, ""); sb_puts(&r->err, ""); sb_puts(&r->fd3, "");
        sb_puts(merge_err ? &r->out : &r->err, strerror(e));
        return 0;
    }
    running[nrunning++ & 7] = pid;
    signal(SIGPIPE, SIG_IGN);
    size_t nin = stdin_data ? strlen(stdin_data) : 0, sent = 0;
    if (nin) fcntl(pin[1], F_SETFL, O_NONBLOCK); else { close(pin[1]); pin[1] = -1; }
    struct pollfd fds[4] = { { pout[0], POLLIN, 0 }, { perr[0], POLLIN, 0 }, { p3[0], POLLIN, 0 }, { pin[1], POLLOUT, 0 } };
    sb *dst[3] = { &r->out, &r->err, &r->fd3 };
    int open_n = want_fd3 ? 3 : 2, status = 0, done = 0;
    double t0 = now_ms(), t_done = 0, kill_at = 0;
    while (open_n > 0 || !done) {
        int k = poll(fds, 4, 100);
        for (int i = 0; k > 0 && i < 3; i++) if (fds[i].fd >= 0 && fds[i].revents) {
            char t[65536]; ssize_t m = read(fds[i].fd, t, sizeof t);
            if (m > 0) { if (dst[i]->n < (8u << 20)) sb_put(dst[i], t, m); }
            else { close(fds[i].fd); fds[i].fd = -1; open_n--; }
        }
        if (k > 0 && fds[3].fd >= 0 && fds[3].revents) {   // the input goes in while the output comes out: neither side waits for the other
            ssize_t m = write(pin[1], stdin_data + sent, nin - sent);
            if (m > 0) sent += m;
            if (sent == nin || (m < 0 && errno != EAGAIN && errno != EINTR)) { close(pin[1]); fds[3].fd = -1; }
        }
        if (done && (k <= 0 || now_ms() - t_done > 1000)) break;   // the child exited; one it left in the background may keep the pipes open
        if (!done && waitpid(pid, &status, WNOHANG) == pid) { done = 1; t_done = now_ms(); }
        if (tui_active) tui_pump();
        if (!done && !kill_at && (g_interrupt || (timeout_ms && now_ms() - t0 > timeout_ms))) {
            if (g_interrupt) r->interrupted = 1; else r->timed_out = 1;
            kill(-pid, SIGTERM); kill_at = now_ms() + 2000;
        }
        if (kill_at && !done && now_ms() > kill_at) { kill(-pid, SIGKILL); kill_at = now_ms() + 1e9; }
    }
    if (kill_at) kill(-pid, SIGKILL);   // what is left of its group
    nrunning--;
    for (int i = 0; i < 4; i++) if (fds[i].fd >= 0) close(fds[i].fd);
    r->status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    for (int i = 0; i < 3; i++) if (!dst[i]->p) sb_put(dst[i], "", 0);
    return 0;
}

// ---------------------------------------------------------------- sandbox
// The Bash tool runs under sandbox-exec: writes only in the working directory and $TMPDIR (and /dev/null, the
// terminal), no reads of keys and credentials; everything else (reading the system, the network) as usual. Not in a .metalmoe
// folder, in any case of its letters: hooks and MCP servers written there would run outside the sandbox at the next start. Nor in the
// project's .git/hooks, which run when the user calls git.
// shortcut: .git/config can name programs too, but git itself writes it (push -u, checkout -b); close it if a model ever does that
static void sbpl_str(sb *o, const char *s) {
    sb_puts(o, "\"");
    for (; *s; s++) { if (*s == '"' || *s == '\\') sb_puts(o, "\\"); sb_put(o, s, 1); }
    sb_puts(o, "\"");
}
char *sandbox_profile(void) {   // valid until the next call
    static char *prof;
    free(prof);
    sb o = {0}; char tmp[4096];
    const char *t = getenv("TMPDIR");
    sb_puts(&o, "(version 1)(allow default)(deny file-write*)(allow file-write* (subpath ");
    sbpl_str(&o, C.cwd); sb_puts(&o, ")");
    if (t && realpath(t, tmp)) { sb_puts(&o, " (subpath "); sbpl_str(&o, tmp); sb_puts(&o, ")"); }
    sb_puts(&o, " (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/dtracehelper\") (regex #\"^/dev/(tty|fd/|ttys)\"))"
                "(deny file-write* (regex #\"/\\.[mM][eE][tT][aA][lL][mM][oO][eE](/|$)\"))");
    char *git = xasprintf("%s/.git", C.cwd), *hooks = xasprintf("%s/hooks", git);
    if (!access(git, F_OK)) {   // not before: git init fills hooks/ with samples. .git itself too, or it could be moved away and back
        sb_puts(&o, "(deny file-write* (literal "); sbpl_str(&o, git); sb_puts(&o, ") (subpath "); sbpl_str(&o, hooks); sb_puts(&o, "))");
    }
    free(git); free(hooks);
    static const char *secret[] = { ".ssh", ".aws", ".gnupg", ".kube", ".docker", ".azure", ".netrc", ".git-credentials", ".npmrc",
        ".pypirc", ".config/gh", ".config/gcloud", ".config/metalmoe", ".metalmoe", "Library/Keychains", "Library/Cookies", NULL };
    sb_puts(&o, "(deny file-read*");
    for (int i = 0; secret[i]; i++) { char *p = xasprintf("%s/%s", getenv("HOME"), secret[i]); sb_puts(&o, " (subpath "); sbpl_str(&o, p); sb_puts(&o, ")"); free(p); }
    sb_puts(&o, ")");
    return prof = o.p;
}

// ---------------------------------------------------------------- settings
const char *mode_name(int m) {
    static const char *n[] = { "default", "acceptEdits", "plan", "bypassPermissions" };
    return m >= 0 && m < NMODES ? n[m] : "default";
}
int mode_from_name(const char *s) {
    for (int m = 0; m < NMODES; m++) if (s && !strcmp(s, mode_name(m))) return m;
    return -1;
}
static void merge_list(jv *dst, const char *key, const jv *src) {
    jv *s = jget(src, key);
    if (!s || s->t != J_ARR) return;
    if (!jget(dst, key)) jset(dst, key, jarr());
    for (int i = 0; i < s->n; i++) jappend(jget(dst, key), jcopy(&s->a[i]));
}
static void merge_settings(const char *path) {
    char *t = read_file(path, NULL);
    if (!t) return;
    jv *s = jparse_str(t); free(t);
    if (!s || s->t != J_OBJ) {
        fprintf(stderr, "%s: invalid JSON, ignored\n", path);
        char *w = xasprintf("%s%s%s: invalid JSON, ignored", C.warn ? C.warn : "", C.warn ? "\n" : "", path); free(C.warn); C.warn = w;
        jfree_p(s); return;
    }
    jv *p = jget(s, "permissions"), *dp = jget(&C.settings, "permissions");
    if (p && p->t == J_OBJ) {
        merge_list(dp, "allow", p); merge_list(dp, "deny", p); merge_list(dp, "ask", p);
        const char *m = jgets(p, "defaultMode");
        if (m) { if (mode_from_name(m) >= 0) jset(dp, "defaultMode", jstrv(m)); }
    }
    jv *h = jget(s, "hooks"), *dh = jget(&C.settings, "hooks");
    for (int i = 0; h && h->t == J_OBJ && i < h->n; i++) {
        if (!jget(dh, h->k[i])) jset(dh, h->k[i], jarr());
        for (int j = 0; h->a[i].t == J_ARR && j < h->a[i].n; j++) jappend(jget(dh, h->k[i]), jcopy(&h->a[i].a[j]));
    }
    jv *e = jget(s, "env");
    for (int i = 0; e && e->t == J_OBJ && i < e->n; i++) if (e->a[i].t == J_STR) setenv(e->k[i], e->a[i].s, 1);
    jv *m = jget(s, "mcpServers"), *dm = jget(&C.settings, "mcpServers");
    for (int i = 0; m && m->t == J_OBJ && i < m->n; i++) jset(dm, m->k[i], jcopy(&m->a[i]));
    jfree_p(s);
}
static char *env_or(const char *a, const char *b) { const char *v = getenv(a); return xstrdup(v && *v ? v : b); }
static void load_memory(void) {
    sb m = {0};
    const char *names[] = { "AGENTS.md", "CLAUDE.md", ".metalmoe/AGENTS.md" };
    char *p = xasprintf("%s/AGENTS.md", C.home_dir), *t = read_file(p, NULL);
    if (t) sb_printf(&m, "Contents of %s (user instructions, for all projects):\n\n%s\n\n", p, t);
    free(p); free(t);
    // from the root down to the working directory: the nearer files come last and win
    char *cwd = xstrdup(C.cwd);
    for (size_t i = 1; ; i++) {
        if (cwd[i] != '/' && cwd[i]) continue;
        char c = cwd[i]; cwd[i] = 0;
        for (int k = 0; k < 3; k++) {
            char *f = xasprintf("%s/%s", cwd, names[k]), *x = read_file(f, NULL);
            if (x && *x) sb_printf(&m, "Contents of %s (project instructions):\n\n%s\n\n", f, x);
            free(f); free(x);
        }
        cwd[i] = c;
        if (!c) break;
    }
    free(cwd);
    C.memory = m.p;
}
void config_load(void) {
    char buf[4096];
    C.cwd = xstrdup(getcwd(buf, sizeof buf) ? buf : ".");
    setenv("CLAUDE_PROJECT_DIR", C.cwd, 1);   // for hooks and commands
    C.home_dir = xasprintf("%s/.metalmoe", getenv("HOME"));
    C.base_url = env_or("ANTHROPIC_BASE_URL", "http://127.0.0.1:8090");
    for (size_t n = strlen(C.base_url); n && C.base_url[n - 1] == '/'; n--) C.base_url[n - 1] = 0;
    const char *k = getenv("ANTHROPIC_AUTH_TOKEN");
    if (!k || !*k) k = getenv("ANTHROPIC_API_KEY");
    if (!k || !*k) k = getenv("METALMOE_KEY");
    if (k && *k) C.key = xstrdup(k);
    else {
        char *kf = xasprintf("%s/.config/metalmoe/key", getenv("HOME"));
        C.key = read_file(kf, NULL); free(kf);
        if (C.key) C.key[strcspn(C.key, "\r\n")] = 0;
    }
    C.model = env_or("ANTHROPIC_MODEL", "local");
    C.ctx = atoi(getenv("CLAUDE_CODE_MAX_CONTEXT_TOKENS") ? getenv("CLAUDE_CODE_MAX_CONTEXT_TOKENS") : "131072");
    C.max_out = atoi(getenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS") ? getenv("CLAUDE_CODE_MAX_OUTPUT_TOKENS") : "32000");
    C.timeout_ms = atoi(getenv("API_TIMEOUT_MS") ? getenv("API_TIMEOUT_MS") : "1800000");
    if (C.ctx < 4096) C.ctx = 131072;
    if (C.max_out < 1024) C.max_out = 32000;
    C.settings = jobj();
    jv perm = jobj(); jset(&perm, "allow", jarr()); jset(&perm, "deny", jarr()); jset(&perm, "ask", jarr());
    jset(&C.settings, "permissions", perm); jset(&C.settings, "hooks", jobj()); jset(&C.settings, "mcpServers", jobj());
    char *p;
    merge_settings(p = xasprintf("%s/settings.json", C.home_dir)); free(p);
    merge_settings(p = xasprintf("%s/.metalmoe/settings.json", C.cwd)); free(p);
    merge_settings(p = xasprintf("%s/.metalmoe/settings.local.json", C.cwd)); free(p);
    int m = mode_from_name(jgets(jget(&C.settings, "permissions"), "defaultMode"));
    C.mode = m >= 0 ? m : MODE_BYPASS;   // agentic: tool calls run without asking; deny rules still apply
    load_memory();
    unsigned char r[8]; arc4random_buf(r, sizeof r);
    for (int i = 0; i < 8; i++) sprintf(C.session_id + 2 * i, "%02x", r[i]);
}

// ---------------------------------------------------------------- permissions
// A Bash command taken apart: every simple command in it, also inside $( ) ` ` <( ) ( ) { }, in the script of sh -c and eval, and
// in a here-document that a shell reads. Not seen: what variables and {a,b} expand to, script files, what other programs run.
typedef struct { char **p; int n; } strs;
typedef struct {
    strs raw, words;   // each command as written; its words, one blank apart, without quotes, redirections and comments (a blank, tab
                       // or newline inside a word: \1 \2 \3)
    strs all;          // the words, and the command behind VAR=value, env, nohup, then...; its program without the path; its
                       // subcommand without the options before it (git -C dir push)
    int unsafe;        // a substitution, or a redirection to a file
    const char *bad;   // refused already here
} parts;
static void push(strs *l, char *s) { l->p = realloc(l->p, (l->n + 1) * sizeof *l->p); if (!l->p || !s) abort(); l->p[l->n++] = s; }
static void parts_free(parts *p) {
    strs *l[] = { &p->raw, &p->words, &p->all };
    for (int k = 0; k < 3; k++) { for (int i = 0; i < l[k]->n; i++) free(l[k]->p[i]); free(l[k]->p); }
}
static const char BLANK[] = " \t\n";
static void mark(sb *w, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) { const char *b = memchr(BLANK, s[i], 3); char c = b ? (char)(1 + (b - BLANK)) : s[i]; sb_put(w, &c, 1); }
}
static char *unmark(const char *s, size_t n) {
    char *r = strndup(s, n); if (!r) abort();
    for (char *c = r; *c; c++) if (*c >= 1 && *c <= 3) *c = BLANK[*c - 1];
    return r;
}
static int re_match(const char *re, const char *s) {   // re: a literal, compiled once
    static struct { const char *re; regex_t r; } c[32]; static int n; int i = 0;
    while (i < n && c[i].re != re) i++;
    if (i == n) { if (n == 32 || regcomp(&c[n].r, re, REG_EXTENDED | REG_NOSUB)) abort(); c[n++].re = re; }
    return !regexec(&c[i].r, s, 0, NULL, 0);
}
static int is_shell(const char *w) { return re_match("^([^ ]*/)?(ba|z|da|k|fi)?sh( |$)", w); }
static int is_word(const char *w, size_t n, const char *is) { return strlen(is) == n && !strncmp(w, is, n); }
static const char *base_name(const char *w, size_t n) { const char *b = w; for (size_t i = 0; i < n; i++) if (w[i] == '/') b = w + i + 1; return b; }
// the command behind one VAR=value, keyword or wrapper with its options; NULL: none
static const char *unwrap(const char *w) {
    static const char *word[] = { "if", "then", "elif", "else", "while", "until", "do", "!", "{", NULL };
    static const char *wrap[][2] = {   // and the options that take the next word
        { "env", "uCPS" }, { "nohup", "" }, { "time", "" }, { "command", "vV" }, { "builtin", "" }, { "exec", "a" }, { "nice", "n" },
        { "xargs", "IJLnPRSsEad" }, { "timeout", "ks" }, { "caffeinate", "tw" }, { "stdbuf", "ioe" }, { NULL, NULL } };
    size_t n = strcspn(w, " ");
    if (!w[n]) return NULL;
    if (*w != '-' && memchr(w, '=', n)) return w + n + 1;
    for (int i = 0; word[i]; i++) if (is_word(w, n, word[i])) return w + n + 1;
    const char *b = base_name(w, n); size_t bn = w + n - b;
    if (is_word(b, bn, "find")) {   // -exec, -execdir, -ok, -okdir
        const char *e = strstr(w, " -exec"); if (!e) e = strstr(w, " -ok");
        return e && (e = strchr(e + 1, ' ')) ? e + 1 : NULL;
    }
    for (int i = 0; wrap[i][0]; i++) if (is_word(b, bn, wrap[i][0]))
        for (w += n; *w; w += n) {
            n = strcspn(++w, " ");
            if (*w == '-') { if (n == 2 && w[2] && strchr(wrap[i][1], w[1])) n += 1 + strcspn(w + 3, " "); }
            else if (strspn(w, "0123456789.smhd") < n || *w > '9') return w;   // not a duration or a count
        }
    return NULL;
}
static char *script_of(const char *w) {   // SCRIPT in sh -c SCRIPT, and eval's words; NULL: none
    if (!strncmp(w, "eval ", 5)) return unmark(w + 5, strlen(w + 5));
    int c = 0;
    for (const char *q = is_shell(w) ? strchr(w, ' ') : NULL; q; q = strchr(q, ' ')) {
        size_t n = strcspn(++q, " ");
        if (*q == '-') c |= q[1] != '-' && memchr(q, 'c', n);
        else if (c) return unmark(q, n);
    }
    return NULL;
}
static const char *split_cmd(const char *c, char close, int depth, parts *p);
// what a shell is given to run: only for the refusals, since a rule that allows the shell allows its script
static void split_script(const char *s, int depth, parts *p) {
    parts in = {0}; split_cmd(s, 0, depth + 1, &in);
    for (int i = 0; i < in.all.n; i++) push(&p->all, xstrdup(in.all.p[i]));
    if (in.bad) p->bad = in.bad;
    parts_free(&in);
}
// the simple command written in [b, e); piped: another one's output is its input
static void add_part(const char *b, const char *e, const char *w, int piped, int depth, parts *p) {
    while (strchr(BLANK, *b)) b++;
    while (strchr(BLANK, e[-1])) e--;
    push(&p->raw, strndup(b, e - b)); push(&p->words, xstrdup(w));
    for (; w; w = unwrap(w)) {
        size_t n = strcspn(w, " "); const char *base = base_name(w, n);
        char *t = xstrdup(base), *s = script_of(w); n -= base - w;
        for (size_t i = 0; i < n; i++) t[i] = tolower((unsigned char)t[i]);   // the file system ignores case
        push(&p->all, xstrdup(w)); push(&p->all, t);
        const char *q = t + n;
        for (int i = 0, was = 0; i < 8 && *q; i++, q += strcspn(q, " ")) {   // was: an option came before, this may be its value
            int opt = *++q == '-';
            if (!opt && i) push(&p->all, xasprintf("%.*s %s", (int)n, t, q));
            if (!opt && !was) break;
            was = opt;
        }
        if (s) { split_script(s, depth, p); free(s); }
        else if (piped && is_shell(w)) p->bad = "piping into a shell";
    }
}
// $( ) <( ) >( ) ` `: the commands inside, and the whole as part of a word
static const char *subst(const char *c, int depth, parts *p, sb *w) {
    const char *b = c;
    p->unsafe = 1;
    if (*c == '`') {
        sb t = {0}; sb_puts(&t, "");
        for (c++; *c && *c != '`'; c++) { if (*c == '\\' && c[1] && strchr("`\\$", c[1])) c++; sb_put(&t, c, 1); }
        split_cmd(t.p, 0, depth + 1, p); free(t.p); c += *c != 0;
    } else c = split_cmd(c + 2, ')', depth + 1, p);
    mark(w, b, c - b);
    return c;
}
// a double-quoted string or a here-document's text, up to end: only substitutions run
static const char *quoted(const char *c, char end, int depth, parts *p, sb *w) {
    while (*c && *c != end) {
        if (*c == '`' || (*c == '$' && c[1] == '(')) c = subst(c, depth, p, w);
        else if (*c == '\\' && c[1] && strchr("$`\"\\\n", c[1])) { if (c[1] != '\n') mark(w, c + 1, 1); c += 2; }
        else mark(w, c++, 1);
    }
    return c;
}
static const char *read_word(const char *c, int depth, parts *p, sb *w) {
    for (;;) {
        if (*c == '`' || ((*c == '$' || *c == '<' || *c == '>') && c[1] == '(')) c = subst(c, depth, p, w);
        else if (strchr(" \t\n;|&()<>", *c)) return c;   // or the end
        else if (*c == '\\') { if (c[1] && c[1] != '\n') mark(w, c + 1, 1); c += 1 + (c[1] != 0); }
        else if (*c == '"') { c = quoted(c + 1, '"', depth, p, w); c += *c != 0; }
        else if (*c == '$' && c[1] == '"') c++;
        else if (*c == '\'' || (*c == '$' && c[1] == '\'')) {
            int esc = *c == '$'; const char *e = c += 1 + esc;
            while (*e && *e != '\'') e += esc && *e == '\\' && e[1] ? 2 : 1;
            mark(w, c, e - c); c = e + (*e != 0);
        } else sb_put(w, c++, 1);
    }
}
typedef struct { char *end; int tabs, literal; } heredoc;   // its last line; <<-; no substitutions in it
static const char *read_heredoc(const char *c, const heredoc *h, int script, int depth, parts *p) {
    for (const char *l = c; *l; ) {
        const char *t = l + (h->tabs ? strspn(l, "\t") : 0); size_t n = strcspn(t, "\n");
        const char *next = t + n + (t[n] == '\n');
        if (is_word(t, n, h->end)) {
            char *s = strndup(c, l - c); sb none = {0};
            if (script) split_script(s, depth, p); else if (!h->literal) quoted(s, 0, depth, p, &none);
            free(s); free(none.p);
            return next;
        }
        l = next;
    }
    return c;   // without its last line it was none (1 << 2): commands
}
// the commands from c up to the unquoted close (0: the end); returns what follows it
static const char *split_cmd(const char *c, char close, int depth, parts *p) {
    const char *b = c; sb w = {0}; heredoc here[8]; int nh = 0, line = p->all.n, piped = 0;
    if (depth > 50) { p->bad = "too many commands inside each other"; return c + strlen(c); }
    for (;;) {
        const char *o = *c == '&' ? c + 1 : c + strspn(c, "0123456789");   // a redirection: 2>x, &>x
        if (*c == ' ' || *c == '\t') c++;
        else if (*c == '\\' && c[1] == '\n') c += 2;
        else if ((*o == '>' || (*o == '<' && *c != '&')) && o[1] != '(') {
            size_t n = strspn(o, "<>"); int out = memchr(o, '>', n) != NULL, doc = n == 2 && !out, fd = !doc && o[n] == '&';
            if (n == 3) { sb_puts(&w, " -c"); c = o + n; continue; }   // sh <<< SCRIPT is sh -c SCRIPT
            c = o + n + (fd || (doc && o[n] == '-') || (out && o[n] == '|')); c += strspn(c, " \t");
            sb t = {0}; sb_puts(&t, ""); const char *from = c; c = read_word(c, depth, p, &t);
            if (doc && nh == 8) p->bad = "too many here-documents";
            else if (doc) here[nh++] = (heredoc){ unmark(t.p, t.n), o[2] == '-', (size_t)(c - from) != t.n };   // quotes make it literal
            else if (out && strcmp(t.p, "/dev/null") && !(fd && t.n && strspn(t.p, "0123456789-") == t.n)) p->unsafe = 1;
            free(t.p);
        }
        else if (!strchr(";|&\n()#", *c)) { if (w.n) sb_puts(&w, " "); c = read_word(c, depth, p, &w); }
        else {   // the command ends
            char x = *c;
            if (w.n) add_part(b, c, w.p, piped, depth, p);
            if (w.n || !strchr("\n#", x)) piped = x == '|' && c[1] != '|';
            w.n = 0;
            if (!x || x == close) break;
            if (x == '#') c += strcspn(c, "\n");
            else if (x == '(') c = split_cmd(c + 1, ')', depth + 1, p);
            else c += 1 + (c[1] == x && (x == '|' || x == '&'));
            if (x == '\n') {
                int script = 0; for (; line < p->all.n; line++) script |= is_shell(p->all.p[line]);
                for (int i = 0; i < nh; i++) { c = read_heredoc(c, &here[i], script, depth, p); free(here[i].end); }
                nh = 0; line = p->all.n;
            }
            b = c;
        }
    }
    while (nh) free(here[--nh].end);
    free(w.p);
    return c + (*c != 0);
}
static int bash_spec_match(const char *spec, const char *cmd) {
    size_t n = strlen(spec);
    if (n >= 2 && !strcmp(spec + n - 2, ":*")) return !strncmp(cmd, spec, n - 2) && (!cmd[n - 2] || cmd[n - 2] == ' ');
    if (strchr(spec, '*')) return !fnmatch(spec, cmd, 0);
    return !strcmp(spec, cmd);
}
// w: a command's words. The second list: what makes these write a file or run a program; a word that a variable or { } gives may
// be such an option
static int read_only_cmd(const char *w) {
    return re_match("^((ls|pwd|cat|head|tail|wc|which|file|stat|du|df|date|uname|whoami|echo|true|rg|grep|tree|sort|uniq|cut|diff|basename|"
                    "dirname|realpath|type|find|git (status|diff|log|show|rev-parse|ls-files|blame))( |$)|"
                    "git branch( -([arv]|vv|-all|-list|-remotes|-show-current|-merged|-no-merged))*$)", w) &&
           !re_match("^(sort (.* )?(-[^- ]*o|--o|--c)|uniq (.* )?[^-]|tree (.* )?-[^- ]*[oR]|rg (.* )?--(pre|hos)|file (.* )?(-[^- ]*C|--c)|"
                     "find (.* )?-(exec|ok|delete|fprint|fls)|git (.* )?--(ou|ext)|(sort|uniq|tree|rg|file|find|git) (.* )?(\\$|-*\\{))", w);
}
static const char *input_path(const char *tool, const jv *in) {
    if (!strcmp(tool, "Read") || !strcmp(tool, "Edit") || !strcmp(tool, "Write")) return jgets(in, "file_path");
    if (!strcmp(tool, "Glob") || !strcmp(tool, "Grep")) { const char *p = jgets(in, "path"); return p ? p : "."; }
    return NULL;
}
static int is_edit_tool(const char *t) { return !strcmp(t, "Edit") || !strcmp(t, "Write"); }
// one rule against one use; Bash: against one part of the command
static int rule_match(const char *rule, const char *tool, const jv *in, const char *part) {
    const char *par = strchr(rule, '(');
    size_t rn = par ? (size_t)(par - rule) : strlen(rule);
    char rt[128]; if (rn >= sizeof rt) return 0;
    memcpy(rt, rule, rn); rt[rn] = 0;
    if (!strncmp(rt, "mcp__", 5)) {
        if (!strchr(rt + 5, '_') || !strstr(rt + 5, "__")) return !strncmp(tool, rt, rn) && !strncmp(tool + rn, "__", 2);   // a whole server
        return !fnmatch(rt, tool, 0);
    }
    int same = !strcmp(rt, tool) || (!strcmp(rt, "Edit") && is_edit_tool(tool)) || (!strcmp(rt, "Read") && (!strcmp(tool, "Glob") || !strcmp(tool, "Grep")));
    if (!same) return 0;
    if (!par || !strcmp(par, "(*)")) return 1;
    char spec[1024]; size_t sn = strlen(par + 1);
    if (!sn || par[sn] != ')' || sn > sizeof spec) return 0;
    memcpy(spec, par + 1, sn - 1); spec[sn - 1] = 0;
    if (!strcmp(tool, "Bash")) return part && bash_spec_match(spec, part);
    if (!strcmp(tool, "WebFetch")) {
        const char *u = jgets(in, "url");
        if (!u || strncmp(spec, "domain:", 7)) return 0;
        char *h = url_host(u); const char *d = spec + 7; size_t hn = strlen(h), dn = strlen(d);
        int ok = !fnmatch(d, h, FNM_CASEFOLD) || (hn > dn && !strcasecmp(h + hn - dn, d) && h[hn - dn - 1] == '.');
        free(h); return ok;
    }
    const char *p = input_path(tool, in);
    if (!p) return 0;
    char *ap = abs_path(p), *rp = resolve(ap), *pat = spec[0] == '/' && spec[1] == '/' ? xstrdup(spec + 1) : abs_path(spec);
    int ok = !fnmatch(pat, ap, 0) || under(ap, pat) || !fnmatch(pat, rp, 0) || under(rp, pat);   // also through a symlink or in another case; "**" and "*" both cross directories here
    free(ap); free(rp); free(pat);
    return ok;
}
static int list_match(const char *key, const char *tool, const jv *in, const char *part) {
    jv *l = jget(jget(&C.settings, "permissions"), key);
    for (int i = 0; l && l->t == J_ARR && i < l->n; i++) if (l->a[i].t == J_STR && rule_match(l->a[i].s, tool, in, part)) return 1;
    return 0;
}
// commands refused in every mode, before any rule: what the sandbox (writes only in the working directory) does not
// stop. The program's name, and patterns on the words.
static const char *BANNED[] = { "sudo", "su", "doas", "mkfs", "fdisk", "diskutil", "newfs_apfs", "newfs_hfs", "shutdown",
    "reboot", "halt", "csrutil", "nvram", "launchctl", "crontab", "osascript", "security", "kextload", "kextunload",
    "dscl", "passwd", "chsh", "pmset", "spctl", "systemsetup", "killall", "pkill", "tccutil", "defaults", NULL };
static const char *PATTERNS[][2] = {
    { "^rm (.* )?(/|/?\\*|(~|\\$HOME|\\$\\{HOME\\}|\\.\\.?)(/\\*?)?)( |$)", "rm of /, ~, ., .. or *" },
    { "^git (.* )?push (.* )?(--(force|mi|de|pru)[^ ]*|-[a-zA-Z]*[fd]|[+:][^ ]+)( |$)", "git push --force/--delete" },
    { "^git (.* )?reset (.* )?--ha", "git reset --hard" },
    { "^git (.* )?clean (.* )?(--f|-[a-zA-Z]*f)", "git clean -f" },
    { "^kill (-[^ ]+ )*-1( |$)", "kill -1 (every process)" },
    { "^dd (.* )?of=/dev/", "dd to a device" },
    { "^(ba|z|da|k|fi)?sh <\\(", "running a downloaded script" },
    { NULL, NULL } };
static const char *dangerous(const char *cmd, const parts *p) {
    if (p->bad) return p->bad;
    if (re_match(":[[:space:]]*\\(\\)[[:space:]]*\\{", cmd)) return "fork bomb";
    if (re_match(">[[:space:]]*/dev/(r?disk|sd)", cmd)) return "writing to a disk device";
    for (int i = 0; i < p->all.n; i++) {
        const char *s = p->all.p[i]; size_t n = strcspn(s, " ");
        for (int k = 0; BANNED[k]; k++) if (is_word(s, n, BANNED[k])) return BANNED[k];
        if (!strncmp(s, "mkfs.", 5)) return "mkfs";
        for (int k = 0; PATTERNS[k][0]; k++) if (re_match(PATTERNS[k][0], s)) return PATTERNS[k][1];
    }
    return NULL;
}
// "allow" by a rule for this very command, or for all of Bash
static int allow_exact(const char *cmd) {
    jv *l = jget(jget(&C.settings, "permissions"), "allow"); char *r = xasprintf("Bash(%s)", cmd); int ok = 0;
    for (int i = 0; l && l->t == J_ARR && i < l->n; i++) { const char *s = l->a[i].t == J_STR ? l->a[i].s : ""; ok |= !strcmp(s, r) || !strcmp(s, "Bash") || !strcmp(s, "Bash(*)"); }
    free(r); return ok;
}
// one simple command that neither substitutes nor redirects to a file: a rule for its first words covers it
int bash_simple(const char *cmd) {
    parts p = {0}; split_cmd(cmd, 0, 0, &p); int ok = p.raw.n == 1 && !p.unsafe; parts_free(&p); return ok;
}

int perm_check(const char *tool, const jv *in, char *why, size_t nwhy) {
    why[0] = 0;
    if (!strcmp(tool, "Bash")) {
        const char *cmd = jgets(in, "command"); if (!cmd) cmd = "";
        parts p = {0}; split_cmd(cmd, 0, 0, &p);
        const char *bad = dangerous(cmd, &p);
        if (bad) { parts_free(&p); snprintf(why, nwhy, "blocked as harmful (%s). Find another way or ask the user to run it", bad); return PERM_DENY; }
        int deny = list_match("deny", tool, in, cmd), ask = list_match("ask", tool, in, cmd), allow = p.raw.n > 0, ro = allow && !p.unsafe;
        for (int i = 0; i < p.raw.n + p.all.n; i++) {
            const char *s = i < p.raw.n ? p.raw.p[i] : p.all.p[i - p.raw.n];
            deny |= list_match("deny", tool, in, s); ask |= list_match("ask", tool, in, s);
        }
        for (int i = 0; i < p.raw.n; i++) allow &= list_match("allow", tool, in, p.raw.p[i]), ro &= read_only_cmd(p.words.p[i]);
        if (!allow || p.unsafe) allow = allow_exact(cmd);   // a rule for the first words does not know what else runs or is written
        parts_free(&p);
        if (deny) { snprintf(why, nwhy, "denied by a permission rule"); return PERM_DENY; }
        if (ask) return PERM_ASK;
        if (allow || C.mode == MODE_BYPASS || ro) return PERM_ALLOW;
        if (C.mode == MODE_PLAN) { snprintf(why, nwhy, "plan mode: only read-only commands run; present the plan with ExitPlanMode"); return PERM_DENY; }
        return PERM_ASK;
    }
    const char *p = input_path(tool, in);
    if (p) {   // files: only inside the working directory, in every mode
        char *a = abs_path(p); int inside = path_inside_workdirs(a) || (!strcmp(tool, "Read") && path_shown(a));
        if (!inside) snprintf(why, nwhy, "%s is outside the working directory %s: the agent works only inside it", a, C.cwd);
        else if (is_edit_tool(tool)) {   // see sandbox_profile; the commands, agents and AGENTS.md in .metalmoe are only text
            char *r = resolve(a); size_t n = strlen(r);
            if ((strcasestr(r, "/.metalmoe/") && strcasecmp(r + n - 3, ".md")) || strcasestr(r, "/.git/hooks/")) {
                inside = 0; snprintf(why, nwhy, "%s can run programs outside the sandbox: only the user changes it", a);
            }
            free(r);
        }
        free(a);
        if (!inside) return PERM_DENY;
    }
    if (list_match("deny", tool, in, NULL)) { snprintf(why, nwhy, "denied by a permission rule"); return PERM_DENY; }
    if (is_edit_tool(tool) && C.mode == MODE_PLAN) { snprintf(why, nwhy, "plan mode: files are not changed; present the plan with ExitPlanMode"); return PERM_DENY; }
    if (list_match("ask", tool, in, NULL)) return PERM_ASK;
    if (list_match("allow", tool, in, NULL) || C.mode == MODE_BYPASS) return PERM_ALLOW;
    if (!strcmp(tool, "Read") || !strcmp(tool, "Glob") || !strcmp(tool, "Grep")) return PERM_ALLOW;
    if (is_edit_tool(tool)) return C.mode == MODE_ACCEPT_EDITS ? PERM_ALLOW : PERM_ASK;
    if (!strcmp(tool, "TodoWrite") || !strcmp(tool, "Task") || !strcmp(tool, "BashOutput") || !strcmp(tool, "KillShell")) return PERM_ALLOW;
    return PERM_ASK;   // WebFetch, MCP tools, ExitPlanMode (its own dialog)
}
// adds value to the list section.key (section NULL: top level) of .metalmoe/settings.local.json, once
void local_settings_add(const char *section, const char *key, const char *value) {
    char *path = xasprintf("%s/.metalmoe/settings.local.json", C.cwd), *t = read_file(path, NULL);
    jv *s = t ? jparse_str(t) : NULL;
    if (t && !s) { tui_notice("%s is not valid JSON: not changed", path); free(t); free(path); return; }   // not ours to overwrite
    free(t);
    if (!s) { s = calloc(1, sizeof *s); *s = jobj(); }
    jv *o = s;
    if (section) { if (!jget(s, section)) jset(s, section, jobj()); o = jget(s, section); }
    if (o->t == J_OBJ) {
        if (!jget(o, key)) jset(o, key, jarr());
        jv *a = jget(o, key); int dup = 0;
        for (int i = 0; a->t == J_ARR && i < a->n; i++) dup |= a->a[i].t == J_STR && !strcmp(a->a[i].s, value);
        if (a->t == J_ARR && !dup) jappend(a, jstrv(value));
        char *d = jdump(s); write_file(path, d, strlen(d)); free(d);
    }
    jfree_p(s); free(path);
}
void perm_add_allow(const char *rule) {
    jappend(jget(jget(&C.settings, "permissions"), "allow"), jstrv(rule));
    local_settings_add("permissions", "allow", rule);
}

// ---------------------------------------------------------------- hooks
void hook_out_free(hook_out *h) { free(h->reason); free(h->context); free(h->decision); memset(h, 0, sizeof *h); }
static void cat_str(char **dst, const char *s) {
    if (!s || !*s) return;
    char *n = *dst ? xasprintf("%s\n%s", *dst, s) : xstrdup(s);
    free(*dst); *dst = n;
}
static int matcher_ok(const char *m, const char *subject) {
    if (!m || !*m || !strcmp(m, "*") || !subject) return 1;
    char *pat = xasprintf("^(%s)$", m); regex_t re; int ok = 0;
    if (!regcomp(&re, pat, REG_EXTENDED | REG_NOSUB)) { ok = !regexec(&re, subject, 0, NULL, 0); regfree(&re); }
    free(pat); return ok;
}
hook_out hooks_run(const char *event, const char *subject, jv *input) {
    hook_out h = {0};
    jv *groups = jget(jget(&C.settings, "hooks"), event);
    if (!groups || groups->t != J_ARR || !groups->n) return h;
    jset(input, "session_id", jstrv(C.session_id));
    jset(input, "cwd", jstrv(C.cwd));
    jset(input, "hook_event_name", jstrv(event));
    jset(input, "permission_mode", jstrv(mode_name(C.mode)));
    char *data = jdump(input);
    for (int g = 0; g < groups->n; g++) {
        if (!matcher_ok(jgets(&groups->a[g], "matcher"), subject)) continue;
        jv *hs = jget(&groups->a[g], "hooks");
        for (int i = 0; hs && hs->t == J_ARR && i < hs->n; i++) {
            const char *cmd = jgets(&hs->a[i], "command");
            if (!cmd) continue;
            int to = jgeti(&hs->a[i], "timeout", 60);
            char *argv[] = { "/bin/sh", "-c", (char *)cmd, NULL };
            proc_res r;
            if (proc_run(argv, C.cwd, data, to * 1000, 0, 0, &r)) continue;
            if (r.status == 2) { h.block = 1; cat_str(&h.reason, r.err.p); }
            else if (r.status == 0 && r.out.n) {
                jv *o = r.out.p[0] == '{' ? jparse_str(r.out.p) : NULL;
                if (o && o->t == J_OBJ) {
                    if (jget(o, "continue") && !jgetb(o, "continue", 1)) { h.stop = 1; cat_str(&h.reason, jgets(o, "stopReason")); }
                    const char *d = jgets(o, "decision");
                    if (d && !strcmp(d, "block")) { h.block = 1; cat_str(&h.reason, jgets(o, "reason")); }
                    jv *hso = jget(o, "hookSpecificOutput");
                    const char *pd = jgets(hso, "permissionDecision");
                    if (pd) { free(h.decision); h.decision = xstrdup(pd); cat_str(&h.reason, jgets(hso, "permissionDecisionReason")); }
                    cat_str(&h.context, jgets(hso, "additionalContext"));
                } else if (!strcmp(event, "UserPromptSubmit") || !strcmp(event, "SessionStart")) cat_str(&h.context, r.out.p);
                jfree_p(o);
            } else if (r.status) tui_notice("%s hook failed (exit %d)%s%s", event, r.status, r.err.n ? ": " : "", r.err.p);
            proc_res_free(&r);
        }
    }
    free(data);
    return h;
}

// ---------------------------------------------------------------- sessions
static char *session_dir(void) {
    char *c = xstrdup(C.cwd);
    for (char *p = c; *p; p++) if (*p == '/' || *p == '.') *p = '-';
    char *d = xasprintf("%s/sessions/%s", C.home_dir, c); free(c); return d;
}
static void first_prompt(const jv *msgs, char *out, size_t n) {
    out[0] = 0;
    for (int i = 0; msgs && i < msgs->n; i++) {
        const jv *m = &msgs->a[i]; const char *role = jgets(m, "role");
        if (!role || strcmp(role, "user")) continue;
        jv *c = jget(m, "content"); const char *t = NULL;
        if (c && c->t == J_STR) t = c->s;
        for (int k = 0; c && c->t == J_ARR && k < c->n && !t; k++) {
            const char *ty = jgets(&c->a[k], "type");
            if (ty && !strcmp(ty, "text")) t = jgets(&c->a[k], "text");
        }
        if (t && *t && strncmp(t, "<system", 7)) {
            size_t k = 0;
            for (; *t && k + 4 < n; t++) out[k++] = *t == '\n' ? ' ' : *t;
            while (k && (out[k - 1] & 0xC0) == 0x80) k--;   // whole characters
            if (k && (unsigned char)out[k - 1] >= 0xC0) k--;
            out[k] = 0; return;
        }
    }
}
void session_save(const jv *msgs, const jv *todos) {
    if (!msgs->n) return;
    char *d = session_dir(); mkdirs(d);
    chmod(C.home_dir, 0700);   // what the model read is in there
    char *path = xasprintf("%s/%s.json", d, C.session_id);
    char title[120]; first_prompt(msgs, title, sizeof title);
    jv s = jobj();
    jset(&s, "id", jstrv(C.session_id)); jset(&s, "cwd", jstrv(C.cwd)); jset(&s, "title", jstrv(title));
    jset(&s, "updated", jnumv((double)time(NULL)));
    jset(&s, "messages", jcopy(msgs)); jset(&s, "todos", jcopy(todos));
    char *t = jdump(&s);
    if (write_file(path, t, strlen(t))) tui_notice("The session was not saved: %s", strerror(errno));
    free(t); jfree(&s); free(path); free(d);
}
static int newer(const void *a, const void *b) { double x = ((const session_info *)a)->mtime, y = ((const session_info *)b)->mtime; return (x < y) - (x > y); }
int session_list(session_info **out) {
    *out = NULL;
    char *d = session_dir(); DIR *dir = opendir(d); int n = 0, k = 0;
    if (!dir) { free(d); return 0; }
    for (struct dirent *e; (e = readdir(dir));) {
        size_t l = strlen(e->d_name); struct stat st;
        if (l < 6 || strcmp(e->d_name + l - 5, ".json") || l - 5 >= sizeof (*out)->id) continue;
        *out = realloc(*out, (n + 1) * sizeof **out); if (!*out) abort();
        session_info *si = &(*out)[n++]; memset(si, 0, sizeof *si);
        memcpy(si->id, e->d_name, l - 5);
        if (!fstatat(dirfd(dir), e->d_name, &st, 0)) si->mtime = st.st_mtimespec.tv_sec + st.st_mtimespec.tv_nsec * 1e-9;
    }
    closedir(dir);
    if (n) qsort(*out, n, sizeof **out, newer);
    for (int i = 0; i < n && k < 10; i++) {   // the newest: /resume offers 9 and leaves out the one in use
        session_info si = (*out)[i];
        char *p = xasprintf("%s/%s.json", d, si.id), *t = read_file(p, NULL); free(p);
        jv *s = t ? jparse_str(t) : NULL; free(t);
        const char *cwd = jgets(s, "cwd"), *title = jgets(s, "title"); jv *m = jget(s, "messages");
        if (s && (!cwd || !strcmp(cwd, C.cwd))) {   // my.app and my-app share a folder
            snprintf(si.title, sizeof si.title, "%s", title ? title : ""); si.nmsg = m ? m->n : 0;
            (*out)[k++] = si;
        }
        jfree_p(s);
    }
    free(d);
    return k;
}
int session_load(const char *id, jv *msgs, jv *todos) {
    session_info *l = NULL; char want[40];
    if (!id) {
        int n = session_list(&l);
        if (!n) { free(l); return -1; }
        snprintf(want, sizeof want, "%s", l[0].id); free(l); id = want;
    }
    char *d = session_dir(), *p = xasprintf("%s/%s.json", d, id), *t = read_file(p, NULL);
    free(d); free(p);
    jv *s = t ? jparse_str(t) : NULL; free(t);
    jv *m = jget(s, "messages");
    if (!m || m->t != J_ARR) { jfree_p(s); return -1; }
    jfree(msgs); *msgs = jcopy(m);
    jv *td = jget(s, "todos");
    jfree(todos); *todos = td && td->t == J_ARR ? jcopy(td) : jarr();
    snprintf(C.session_id, sizeof C.session_id, "%s", id);
    jfree_p(s);
    return 0;
}

// ---------------------------------------------------------------- custom commands and agents
void md_defs_free(md_def *d, int n) {
    for (int i = 0; i < n; i++) { free(d[i].name); free(d[i].description); free(d[i].body); free(d[i].tools); }
    free(d);
}
static char *front_value(const char *fm, size_t n, const char *key) {
    size_t kl = strlen(key);
    for (const char *l = fm; l < fm + n; ) {
        const char *e = memchr(l, '\n', fm + n - l); if (!e) e = fm + n;
        if ((size_t)(e - l) > kl && !strncmp(l, key, kl) && l[kl] == ':') {
            const char *v = l + kl + 1; while (v < e && *v == ' ') v++;
            size_t vn = e - v; while (vn && (v[vn - 1] == ' ' || v[vn - 1] == '\r')) vn--;
            if (vn >= 2 && (*v == '"' || *v == '\'') && v[vn - 1] == *v) v++, vn -= 2;
            return strndup(v, vn);
        }
        l = e + 1;
    }
    return NULL;
}
int md_defs(const char *sub, md_def **out) {
    *out = NULL; int n = 0;
    char *dirs[2] = { xasprintf("%s/.metalmoe/%s", C.cwd, sub), xasprintf("%s/%s", C.home_dir, sub) };
    for (int k = 0; k < 2; k++) {
        DIR *d = opendir(dirs[k]);
        for (struct dirent *e; d && (e = readdir(d));) {
            size_t l = strlen(e->d_name);
            if (l < 4 || strcmp(e->d_name + l - 3, ".md")) continue;
            char *p = xasprintf("%s/%s", dirs[k], e->d_name), *t = read_file(p, NULL); free(p);
            if (!t) continue;
            md_def x = { .name = strndup(e->d_name, l - 3) };
            char *body = t;
            if (!strncmp(t, "---\n", 4)) {
                char *end = strstr(t + 4, "\n---");
                if (end) {
                    char *nm = front_value(t + 4, end - t - 4, "name");
                    if (nm) { free(x.name); x.name = nm; }
                    x.description = front_value(t + 4, end - t - 4, "description");
                    x.tools = front_value(t + 4, end - t - 4, "tools");
                    body = end + 4; if (*body == '\n') body++;
                }
            }
            x.body = xstrdup(body); free(t);
            int dup = 0;
            for (int i = 0; i < n; i++) dup |= !strcmp((*out)[i].name, x.name);
            if (dup) { free(x.name); free(x.description); free(x.body); free(x.tools); continue; }
            *out = realloc(*out, (n + 1) * sizeof **out); (*out)[n++] = x;
        }
        if (d) closedir(d);
        free(dirs[k]);
    }
    return n;
}
