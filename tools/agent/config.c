// Utilities, settings, permission rules, hooks, sessions, memory files, custom commands and agents, processes.
#include "agent.h"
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
int write_file(const char *path, const char *s, size_t n) {
    char *d = xstrdup(path), *sl = strrchr(d, '/');
    if (sl && sl != d) { *sl = 0; mkdirs(d); }
    free(d);
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    int ok = fwrite(s, 1, n, f) == n;
    return fclose(f) == 0 && ok ? 0 : -1;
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
    if (stdin_data) {   // small inputs (hook JSON): write before reading
        signal(SIGPIPE, SIG_IGN);
        size_t n = strlen(stdin_data), off = 0;
        while (off < n) { ssize_t k = write(pin[1], stdin_data + off, n - off); if (k <= 0) break; off += k; }
    }
    close(pin[1]);
    struct pollfd fds[3] = { { pout[0], POLLIN, 0 }, { perr[0], POLLIN, 0 }, { want_fd3 ? p3[0] : -1, POLLIN, 0 } };
    sb *dst[3] = { &r->out, &r->err, &r->fd3 };
    int open_n = want_fd3 ? 3 : 2, status = 0, done = 0;
    double t0 = now_ms(), kill_at = 0;
    while (open_n > 0 || !done) {
        int k = poll(fds, 3, 100);
        for (int i = 0; k > 0 && i < 3; i++) if (fds[i].fd >= 0 && fds[i].revents) {
            char t[65536]; ssize_t m = read(fds[i].fd, t, sizeof t);
            if (m > 0) { if (dst[i]->n < (8u << 20)) sb_put(dst[i], t, m); }
            else { close(fds[i].fd); fds[i].fd = -1; open_n--; }
        }
        if (!done && waitpid(pid, &status, WNOHANG) == pid) done = 1;
        if (done && open_n > 0) {   // the child exited; a background grandchild may keep the pipes open
            int k2 = poll(fds, 3, 200);
            if (k2 <= 0) { for (int i = 0; i < 3; i++) if (fds[i].fd >= 0) { close(fds[i].fd); fds[i].fd = -1; } open_n = 0; }
            else continue;
        }
        if (tui_active) tui_pump();
        if (!done && !kill_at && (g_interrupt || (timeout_ms && now_ms() - t0 > timeout_ms))) {
            if (g_interrupt) r->interrupted = 1; else r->timed_out = 1;
            kill(-pid, SIGTERM); kill_at = now_ms() + 2000;
        }
        if (kill_at && !done && now_ms() > kill_at) { kill(-pid, SIGKILL); kill_at = now_ms() + 1e9; }
    }
    for (int i = 0; i < 3; i++) if (fds[i].fd >= 0) close(fds[i].fd);
    r->status = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + (WIFSIGNALED(status) ? WTERMSIG(status) : 0);
    for (int i = 0; i < 3; i++) if (!dst[i]->p) sb_put(dst[i], "", 0);
    return 0;
}

// ---------------------------------------------------------------- sandbox
// The Bash tool runs under sandbox-exec: writes only in the working directory and $TMPDIR (and /dev/null, the
// terminal), no reads of keys and credentials; everything else (reading the system, the network) as usual.
static void sbpl_str(sb *o, const char *s) {
    sb_puts(o, "\"");
    for (; *s; s++) { if (*s == '"' || *s == '\\') sb_puts(o, "\\"); sb_put(o, s, 1); }
    sb_puts(o, "\"");
}
char *sandbox_profile(void) {
    static char *prof;
    if (prof) return prof;
    sb o = {0}; char tmp[4096];
    const char *t = getenv("TMPDIR");
    sb_puts(&o, "(version 1)(allow default)(deny file-write*)(allow file-write* (subpath ");
    sbpl_str(&o, C.cwd); sb_puts(&o, ")");
    if (t && realpath(t, tmp)) { sb_puts(&o, " (subpath "); sbpl_str(&o, tmp); sb_puts(&o, ")"); }
    sb_puts(&o, " (literal \"/dev/null\") (literal \"/dev/zero\") (literal \"/dev/dtracehelper\") (regex #\"^/dev/(tty|fd/|ttys)\"))");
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
    if (!s || s->t != J_OBJ) { fprintf(stderr, "%s: invalid JSON, ignored\n", path); jfree_p(s); return; }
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
// the shell command split at ; && || | & and newlines outside quotes; "unsafe": $( ` or a redirection to a file
typedef struct { char *s[64]; int n, unsafe; } parts;
static void split_cmd(const char *cmd, parts *p) {
    memset(p, 0, sizeof *p);
    sb cur = {0}; char q = 0;
    for (const char *c = cmd; ; c++) {
        int end = !*c;
        if (!end && q) { if (*c == q) q = 0; else if (*c == '\\' && q == '"' && c[1]) sb_put(&cur, c++, 1); sb_put(&cur, c, 1); continue; }
        if (!end && (*c == '\'' || *c == '"')) { q = *c; sb_put(&cur, c, 1); continue; }
        if (!end && (*c == '`' || (*c == '$' && c[1] == '('))) p->unsafe = 1;
        if (!end && *c == '>') {
            // 2>&1, >/dev/null and 2>/dev/null write nothing
            if (!(c[1] == '&') && strncmp(c + 1, "/dev/null", 9) && strncmp(c + 1, " /dev/null", 10)) p->unsafe = 1;
        }
        int sep = end || *c == ';' || *c == '\n' || *c == '|' || (*c == '&' && c[1] == '&') ||
                  (*c == '&' && (c == cmd || c[-1] != '>') && c[1] != '>');
        if (!sep) { sb_put(&cur, c, 1); continue; }
        if (cur.p) {   // trimmed
            char *s = cur.p; while (*s == ' ' || *s == '\t') s++;
            size_t n = strlen(s); while (n && (s[n - 1] == ' ' || s[n - 1] == '\t')) s[--n] = 0;
            if (*s && p->n < 64) p->s[p->n++] = xstrdup(s);
            free(cur.p); memset(&cur, 0, sizeof cur);
        }
        if (end) break;
        if ((*c == '&' || *c == '|') && c[1] == *c) c++;
    }
}
static void parts_free(parts *p) { for (int i = 0; i < p->n; i++) free(p->s[i]); }
static int bash_spec_match(const char *spec, const char *cmd) {
    size_t n = strlen(spec);
    if (n >= 2 && !strcmp(spec + n - 2, ":*")) return !strncmp(cmd, spec, n - 2) && (!cmd[n - 2] || cmd[n - 2] == ' ');
    if (strchr(spec, '*')) return !fnmatch(spec, cmd, 0);
    return !strcmp(spec, cmd);
}
static int read_only_cmd(const char *c) {
    static const char *ok[] = { "ls", "pwd", "cat", "head", "tail", "wc", "which", "file", "stat", "du", "df", "date",
        "uname", "whoami", "echo", "true", "rg", "grep", "tree", "sort", "uniq", "cut", "diff", "basename", "dirname",
        "realpath", "type", NULL };
    static const char *git_ok[] = { "status", "diff", "log", "show", "rev-parse", "ls-files", "blame", "branch", NULL };
    char w[64] = {0}; sscanf(c, "%63s", w);
    if (!strcmp(w, "find")) return !strstr(c, "-exec") && !strstr(c, "-delete") && !strstr(c, "-ok") && !strstr(c, "-fprint");
    if (!strcmp(w, "git")) {
        char sub[64] = {0}; sscanf(c, "git %63s", sub);
        for (int i = 0; git_ok[i]; i++) if (!strcmp(sub, git_ok[i]))
            return strcmp(sub, "branch") || (!strstr(c, " -d") && !strstr(c, " -D") && !strstr(c, " -m"));
        return 0;
    }
    for (int i = 0; ok[i]; i++) if (!strcmp(w, ok[i])) return 1;
    return 0;
}
static const char *input_path(const char *tool, const jv *in) {
    if (!strcmp(tool, "Read") || !strcmp(tool, "Edit") || !strcmp(tool, "Write")) return jgets(in, "file_path");
    if (!strcmp(tool, "Glob") || !strcmp(tool, "Grep")) { const char *p = jgets(in, "path"); return p ? p : "."; }
    return NULL;
}
static int is_edit_tool(const char *t) { return !strcmp(t, "Edit") || !strcmp(t, "Write"); }
static char *url_host(const char *url) {
    const char *s = strstr(url, "://"); s = s ? s + 3 : url;
    size_t n = strcspn(s, "/:?#");
    const char *at = memchr(s, '@', n); if (at) { n -= at + 1 - s; s = at + 1; n = strcspn(s, "/:?#"); }
    char *h = strndup(s, n); for (char *c = h; *c; c++) if (*c >= 'A' && *c <= 'Z') *c += 32;
    return h;
}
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
    if (!par) return 1;
    char spec[1024]; size_t sn = strlen(par + 1);
    if (!sn || par[sn] != ')' || sn > sizeof spec) return 0;
    memcpy(spec, par + 1, sn - 1); spec[sn - 1] = 0;
    if (!strcmp(tool, "Bash")) return part && bash_spec_match(spec, part);
    if (!strcmp(tool, "WebFetch")) {
        const char *u = jgets(in, "url");
        if (!u || strncmp(spec, "domain:", 7)) return 0;
        char *h = url_host(u); const char *d = spec + 7; size_t hn = strlen(h), dn = strlen(d);
        int ok = !strcmp(h, d) || (hn > dn && !strcmp(h + hn - dn, d) && h[hn - dn - 1] == '.');
        free(h); return ok;
    }
    const char *p = input_path(tool, in);
    if (!p) return 0;
    char *ap = abs_path(p), *pat = spec[0] == '/' && spec[1] == '/' ? xstrdup(spec + 1) : abs_path(spec);
    int ok = !fnmatch(pat, ap, 0) || under(ap, pat);   // "**" and "*" both cross directories here
    free(ap); free(pat);
    return ok;
}
static int list_match(const char *key, const char *tool, const jv *in, const char *part) {
    jv *l = jget(jget(&C.settings, "permissions"), key);
    for (int i = 0; l && l->t == J_ARR && i < l->n; i++) if (l->a[i].t == J_STR && rule_match(l->a[i].s, tool, in, part)) return 1;
    return 0;
}
// commands refused in every mode, before any rule: what the sandbox (writes only in the working directory) does not
// stop. The first word of each part, after VAR=value and wrappers, and patterns.
static const char *BANNED[] = { "sudo", "su", "doas", "mkfs", "fdisk", "diskutil", "newfs_apfs", "newfs_hfs", "shutdown",
    "reboot", "halt", "csrutil", "nvram", "launchctl", "crontab", "osascript", "security", "kextload", "kextunload",
    "dscl", "passwd", "chsh", "pmset", "spctl", "systemsetup", "killall", "pkill", "tccutil", "defaults", NULL };
static const char *PATTERNS[][2] = {
    { "^rm[[:space:]]+(-[^[:space:]]+[[:space:]]+)*(/|~|~/|\\$HOME/?|\\.|\\./|\\.\\.|\\.\\./|\\*|\\./\\*|/\\*)([[:space:]]|$)", "rm of /, ~, ., .. or *" },
    { "^git[[:space:]](.*[[:space:]])?push([[:space:]].*)?[[:space:]](--force[^[:space:]]*|--mirror|--delete|-[a-zA-Z]*[fd])([[:space:]]|$)", "git push --force/--delete" },
    { "^git[[:space:]](.*[[:space:]])?reset[[:space:]](.*[[:space:]])?--hard", "git reset --hard" },
    { "^git[[:space:]](.*[[:space:]])?clean[[:space:]](.*[[:space:]])?-[a-zA-Z]*f", "git clean -f" },
    { "^kill[[:space:]]+(-[^[:space:]]+[[:space:]]+)*-1([[:space:]]|$)", "kill -1 (every process)" },
    { "^dd[[:space:]].*of=/dev/", "dd to a device" },
    { "^(ba|z|da|k|fi)?sh[[:space:]]+<\\(", "running a downloaded script" },
    { NULL, NULL } };
static const char *WHOLE[][2] = {
    { "\\|[[:space:]]*(env[[:space:]]+)?(/[^[:space:]]*/)?(ba|z|da|k|fi)?sh([[:space:]]|$)", "piping into a shell" },
    { ":[[:space:]]*\\(\\)[[:space:]]*\\{", "fork bomb" },
    { ">[[:space:]]*/dev/(r?disk|sd)", "writing to a disk device" },
    { NULL, NULL } };
static int re_match(const char *re, const char *s) {
    regex_t r; int m = 0;
    if (!regcomp(&r, re, REG_EXTENDED | REG_NOSUB)) { m = !regexec(&r, s, 0, NULL, 0); regfree(&r); }
    return m;
}
static const char *dangerous(const char *cmd, const parts *p) {
    for (int i = 0; WHOLE[i][0]; i++) if (re_match(WHOLE[i][0], cmd)) return WHOLE[i][1];
    for (int i = 0; i < p->n; i++) {
        const char *s = p->s[i];
        for (;;) {   // VAR=value, wrappers and their simple options
            while (*s == ' ' || *s == '\t' || *s == '(' || *s == '{' || *s == '!') s++;
            size_t n = strcspn(s, " \t");
            int assign = memchr(s, '=', n) != NULL && s[0] != '-';
            int wrap = (n == 3 && !strncmp(s, "env", 3)) || (n == 5 && !strncmp(s, "nohup", 5)) || (n == 4 && !strncmp(s, "time", 4)) ||
                       (n == 7 && !strncmp(s, "command", 7)) || (n == 4 && !strncmp(s, "exec", 4)) || (n == 4 && !strncmp(s, "nice", 4)) ||
                       (n == 5 && !strncmp(s, "xargs", 5)) || (n == 7 && !strncmp(s, "timeout", 7)) || (n && s[0] == '-' && s != p->s[i]) ||
                       (n && s[0] >= '0' && s[0] <= '9' && s != p->s[i] && strspn(s, "0123456789.smh") == n);
            if (!n || !(assign || wrap)) break;
            s += n;
        }
        size_t n = strcspn(s, " \t");
        const char *w = s; for (const char *q = s; q < s + n; q++) if (*q == '/') w = q + 1;   // /usr/bin/sudo
        if (*w == '\\') w++;
        size_t wn = s + n - w;
        for (int k = 0; BANNED[k]; k++) if (strlen(BANNED[k]) == wn && !strncmp(w, BANNED[k], wn)) return BANNED[k];
        if (wn > 4 && !strncmp(w, "mkfs", 4)) return "mkfs";
        char *norm = xasprintf("%.*s%s", (int)wn, w, s + n);
        const char *hit = NULL;
        for (int k = 0; PATTERNS[k][0] && !hit; k++) if (re_match(PATTERNS[k][0], norm)) hit = PATTERNS[k][1];
        free(norm);
        if (hit) return hit;
    }
    return NULL;
}

int perm_check(const char *tool, const jv *in, char *why, size_t nwhy) {
    why[0] = 0;
    if (!strcmp(tool, "Bash")) {
        const char *cmd = jgets(in, "command");
        parts p; split_cmd(cmd ? cmd : "", &p);
        const char *bad = dangerous(cmd ? cmd : "", &p);
        if (bad) { parts_free(&p); snprintf(why, nwhy, "blocked as harmful (%s). Find another way or ask the user to run it", bad); return PERM_DENY; }
        int deny = 0, ask = 0, allow = p.n > 0, ro = p.n > 0 && !p.unsafe;
        for (int i = 0; i < p.n; i++) {
            deny |= list_match("deny", tool, in, p.s[i]);
            ask |= list_match("ask", tool, in, p.s[i]);
            allow &= list_match("allow", tool, in, p.s[i]);
            ro &= read_only_cmd(p.s[i]);
        }
        if (cmd) deny |= list_match("deny", tool, in, cmd), ask |= list_match("ask", tool, in, cmd);
        if (cmd && !allow && list_match("allow", tool, in, cmd) && p.n <= 1) allow = 1;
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
    char *path = xasprintf("%s/%s.json", d, C.session_id), *tmp = xasprintf("%s.tmp", path);
    char title[120]; first_prompt(msgs, title, sizeof title);
    jv s = jobj();
    jset(&s, "id", jstrv(C.session_id)); jset(&s, "cwd", jstrv(C.cwd)); jset(&s, "title", jstrv(title));
    jset(&s, "updated", jnumv((double)time(NULL)));
    jset(&s, "messages", jcopy(msgs)); jset(&s, "todos", jcopy(todos));
    char *t = jdump(&s);
    if (!write_file(tmp, t, strlen(t))) rename(tmp, path);
    free(t); jfree(&s); free(tmp); free(path); free(d);
}
int session_list(session_info **out) {
    *out = NULL;
    char *d = session_dir(); DIR *dir = opendir(d); int n = 0;
    if (!dir) { free(d); return 0; }
    for (struct dirent *e; (e = readdir(dir));) {
        size_t l = strlen(e->d_name);
        if (l < 6 || strcmp(e->d_name + l - 5, ".json") || l - 5 >= sizeof (*out)->id) continue;
        char *p = xasprintf("%s/%s", d, e->d_name), *t = read_file(p, NULL);
        struct stat st; stat(p, &st); free(p);
        jv *s = t ? jparse_str(t) : NULL; free(t);
        if (!s) continue;
        *out = realloc(*out, (n + 1) * sizeof **out);
        session_info *si = &(*out)[n++]; memset(si, 0, sizeof *si);
        memcpy(si->id, e->d_name, l - 5);
        snprintf(si->title, sizeof si->title, "%s", jgets(s, "title") ? jgets(s, "title") : "");
        si->mtime = st.st_mtime;
        jv *m = jget(s, "messages"); si->nmsg = m ? m->n : 0;
        jfree_p(s);
    }
    closedir(dir); free(d);
    for (int i = 1; i < n; i++) for (int j = i; j > 0 && (*out)[j - 1].mtime < (*out)[j].mtime; j--) {
        session_info t = (*out)[j]; (*out)[j] = (*out)[j - 1]; (*out)[j - 1] = t;
    }
    return n;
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
