// MCP clients: stdio servers (JSON-RPC lines on a child's stdin/stdout) and streamable HTTP servers (POST, JSON or
// SSE replies). Servers come from "mcpServers" in ~/.metalmoe/settings.json and the project's .metalmoe/settings.json.
#include "agent.h"
#include <curl/curl.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

typedef struct { char *name, *orig; } mtool;
typedef struct {
    char *name, *url, *session, err[256];
    int http, ok, id, in_fd, out_fd;
    pid_t pid;
    sb rbuf;
    jv cfg;
    mtool *t; int nt;
    jv schemas;
} srv;
static srv *SV; static int NSV;

// ${VAR} and ${VAR:-default}
static char *expand(const char *s) {
    sb o = {0};
    for (; s && *s; ) {
        if (s[0] == '$' && s[1] == '{') {
            const char *e = strchr(s, '}');
            if (e) {
                char *v = strndup(s + 2, e - s - 2), *def = strstr(v, ":-");
                if (def) *def = 0, def += 2;
                const char *x = getenv(v);
                sb_puts(&o, x && *x ? x : def ? def : "");
                free(v); s = e + 1; continue;
            }
        }
        sb_put(&o, s++, 1);
    }
    if (!o.p) sb_puts(&o, "");
    return o.p;
}
static double now_ms(void) { struct timeval t; gettimeofday(&t, NULL); return t.tv_sec * 1e3 + t.tv_usec / 1e3; }

// ---------------------------------------------------------------- stdio
static int st_send(srv *s, const jv *msg) {
    char *d = jdump(msg); size_t n = strlen(d);
    d = realloc(d, n + 2); d[n] = '\n'; d[n + 1] = 0;
    size_t off = 0;
    while (off < n + 1) { ssize_t k = write(s->in_fd, d + off, n + 1 - off); if (k <= 0) { free(d); return -1; } off += k; }
    free(d); return 0;
}
static void server_request(srv *s, const jv *m, int (*send)(srv *, const jv *)) {   // requests from the server
    const char *meth = jgets(m, "method"); jv *id = jget(m, "id");
    jv r = jobj(); jset(&r, "jsonrpc", jstrv("2.0")); jset(&r, "id", jcopy(id));
    if (meth && !strcmp(meth, "roots/list")) {
        jv root = jobj(); char *u = xasprintf("file://%s", C.cwd); jset(&root, "uri", jstrv(u)); free(u);
        jv roots = jarr(); jappend(&roots, root); jv res = jobj(); jset(&res, "roots", roots); jset(&r, "result", res);
    } else if (meth && !strcmp(meth, "ping")) jset(&r, "result", jobj());
    else { jv e = jobj(); jset(&e, "code", jnumv(-32601)); jset(&e, "message", jstrv("Method not found")); jset(&r, "error", e); }
    send(s, &r); jfree(&r);
}
// waits for the reply with this id; NULL on timeout, interrupt or exit
static jv *st_wait(srv *s, int id, int timeout_ms) {
    double t0 = now_ms();
    for (;;) {
        char *nl;
        while (s->rbuf.p && (nl = memchr(s->rbuf.p, '\n', s->rbuf.n))) {
            *nl = 0;
            jv *m = jparse_str(s->rbuf.p);
            size_t used = nl + 1 - s->rbuf.p;
            memmove(s->rbuf.p, s->rbuf.p + used, s->rbuf.n - used + 1); s->rbuf.n -= used;
            if (!m) continue;
            jv *mid = jget(m, "id");
            if (jget(m, "method") && mid) { server_request(s, m, st_send); jfree_p(m); continue; }
            if (mid && mid->t == J_NUM && atoi(mid->s) == id) return m;
            jfree_p(m);
        }
        struct pollfd p = { s->out_fd, POLLIN, 0 };
        int k = poll(&p, 1, 100);
        if (k > 0) {
            char t[65536]; ssize_t r = read(s->out_fd, t, sizeof t);
            if (r <= 0) { snprintf(s->err, sizeof s->err, "the server exited"); s->ok = 0; return NULL; }
            sb_put(&s->rbuf, t, r);
        }
        if (tui_active) tui_pump();
        if (g_interrupt) {
            jv c = jobj(), pr = jobj(); jset(&c, "jsonrpc", jstrv("2.0")); jset(&c, "method", jstrv("notifications/cancelled"));
            jset(&pr, "requestId", jnumv(id)); jset(&pr, "reason", jstrv("interrupted by the user")); jset(&c, "params", pr);
            st_send(s, &c); jfree(&c);
            return NULL;
        }
        if (now_ms() - t0 > timeout_ms) { snprintf(s->err, sizeof s->err, "no reply in %d s", timeout_ms / 1000); return NULL; }
    }
}
// this process's environment, with the server's "env" entries (own of them, to free) in place of the same names
static char **st_env(const jv *env, int *own) {
    extern char **environ;
    int n = 0, m = 0, k = env && env->t == J_OBJ ? env->n : 0;
    while (environ[n]) n++;
    char **e = calloc(n + k + 1, sizeof *e);
    for (int i = 0; i < k; i++) if (env->a[i].t == J_STR) { char *v = expand(env->a[i].s); e[m++] = xasprintf("%s=%s", env->k[i], v); free(v); }
    *own = m;
    for (int i = 0; i < n; i++) {
        size_t l = strcspn(environ[i], "=") + 1; int dup = 0;
        for (int j = 0; j < *own; j++) dup |= !strncmp(e[j], environ[i], l);
        if (!dup) e[m++] = environ[i];
    }
    return e;
}
static int st_start(srv *s) {
    char *cmd = expand(jgets(&s->cfg, "command"));
    jv *args = jget(&s->cfg, "args"), *env = jget(&s->cfg, "env");
    int nargs = args && args->t == J_ARR ? args->n : 0;
    char **argv = calloc(nargs + 2, sizeof *argv);
    argv[0] = cmd;
    for (int i = 0; i < nargs; i++) argv[i + 1] = expand(args->a[i].t == J_STR ? args->a[i].s : "");
    int pin[2], pout[2];
    if (pipe(pin) || pipe(pout)) return -1;
    char *logd = xasprintf("%s/logs", C.home_dir); mkdirs(logd);
    char *logf = xasprintf("%s/mcp-%s.log", logd, s->name); free(logd);
    int lf = open(logf, O_WRONLY | O_CREAT | O_APPEND, 0600), own;
    char **ev = st_env(env, &own); pid_t pid;
    int e = proc_spawn(&pid, argv, C.cwd, ev, pin[0], pout[1], lf >= 0 ? lf : 2, -1);
    for (int i = 0; i < own; i++) free(ev[i]);
    free(ev); close(pin[0]); close(pout[1]); if (lf >= 0) close(lf);
    if (e) { snprintf(s->err, sizeof s->err, "cannot start %s: %s", argv[0], strerror(e)); close(pin[1]); close(pout[0]); return -1; }
    signal(SIGPIPE, SIG_IGN);
    s->pid = pid; s->in_fd = pin[1]; s->out_fd = pout[0];
    for (int i = 0; i <= nargs; i++) free(argv[i]);
    free(argv); free(logf);
    return 0;
}

// ---------------------------------------------------------------- HTTP
typedef struct { srv *s; sb body; char ctype[128]; } hctx;
static size_t h_body(char *p, size_t z, size_t n, void *u) { sb_put(&((hctx *)u)->body, p, z * n); return g_interrupt ? 0 : z * n; }
static size_t h_head(char *p, size_t z, size_t n, void *u) {
    hctx *h = u; size_t k = z * n;
    if (k > 15 && !strncasecmp(p, "mcp-session-id:", 15)) {
        const char *v = p + 15; while (*v == ' ') v++;
        size_t l = strcspn(v, "\r\n"); free(h->s->session); h->s->session = strndup(v, l);
    }
    if (k > 13 && !strncasecmp(p, "content-type:", 13)) { const char *v = p + 13; while (*v == ' ') v++; snprintf(h->ctype, sizeof h->ctype, "%.*s", (int)strcspn(v, "\r\n;"), v); }
    return k;
}
static int h_prog(void *u, curl_off_t a, curl_off_t b, curl_off_t c, curl_off_t d) { (void)u; (void)a; (void)b; (void)c; (void)d; if (tui_active) tui_pump(); return g_interrupt; }
static jv *http_rpc(srv *s, const jv *msg, int id, int timeout_ms) {
    hctx h = { .s = s };
    CURL *c = curl_easy_init();
    struct curl_slist *hd = NULL;
    hd = curl_slist_append(hd, "Content-Type: application/json");
    hd = curl_slist_append(hd, "Accept: application/json, text/event-stream");
    hd = curl_slist_append(hd, "MCP-Protocol-Version: 2025-06-18");
    char *sid = s->session ? xasprintf("Mcp-Session-Id: %s", s->session) : NULL;
    if (sid) hd = curl_slist_append(hd, sid);
    jv *hs = jget(&s->cfg, "headers");
    for (int i = 0; hs && hs->t == J_OBJ && i < hs->n; i++) if (hs->a[i].t == J_STR) {
        char *v = expand(hs->a[i].s), *l = xasprintf("%s: %s", hs->k[i], v); hd = curl_slist_append(hd, l); free(v); free(l);
    }
    char *body = jdump(msg);
    curl_easy_setopt(c, CURLOPT_URL, s->url);
    curl_easy_setopt(c, CURLOPT_HTTPHEADER, hd);
    curl_easy_setopt(c, CURLOPT_POSTFIELDS, body);
    curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, h_body); curl_easy_setopt(c, CURLOPT_WRITEDATA, &h);
    curl_easy_setopt(c, CURLOPT_HEADERFUNCTION, h_head); curl_easy_setopt(c, CURLOPT_HEADERDATA, &h);
    curl_easy_setopt(c, CURLOPT_NOPROGRESS, 0L); curl_easy_setopt(c, CURLOPT_XFERINFOFUNCTION, h_prog);
    curl_easy_setopt(c, CURLOPT_TIMEOUT_MS, (long)timeout_ms);
    curl_easy_setopt(c, CURLOPT_USERAGENT, "metalmoe-agent");
    CURLcode rc = curl_easy_perform(c);
    long code = 0; curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
    curl_slist_free_all(hd); curl_easy_cleanup(c); free(body); free(sid);
    jv *res = NULL;
    if (rc != CURLE_OK) snprintf(s->err, sizeof s->err, "%s", curl_easy_strerror(rc));
    else if (code >= 400) snprintf(s->err, sizeof s->err, "HTTP %ld%s", code, code == 401 ? " (authentication needed: not supported)" : "");
    else if (id >= 0 && h.body.p) {
        if (!strcmp(h.ctype, "text/event-stream")) {   // the message with our id among the events
            for (char *l = strtok(h.body.p, "\n"); l && !res; l = strtok(NULL, "\n")) {
                if (strncmp(l, "data:", 5)) continue;
                jv *m = jparse_str(l + 5 + (l[5] == ' '));
                jv *mid = jget(m, "id");
                if (m && mid && mid->t == J_NUM && atoi(mid->s) == id && !jget(m, "method")) res = m; else jfree_p(m);
            }
        } else res = jparse_str(h.body.p);
        if (!res) snprintf(s->err, sizeof s->err, "no reply to request %d", id);
    }
    free(h.body.p);
    return res;
}

// ---------------------------------------------------------------- requests
static jv *rpc(srv *s, const char *method, jv params, int timeout_ms) {
    int id = ++s->id;
    jv m = jobj(); jset(&m, "jsonrpc", jstrv("2.0")); jset(&m, "id", jnumv(id)); jset(&m, "method", jstrv(method)); jset(&m, "params", params);
    jv *r = NULL;
    if (s->http) r = http_rpc(s, &m, id, timeout_ms);
    else if (!st_send(s, &m)) r = st_wait(s, id, timeout_ms);
    else snprintf(s->err, sizeof s->err, "the server is not running");
    jfree(&m);
    if (r && jget(r, "error")) {
        const char *em = jgets(jget(r, "error"), "message");
        snprintf(s->err, sizeof s->err, "%s", em ? em : "error");
        jfree_p(r); return NULL;
    }
    return r;
}
static void notify(srv *s, const char *method) {
    jv m = jobj(); jset(&m, "jsonrpc", jstrv("2.0")); jset(&m, "method", jstrv(method));
    if (s->http) { jfree_p(http_rpc(s, &m, -1, 10000)); } else st_send(s, &m);
    jfree(&m);
}
static void sanitize(char *s) { for (; *s; s++) if (!((*s >= 'a' && *s <= 'z') || (*s >= 'A' && *s <= 'Z') || (*s >= '0' && *s <= '9') || *s == '_' || *s == '-')) *s = '_'; }
static void connect_srv(srv *s) {
    s->http = jgets(&s->cfg, "url") != NULL;
    const char *ty = jgets(&s->cfg, "type");
    if (ty && (!strcmp(ty, "sse"))) { snprintf(s->err, sizeof s->err, "the legacy SSE transport is not supported"); return; }
    if (s->http) s->url = expand(jgets(&s->cfg, "url"));
    else if (!jgets(&s->cfg, "command")) { snprintf(s->err, sizeof s->err, "no command or url"); return; }
    else if (st_start(s)) { if (!*s->err) snprintf(s->err, sizeof s->err, "cannot start"); return; }
    jv p = jobj(), ci = jobj();
    jset(&p, "protocolVersion", jstrv("2025-06-18"));
    jv caps = jobj(); jset(&caps, "roots", jobj()); jset(&p, "capabilities", caps);
    jset(&ci, "name", jstrv("metalmoe-agent")); jset(&ci, "version", jstrv("1.0")); jset(&p, "clientInfo", ci);
    jv *r = rpc(s, "initialize", p, 30000);
    if (!r) return;
    jfree_p(r);
    notify(s, "notifications/initialized");
    s->schemas = jarr();
    char *cursor = NULL;
    do {
        jv lp = jobj(); if (cursor) jset(&lp, "cursor", jstrv(cursor));
        free(cursor); cursor = NULL;
        jv *l = rpc(s, "tools/list", lp, 30000);
        if (!l) return;
        jv *tools = jget(jget(l, "result"), "tools");
        for (int i = 0; tools && tools->t == J_ARR && i < tools->n; i++) {
            const char *tn = jgets(&tools->a[i], "name"), *d = jgets(&tools->a[i], "description");
            if (!tn) continue;
            char *sn = xstrdup(s->name), *st = xstrdup(tn); sanitize(sn); sanitize(st);
            char *full = xasprintf("mcp__%s__%s", sn, st); free(sn); free(st);
            s->t = realloc(s->t, (s->nt + 1) * sizeof *s->t);
            s->t[s->nt].name = full; s->t[s->nt].orig = xstrdup(tn); s->nt++;
            jv sc = jobj(); jset(&sc, "name", jstrv(full)); jset(&sc, "description", jstrv(d ? d : ""));
            jv *is = jget(&tools->a[i], "inputSchema");
            if (is && is->t == J_OBJ) jset(&sc, "input_schema", jcopy(is));
            else { jv o = jobj(); jset(&o, "type", jstrv("object")); jset(&sc, "input_schema", o); }
            jappend(&s->schemas, sc);
        }
        const char *nc = jgets(jget(l, "result"), "nextCursor");
        if (nc && *nc) cursor = xstrdup(nc);
        jfree_p(l);
    } while (cursor);
    s->ok = 1;
}

// ---------------------------------------------------------------- the servers
static void add(const char *name, const jv *cfg) {
    for (int i = 0; i < NSV; i++) if (!strcmp(SV[i].name, name)) return;   // the user's settings win
    SV = realloc(SV, (NSV + 1) * sizeof *SV);
    srv *s = &SV[NSV++]; memset(s, 0, sizeof *s);
    s->name = xstrdup(name); s->cfg = jcopy(cfg); s->in_fd = s->out_fd = -1; s->schemas = jarr();
}
void mcp_start(void) {
    jv *u = jget(&C.settings, "mcpServers");
    for (int i = 0; u && u->t == J_OBJ && i < u->n; i++) add(u->k[i], &u->a[i]);
    for (int i = 0; i < NSV; i++) {
        char *l = xasprintf("Connecting to MCP server %s", SV[i].name);
        tui_busy(l); free(l);
        connect_srv(&SV[i]);
        if (!SV[i].ok) tui_add(E_WARN, 0, SV[i].err[0] ? xasprintf("MCP server %s: %s", SV[i].name, SV[i].err) : "MCP server failed");
    }
    tui_busy(NULL);
}
void mcp_tools(jv *tools) {
    for (int i = 0; i < NSV; i++) if (SV[i].ok) for (int k = 0; k < SV[i].schemas.n; k++) jappend(tools, jcopy(&SV[i].schemas.a[k]));
}
int mcp_call(const char *name, const jv *args, sb *out, jv *images) {
    for (int i = 0; i < NSV; i++) for (int k = 0; k < SV[i].nt; k++) if (!strcmp(SV[i].t[k].name, name)) {
        srv *s = &SV[i];
        if (!s->ok) { sb_printf(out, "MCP server %s is not connected: %s", s->name, s->err); return -1; }
        jv p = jobj(); jset(&p, "name", jstrv(s->t[k].orig)); jset(&p, "arguments", args && args->t == J_OBJ ? jcopy(args) : jobj());
        jv *r = rpc(s, "tools/call", p, 600000);
        if (!r) { sb_printf(out, "MCP call failed: %s", g_interrupt ? "interrupted by the user" : s->err); return -1; }
        jv *res = jget(r, "result"), *c = jget(res, "content");
        for (int j = 0; c && c->t == J_ARR && j < c->n; j++) {
            const char *ty = jgets(&c->a[j], "type"), *data = jgets(&c->a[j], "data"), *mt = jgets(&c->a[j], "mimeType");
            if (ty && !strcmp(ty, "image") && data && !C.no_images) { jappend(images, image_block(mt ? mt : "image/png", data)); continue; }
            if (out->n) sb_puts(out, "\n");
            if (ty && !strcmp(ty, "text")) sb_puts(out, jgets(&c->a[j], "text") ? jgets(&c->a[j], "text") : "");
            else if (ty && !strcmp(ty, "resource")) { const char *tx = jgets(jget(&c->a[j], "resource"), "text"); sb_puts(out, tx ? tx : "[resource]"); }
            else sb_printf(out, "[%s content not shown]", ty ? ty : "unknown");
        }
        if (!out->n && jget(res, "structuredContent")) { char *d = jdump(jget(res, "structuredContent")); sb_puts(out, d); free(d); }
        if (!out->p) sb_puts(out, "");
        int err = jgetb(res, "isError", 0);
        jfree_p(r);
        return err;
    }
    sb_printf(out, "No MCP tool %s", name);
    return -1;
}
void mcp_status(sb *o) {
    if (!NSV) { sb_puts(o, "No MCP servers configured (mcpServers in ~/.metalmoe/settings.json or .metalmoe/settings.json)."); return; }
    for (int i = 0; i < NSV; i++) {
        sb_printf(o, "%s %s (%s): ", SV[i].ok ? "✔" : "✘", SV[i].name, SV[i].http ? "http" : "stdio");
        if (SV[i].ok) { sb_printf(o, "%d tools", SV[i].nt); for (int k = 0; k < SV[i].nt; k++) sb_printf(o, "%s%s", k ? ", " : " — ", SV[i].t[k].orig); }
        else sb_puts(o, SV[i].err);
        sb_puts(o, "\n");
    }
}
void mcp_stop(void) {
    for (int i = 0; i < NSV; i++) if (SV[i].pid > 0) {
        close(SV[i].in_fd); close(SV[i].out_fd);
        kill(-SV[i].pid, SIGTERM);
        for (int k = 0; k < 20 && waitpid(SV[i].pid, NULL, WNOHANG) == 0; k++) usleep(50000);
        if (waitpid(SV[i].pid, NULL, WNOHANG) == 0) { kill(-SV[i].pid, SIGKILL); waitpid(SV[i].pid, NULL, 0); }
    }
}
