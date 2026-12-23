// POST /v1/messages with libcurl, streamed (SSE) or not; Esc interrupts through the progress callback.
#include "agent.h"
#include <ctype.h>
#include <curl/curl.h>
#include <poll.h>
#include <pthread.h>
#include <sys/socket.h>
#include <unistd.h>

volatile int g_interrupt;

typedef struct {
    sb buf;           // SSE bytes not yet parsed
    sb body;          // a non-streamed or error body
    api_cb *cb;
    api_resp *r;
    int http, streaming;
    sb partial[64];   // by block index: text, thinking or tool_use input JSON as it streams
    char done[64];
} st_t;

// a text or thinking block gets its streamed text
static void finish(st_t *s, int idx) {
    jv *b = &s->r->content.a[idx]; const char *bt = jgets(b, "type");
    if (bt && (!strcmp(bt, "text") || !strcmp(bt, "thinking")) && s->partial[idx].n) {
        const char *key = bt[1] == 'h' ? "thinking" : "text";
        sb cat = {0}; const char *old = jgets(b, key);
        if (old) sb_puts(&cat, old);
        sb_put(&cat, s->partial[idx].p, s->partial[idx].n);
        jset(b, key, jstrn(cat.p, cat.n)); free(cat.p);
    }
}

static void blocks_reserve(jv *content, int idx) {
    while (content->n <= idx) jappend(content, jobj());
}
// one SSE event's data
static void sse_event(st_t *s, const char *data) {
    jv *e = jparse_str(data);
    if (!e) return;
    const char *ty = jgets(e, "type");
    api_resp *r = s->r;
    int idx = jgeti(e, "index", 0);
    if (!ty) {}
    else if (!strcmp(ty, "message_start")) {
        jv *u = jget(jget(e, "message"), "usage");
        r->in_tok = jgeti(u, "input_tokens", 0); r->cache_tok = jgeti(u, "cache_read_input_tokens", 0);
    } else if (!strcmp(ty, "content_block_start") && idx >= 0 && idx < 64) {
        blocks_reserve(&r->content, idx);
        jv *b = jget(e, "content_block");
        if (b) { jfree(&r->content.a[idx]); r->content.a[idx] = jcopy(b); }
        s->partial[idx].n = 0; s->done[idx] = 0;
    } else if (!strcmp(ty, "content_block_delta") && idx >= 0 && idx < r->content.n) {
        jv *d = jget(e, "delta"), *b = &r->content.a[idx];
        const char *dt = jgets(d, "type");
        if (!dt) {}
        else if (!strcmp(dt, "text_delta") || !strcmp(dt, "thinking_delta")) {
            int th = dt[1] == 'h';
            jv *t = jget(d, th ? "thinking" : "text");
            if (t && t->t == J_STR) {
                sb_put(&s->partial[idx], t->s, t->len);
                if (s->cb && s->cb->on_text) s->cb->on_text(s->cb->u, idx, th, t->s, t->len);
            }
        } else if (!strcmp(dt, "input_json_delta")) {
            const char *pj = jgets(d, "partial_json");
            if (pj) sb_puts(&s->partial[idx], pj);
        } else if (!strcmp(dt, "signature_delta")) {
            const char *sg = jgets(d, "signature");
            if (sg) jset(b, "signature", jstrv(sg));
        }
    } else if (!strcmp(ty, "content_block_stop") && idx >= 0 && idx < r->content.n) {
        jv *b = &r->content.a[idx];
        const char *bt = jgets(b, "type");
        finish(s, idx);
        if (bt && (!strcmp(bt, "tool_use") || !strcmp(bt, "server_tool_use"))) {
            jv *in = s->partial[idx].n ? jparse_str(s->partial[idx].p) : NULL;
            if (in) { jset(b, "input", *in); free(in); }
            else if (!jget(b, "input") || s->partial[idx].n) jset(b, "input", jobj());
        }
        s->done[idx] = 1;
        if (s->cb && s->cb->on_block && bt && strcmp(bt, "text") && strcmp(bt, "thinking")) s->cb->on_block(s->cb->u, idx, b);
    } else if (!strcmp(ty, "message_delta")) {
        const char *sr = jgets(jget(e, "delta"), "stop_reason");
        if (sr) snprintf(r->stop, sizeof r->stop, "%s", sr);
        r->out_tok = jgeti(jget(e, "usage"), "output_tokens", r->out_tok);
    } else if (!strcmp(ty, "error")) {
        const char *m = jgets(jget(e, "error"), "message");
        snprintf(r->err, sizeof r->err, "%s", m ? m : data);
    }
    jfree_p(e);
}
static void sse_feed(st_t *s) {
    for (;;) {
        char *end = strstr(s->buf.p ? s->buf.p : "", "\n\n");
        if (!end) return;
        *end = 0;
        sb data = {0};
        for (char *l = s->buf.p; l && *l; ) {
            char *nl = strchr(l, '\n'); if (nl) *nl = 0;
            if (!strncmp(l, "data:", 5)) { const char *v = l + 5; if (*v == ' ') v++; if (data.n) sb_puts(&data, "\n"); sb_puts(&data, v); }
            l = nl ? nl + 1 : NULL;
        }
        if (data.p) sse_event(s, data.p);
        free(data.p);
        size_t used = end + 2 - s->buf.p;
        memmove(s->buf.p, s->buf.p + used, s->buf.n - used + 1); s->buf.n -= used;
    }
}
static size_t on_data(char *p, size_t size, size_t n, void *u) {
    st_t *s = u; size_t k = size * n;
    if (s->streaming && s->http == 200) {
        // \r\n line ends become \n
        for (size_t i = 0; i < k; i++) if (p[i] != '\r') sb_put(&s->buf, p + i, 1);
        sse_feed(s);
    } else sb_put(&s->body, p, k);
    return g_interrupt ? 0 : k;
}
static size_t on_header(char *p, size_t size, size_t n, void *u) {
    st_t *s = u;
    if (n * size > 9 && !strncmp(p, "HTTP/", 5)) { const char *sp = strchr(p, ' '); if (sp) s->http = atoi(sp + 1); }
    return size * n;
}
static int on_progress(void *u, curl_off_t a, curl_off_t b, curl_off_t c, curl_off_t d) {
    (void)u; (void)a; (void)b; (void)c; (void)d;
    if (tui_active) tui_pump();
    return g_interrupt;
}
// the engine in this process: the request runs on a thread that writes the reply (status line, headers, events) to
// one end of a socketpair; closing our end stops it, as a client that went away
typedef struct { int fd; const char *body; volatile int done; } lreq;
static void *lthread(void *a) { lreq *q = a; metalmoe_engine_request(q->fd, q->body, strlen(q->body)); close(q->fd); q->done = 1; return NULL; }
static int local_post(const char *body, st_t *s, char *err, size_t nerr) {
    if (engine_wait() <= 0) { snprintf(err, nerr, "%s", engine_error()); return -1; }
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { snprintf(err, nerr, "socketpair failed"); return -1; }
    lreq q = { sv[1], body, 0 };
    pthread_t th;
    if (pthread_create(&th, NULL, lthread, &q)) { close(sv[0]); close(sv[1]); snprintf(err, nerr, "cannot start the request"); return -1; }
    sb head = {0}; int in_body = 0;
    while (!g_interrupt) {
        struct pollfd p = { sv[0], POLLIN, 0 };
        if (poll(&p, 1, 100) > 0) {
            char t[65536]; ssize_t m = read(sv[0], t, sizeof t);
            if (m <= 0) break;
            if (in_body) on_data(t, 1, m, s);
            else {
                sb_put(&head, t, m);
                char *e = strstr(head.p, "\r\n\r\n");
                if (e) {
                    const char *sp = strchr(head.p, ' '); s->http = sp ? atoi(sp + 1) : 0;
                    in_body = 1;
                    size_t off = e + 4 - head.p;
                    if (head.n > off) on_data(head.p + off, 1, head.n - off, s);
                }
            }
        }
        if (tui_active) tui_pump();
    }
    close(sv[0]);
    while (!q.done) { if (tui_active) tui_pump(); usleep(20000); }   // the engine stops at its next write
    pthread_join(th, NULL);
    free(head.p);
    if (!in_body && !g_interrupt) { snprintf(err, nerr, "the engine returned no reply"); return -1; }
    return 0;
}
void api_resp_free(api_resp *r) { jfree(&r->content); memset(r, 0, sizeof *r); }

int api_messages(const char *system, const jv *msgs, const jv *tools, int max_tokens, int thinking_off, api_cb *cb, api_resp *r) {
    memset(r, 0, sizeof *r); r->content = jarr();
    jv q = jobj();
    jset(&q, "model", jstrv(C.model));
    jset(&q, "max_tokens", jnumv(max_tokens));
    if (system && *system) jset(&q, "system", jstrv(system));
    jset(&q, "messages", jcopy(msgs));
    if (tools && tools->n) jset(&q, "tools", jcopy(tools));
    if (thinking_off) { jv t = jobj(); jset(&t, "type", jstrv("disabled")); jset(&q, "thinking", t); }
    if (cb) jset(&q, "stream", jboolv(1));
    char *body = jdump(&q); jfree(&q);
    char *url = xasprintf("%s/v1/messages", C.base_url);
    int ret = API_ERR;
    for (int attempt = 0; attempt < 4; attempt++) {
        st_t s = { .cb = cb, .r = r, .streaming = cb != NULL };
        CURLcode rc = CURLE_OK;
        if (C.local) { if (local_post(body, &s, r->err, sizeof r->err)) rc = CURLE_SEND_ERROR; }
        else {
        CURL *h = curl_easy_init();
        struct curl_slist *hd = NULL;
        char *kh = xasprintf("x-api-key: %s", C.key ? C.key : "");
        hd = curl_slist_append(hd, "content-type: application/json");
        hd = curl_slist_append(hd, "anthropic-version: 2023-06-01");
        hd = curl_slist_append(hd, kh);
        curl_easy_setopt(h, CURLOPT_URL, url);
        curl_easy_setopt(h, CURLOPT_HTTPHEADER, hd);
        curl_easy_setopt(h, CURLOPT_POSTFIELDS, body);
        curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, on_data);
        curl_easy_setopt(h, CURLOPT_WRITEDATA, &s);
        curl_easy_setopt(h, CURLOPT_HEADERFUNCTION, on_header);
        curl_easy_setopt(h, CURLOPT_HEADERDATA, &s);
        curl_easy_setopt(h, CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(h, CURLOPT_XFERINFOFUNCTION, on_progress);
        curl_easy_setopt(h, CURLOPT_TIMEOUT_MS, (long)C.timeout_ms);
        curl_easy_setopt(h, CURLOPT_USERAGENT, "metalmoe-agent");
        rc = curl_easy_perform(h);
        curl_slist_free_all(hd); curl_easy_cleanup(h); free(kh);
        }
        if (s.streaming && s.buf.n && !g_interrupt) { sb_puts(&s.buf, "\n\n"); sse_feed(&s); }
        // cut short: text and thinking keep what came; an unfinished tool call is dropped
        for (int i = 0; i < r->content.n && i < 64; i++) if (!s.done[i]) {
            const char *bt = jgets(&r->content.a[i], "type");
            if (bt && (!strcmp(bt, "text") || !strcmp(bt, "thinking"))) finish(&s, i);
            else { jfree(&r->content.a[i]); r->content.a[i] = jobj(); }
        }
        for (int i = 0; i < 64; i++) free(s.partial[i].p);
        if (g_interrupt) { free(s.buf.p); free(s.body.p); ret = API_INTERRUPTED; break; }
        if (rc == CURLE_COULDNT_CONNECT && !C.local && attempt < 3) {
            free(s.buf.p); free(s.body.p);
            if (tui_active) tui_notice("server not reachable at %s, retrying…", C.base_url);
            for (int t = 0; t < 20 * (attempt + 1) && !g_interrupt; t++) { usleep(100000); if (tui_active) tui_pump(); }
            continue;
        }
        if (rc != CURLE_OK) { if (!r->err[0]) snprintf(r->err, sizeof r->err, "%s (%s)", curl_easy_strerror(rc), url); }
        else if (s.http != 200) {
            jv *e = s.body.p ? jparse_str(s.body.p) : NULL;
            const char *m = jgets(jget(e, "error"), "message");
            snprintf(r->err, sizeof r->err, "HTTP %d: %s", s.http, m ? m : s.body.p ? s.body.p : "");
            jfree_p(e);
        } else if (!cb) {
            jv *e = s.body.p ? jparse_str(s.body.p) : NULL;
            jv *c = jget(e, "content");
            if (c && c->t == J_ARR) { jfree(&r->content); r->content = jcopy(c); }
            const char *sr = jgets(e, "stop_reason"); if (sr) snprintf(r->stop, sizeof r->stop, "%s", sr);
            jv *u = jget(e, "usage");
            r->in_tok = jgeti(u, "input_tokens", 0); r->cache_tok = jgeti(u, "cache_read_input_tokens", 0);
            r->out_tok = jgeti(u, "output_tokens", 0);
            if (!e) snprintf(r->err, sizeof r->err, "invalid response");
            jfree_p(e);
        }
        free(s.buf.p); free(s.body.p);
        ret = r->err[0] ? API_ERR : API_OK;
        break;
    }
    free(url); free(body);
    // blocks never started (holes) are dropped; text blocks left empty too
    for (int i = r->content.n - 1; i >= 0; i--) {
        jv *b = &r->content.a[i]; const char *t = jgets(b, "type");
        int empty = !t || (!strcmp(t, "text") && !*(jgets(b, "text") ? jgets(b, "text") : "")) ||
                    (!strcmp(t, "thinking") && !*(jgets(b, "thinking") ? jgets(b, "thinking") : ""));
        if (empty) { jfree(b); memmove(b, b + 1, (r->content.n - i - 1) * sizeof *b); r->content.n--; }
    }
    return ret;
}

static size_t sink(char *p, size_t size, size_t n, void *u) {
    sb *b = u;
    if (b->n > (10u << 20)) return 0;   // 10 MB
    sb_put(b, p, size * n); return g_interrupt ? 0 : size * n;
}
// as libcurl reads it: a rule for a host and the request mean the same one (https://good.com:x@evil.com/)
char *url_host(const char *url) {
    CURLU *u = curl_url(); char *h = NULL;
    if (u && !curl_url_set(u, CURLUPART_URL, url, 0)) curl_url_get(u, CURLUPART_HOST, &h, 0);
    char *r = xstrdup(h); size_t n = strlen(r);
    curl_free(h); curl_url_cleanup(u);
    if (n && r[n - 1] == '.') r[n - 1] = 0;
    for (char *c = r; *c; c++) *c = tolower((unsigned char)*c);
    return r;
}
int http_get(const char *url, sb *body, char *ctype, size_t nctype, char **next, char *err, size_t nerr) {
    CURL *h = curl_easy_init();
    curl_easy_setopt(h, CURLOPT_URL, url);
    curl_easy_setopt(h, CURLOPT_TIMEOUT, 30L);
    curl_easy_setopt(h, CURLOPT_WRITEFUNCTION, sink);
    curl_easy_setopt(h, CURLOPT_WRITEDATA, body);
    curl_easy_setopt(h, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(h, CURLOPT_XFERINFOFUNCTION, on_progress);
    curl_easy_setopt(h, CURLOPT_USERAGENT, "Mozilla/5.0 (compatible; generic-client)");
    curl_easy_setopt(h, CURLOPT_ACCEPT_ENCODING, "");
    curl_easy_setopt(h, CURLOPT_PROTOCOLS_STR, "http,https");
    CURLcode rc = curl_easy_perform(h);
    long code = 0; char *ct = NULL, *to = NULL;
    curl_easy_getinfo(h, CURLINFO_RESPONSE_CODE, &code);
    curl_easy_getinfo(h, CURLINFO_CONTENT_TYPE, &ct);
    curl_easy_getinfo(h, CURLINFO_REDIRECT_URL, &to);
    snprintf(ctype, nctype, "%s", ct ? ct : "");
    *next = to ? xstrdup(to) : NULL;
    int ret = 0;
    if (g_interrupt) { snprintf(err, nerr, "interrupted"); ret = -1; }
    else if (rc != CURLE_OK) { snprintf(err, nerr, "%s", curl_easy_strerror(rc)); ret = -1; }
    else if (code >= 400) { snprintf(err, nerr, "HTTP %ld", code); ret = -1; }
    curl_easy_cleanup(h);
    if (!body->p) sb_put(body, "", 0);
    return ret;
}

// the SSE parser on a canned stream: text, thinking, a tool call whose JSON is split across deltas, usage
int api_selftest(void) {
    api_resp r = { .content = jarr() };
    st_t s = { .r = &r, .streaming = 1, .http = 200 };
    const char *ev =
        "event: message_start\ndata: {\"type\": \"message_start\", \"message\": {\"usage\": {\"input_tokens\": 7, \"cache_read_input_tokens\": 5}}}\n\n"
        "event: content_block_start\ndata: {\"type\": \"content_block_start\", \"index\": 0, \"content_block\": {\"type\": \"thinking\", \"thinking\": \"\", \"signature\": \"\"}}\n\n"
        "data: {\"type\": \"content_block_delta\", \"index\": 0, \"delta\": {\"type\": \"thinking_delta\", \"thinking\": \"hm\"}}\n\n"
        "data: {\"type\": \"content_block_stop\", \"index\": 0}\n\n"
        "data: {\"type\": \"content_block_start\", \"index\": 1, \"content_block\": {\"type\": \"text\", \"text\": \"\"}}\n\n"
        "data: {\"type\": \"content_block_delta\", \"index\": 1, \"delta\": {\"type\": \"text_delta\", \"text\": \"Hel\"}}\n\n"
        "data: {\"type\": \"content_block_delta\", \"index\": 1, \"delta\": {\"type\": \"text_delta\", \"text\": \"lo \\u00e8\"}}\n\n"
        "data: {\"type\": \"content_block_stop\", \"index\": 1}\n\n"
        "data: {\"type\": \"content_block_start\", \"index\": 2, \"content_block\": {\"type\": \"tool_use\", \"id\": \"t1\", \"name\": \"Bash\", \"input\": {}}}\n\n"
        "data: {\"type\": \"content_block_delta\", \"index\": 2, \"delta\": {\"type\": \"input_json_delta\", \"partial_json\": \"{\\\"comm\"}}\n\n"
        "data: {\"type\": \"content_block_delta\", \"index\": 2, \"delta\": {\"type\": \"input_json_delta\", \"partial_json\": \"and\\\": \\\"ls\\\"}\"}}\n\n"
        "data: {\"type\": \"content_block_stop\", \"index\": 2}\n\n"
        "data: {\"type\": \"message_delta\", \"delta\": {\"stop_reason\": \"tool_use\"}, \"usage\": {\"output_tokens\": 9}}\n\n";
    // fed in 7-byte pieces, as the network would cut it
    for (const char *p = ev; *p; ) { size_t n = strlen(p) < 7 ? strlen(p) : 7; char t[8]; memcpy(t, p, n); on_data(t, 1, n, &s); p += n; }
    int f = 0;
    jv *c = &r.content;
    if (c->n != 3) f++;
    else {
        if (strcmp(jgets(&c->a[0], "thinking"), "hm")) f++;
        if (strcmp(jgets(&c->a[1], "text"), "Hello è")) f++;
        if (!jgets(jget(&c->a[2], "input"), "command") || strcmp(jgets(jget(&c->a[2], "input"), "command"), "ls")) f++;
    }
    if (r.in_tok != 7 || r.cache_tok != 5 || r.out_tok != 9 || strcmp(r.stop, "tool_use")) f++;
    for (int i = 0; i < 64; i++) free(s.partial[i].p);
    free(s.buf.p); api_resp_free(&r);
    if (f) fprintf(stderr, "FAIL api_selftest: %d checks\n", f);
    return f;
}
