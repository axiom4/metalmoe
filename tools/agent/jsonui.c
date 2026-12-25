// metalmoe_agent --json: the agent behind another program's interface, such as an app's window. tui.c hands its functions over to the
// ones here: events go out on stdout, operations come in on stdin, one JSON object a line, in UTF-8. stdout carries nothing else.
//   cd project && METALMOE_KEY=... metalmoe_agent --json --url http://127.0.0.1:8090 [-m model] [--permission-mode m] [-c | -r id]
// Without --url the model loads in this process. Both sides ignore the events, operations and fields that they do not know.
//
// Events, {"ev": name, ...}
//   hello    protocol (1), session, cwd, model, url (null: the model is in this process), mode, ctx (the window's tokens), commands:
//            [{name, desc}]. The first line. If the agent cannot start, an error entry follows it, then the exit (status 1, no bye)
//   add      i, kind, depth, text: a new transcript entry. i counts from 0, and again from 0 after clear; depth 1: a subagent's;
//            kind: user, text (markdown), think, tool ("Bash(ls)"), result, info, error, diff, warn, todo
//   tool     i, name, input: right after a tool entry, the call itself
//   append   i, text: more of entry i, as the model writes it;   set   i, text: the entry's new text
//   busy     label: what the agent is doing, null: nothing
//   context  used, out: tokens in the window, tokens written in the session
//   stats    tok_s, turn_s, branch: only what changed
//   todos    todos: the whole list, [{content, status, activeForm}]
//   ask      id, title, body, options, model (true: the model's work asks, not an operation of the user): the agent waits for choose.
//            The next add, busy or input says that the question is closed, also when nobody answered it
//   input    the agent waits for a prompt; text: a draft for the editor (after a rewind)
//   queued   texts: the prompts that wait for the end of the turn; back: the one that unqueue took out
//   mode     mode: it changed, to default, acceptEdits, plan or bypassPermissions
//   clear    the transcript is empty;   session   session: another one goes on from here (/clear, /resume)
//   files    files: the project's, relative to cwd
//   bye      session: the last line of a normal exit
//
// Operations, {"op": name, ...}
//   prompt     text: a prompt or a /command. While the agent is busy it waits: the prompts go with the results of the model's next
//              tool calls, or together when the turn ends if it makes none; a command waits for the end of the turn and goes alone. A picture or a PDF goes with it if the text has its absolute path (quoted when it has blanks), any file as @path
//   unqueue    takes the last waiting prompt back
//   interrupt  stops the reply or the tool, closes the question
//   choose     id, option (from 0; -1: none): the answer to ask; with another id it is ignored
//   mode       mode: sets it
//   rewind     back to before an earlier prompt: an ask follows. Ignored while busy
//   files      asks for the project's files
//   quit       saves the session and exits, as the end of stdin does; what still runs is stopped
#include "agent.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

enum { JOIN_MS = 30, NONE = INT_MIN };   // ms between two "append"; no choice yet
static int ifd, ofd = 1;    // ifd -1: the end of stdin was read
static int gone, ended;     // nobody reads the events any more; quit, or the end of stdin
static int idle, in_ops;    // json_input waits; an operation is being handled: a pump from inside (proc_run) must not take the next one
static sb in; static size_t seen;   // what came on stdin, and how much of it is known to have no line end
static jv queue = { .t = J_ARR }; static int q_new, q_told;   // it changed since the last "queued" event, which had q_told prompts
static int entries, is_busy, out_tok, asks, open_ask, choice;   // open_ask: the id that waits for its choice, 0 without one
static int mode; static char session[40], *branch;   // as the program knows them
static char *draft;
static struct { int i; sb s; double t; } app;   // streamed text of entry i that was not sent yet; t: when some was sent

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec * 1e3 + t.tv_nsec * 1e-6; }

// ---------------------------------------------------------------- stdin and stdout
static void fill(void) {   // what is there
    char t[65536]; ssize_t k = read(ifd, t, sizeof t);
    if (k > 0) sb_put(&in, t, k);
    else if (!k || (errno != EINTR && errno != EAGAIN)) ifd = -1;
}
static void put(const char *s, size_t n) {
    while (n && !gone) {
        // the program may be writing a long line itself: neither waits for the other. After the end of stdin it may not read either
        struct pollfd p[2] = { { ofd, POLLOUT, 0 }, { ifd, POLLIN, 0 } };
        if (!poll(p, 2, ifd < 0 ? 2000 : -1)) gone = 1;
        if (p[1].revents) fill();
        if (!p[0].revents) continue;
        ssize_t k = write(ofd, s, n < PIPE_BUF ? n : PIPE_BUF);   // as much as a pipe that is ready takes without waiting
        if (k > 0) s += k, n -= k;
        else if (errno != EINTR && errno != EAGAIN) gone = 1, ifd = -1;
    }
}
static int u8_len(const unsigned char *s) {   // of the UTF-8 character at s (NUL-terminated), 0: that is none
    int n = *s < 0x80 ? 1 : *s < 0xC2 ? 0 : *s < 0xE0 ? 2 : *s < 0xF0 ? 3 : *s < 0xF5 ? 4 : 0;
    for (int i = 1; i < n; i++) if ((s[i] & 0xC0) != 0x80) return 0;
    if ((*s == 0xE0 && s[1] < 0xA0) || (*s == 0xED && s[1] > 0x9F) || (*s == 0xF0 && s[1] < 0x90) || (*s == 0xF4 && s[1] > 0x8F)) return 0;   // too long, a surrogate, too large
    return n;
}
static jv event(const char *name) { jv e = jobj(); jset(&e, "ev", jstrv(name)); return e; }
static void line(jv e) {   // frees e. Bytes that are not UTF-8 become U+FFFD; what some readers take for a line end is escaped
    char *d = jdump(&e), *from = d; sb o = {0}; jfree(&e);
    for (char *s = d; *s; ) {
        int n = u8_len((unsigned char *)s);
        const char *x = !n ? "\\ufffd" : !strncmp(s, "\xC2\x85", 2) ? "\\u0085" : !strncmp(s, "\xE2\x80\xA8", 3) ? "\\u2028" : !strncmp(s, "\xE2\x80\xA9", 3) ? "\\u2029" : NULL;
        if (!n) n = 1;
        if (x) { sb_put(&o, from, s - from); sb_puts(&o, x); from = s + n; }
        s += n;
    }
    sb_puts(&o, from); sb_puts(&o, "\n");
    put(o.p, o.n);
    free(o.p); free(d);
}
static size_t whole(const char *s, size_t n) {   // without a last character whose other bytes are still to come
    size_t i = n; while (i && n - i < 3 && (s[i - 1] & 0xC0) == 0x80) i--;
    unsigned char c = i ? s[i - 1] : 0;
    return c >= 0xC0 && n - i + 1 < (c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2) ? i - 1 : n;
}
static void flush(int all) {
    size_t n = all ? app.s.n : whole(app.s.p, app.s.n);
    if (!n) return;
    jv e = event("append"); jset(&e, "i", jnumv(app.i)); jset(&e, "text", jstrn(app.s.p, n)); line(e);
    memmove(app.s.p, app.s.p + n, app.s.n - n); app.s.n -= n; app.t = now_ms();
}
static void sync_text_mode(void) {
    flush(0);
    if (C.mode == mode) return;
    mode = C.mode;
    jv e = event("mode"); jset(&e, "mode", jstrv(mode_name(mode))); line(e);
}
static void emit(jv e) { sync_text_mode(); line(e); }   // after what happened before it
static void emit_queue(const jv *back) {
    jv e = event("queued"); jset(&e, "texts", jcopy(&queue)); if (back) jset(&e, "back", jcopy(back));
    q_new = 0; q_told = queue.n; emit(e);
}

// ---------------------------------------------------------------- operations
static void do_op(const jv *o) {
    const char *op = jgets(o, "op"), *text = jgets(o, "text");
    if (!op) return;
    if (!strcmp(op, "prompt") && text && *text) { jappend(&queue, jstrv(text)); q_new = 1; }
    else if (!strcmp(op, "unqueue")) {
        jv back = {0}; int had = queue.n > 0; if (had) back = queue.a[--queue.n];
        emit_queue(had ? &back : NULL); jfree(&back);
    } else if (!strcmp(op, "interrupt")) { if (!idle) g_interrupt = 1; }
    else if (!strcmp(op, "choose")) { if (open_ask && jgeti(o, "id", 0) == open_ask) choice = jgeti(o, "option", -1); }
    else if (!strcmp(op, "mode")) { int m = mode_from_name(jgets(o, "mode")); if (m >= 0) C.mode = m; }
    else if (!strcmp(op, "rewind")) { if (idle) tui_rewind = 1; }
    else if (!strcmp(op, "files")) {
        char **f; int was = g_interrupt; g_interrupt = 0;   // which would stop rg
        jv l = jarr(); int n = project_files(&f); g_interrupt = was;
        for (int i = 0; i < n; i++) { jappend(&l, jstrv(f[i])); free(f[i]); }
        free(f);
        jv e = event("files"); jset(&e, "files", l); emit(e);
    } else if (!strcmp(op, "quit")) ended = 1;
}
static int next_op(void) {   // handles the next one if it has arrived whole; 0: it has not
    char *nl = in.n > seen ? memchr(in.p + seen, '\n', in.n - seen) : NULL; jv o;
    if (!nl) { seen = in.n; if (ifd < 0) ended = 1; return 0; }
    size_t n = nl - in.p;
    if (!jparse_all(in.p, n, &o)) { in_ops = 1; do_op(&o); in_ops = 0; jfree(&o); }   // put may add to in: from here on, no nl
    else if (n) fprintf(g_errf ? g_errf : stderr, "metalmoe_agent --json: not a JSON object: %.*s\n", n < 200 ? (int)n : 200, in.p);
    memmove(in.p, in.p + n + 1, in.n - n - 1); in.n -= n + 1; seen = 0;
    return 1;
}
static void arrive(int ms) {   // reads what is there; when nothing is, waits so long for it (-1: for ever)
    for (struct pollfd p = { ifd, POLLIN, 0 }; ifd >= 0 && poll(&p, 1, ms) > 0; ms = 0) fill();
}
void json_pump(void) {
    if (in_ops) return;
    arrive(0);
    while (next_op()) {}
    if (ended) g_interrupt = 1;   // at every pump: whatever else starts is stopped too
    if (q_new) emit_queue(NULL);
    if (C.mode != mode || now_ms() - app.t >= JOIN_MS) sync_text_mode();
}
// the first prompts together, or with commands the /command that comes first; NULL: none
static char *take(int commands) {
    sb s = {0}; int k = 0;
    for (int cmd = 0; k < queue.n && !cmd; k++) {
        cmd = is_command(queue.a[k].s);
        if (cmd && (k || !commands)) break;
        if (k) sb_puts(&s, "\n\n");
        sb_puts(&s, queue.a[k].s);
    }
    if (!k) return NULL;
    for (int i = 0; i < k; i++) jfree(&queue.a[i]);
    queue.n -= k; memmove(queue.a, queue.a + k, queue.n * sizeof *queue.a);
    if (queue.n || q_told) emit_queue(NULL); else q_new = 0;
    return s.p;
}
char *json_take_queued(void) { return take(0); }   // for the next turn of a /loop
char *json_input(void) {
    idle = 1;
    for (int told = 0; ; told = 1) {
        arrive(told ? -1 : 0);
        while (!queue.n && !tui_rewind && !ended && next_op()) {}   // what follows a prompt belongs to its turn
        if (queue.n || tui_rewind || ended) break;
        if (told) { sync_text_mode(); continue; }
        json_busy(NULL);
        jv e = event("input"); if (draft) jset(&e, "text", jstrv(draft));
        emit(e); free(draft); draft = NULL;
    }
    idle = 0;
    if (ended) { g_interrupt = 1; return NULL; }
    return tui_rewind ? xstrdup("") : take(1);
}
int json_choose(const char *title, const char *body, const char **opts, int n, int asked) {
    json_pump();   // after an interrupt there is no question any more
    if (!g_interrupt) {
        jv e = event("ask"), l = jarr(); for (int i = 0; i < n; i++) jappend(&l, jstrv(opts[i]));
        open_ask = ++asks; choice = NONE;
        jset(&e, "id", jnumv(open_ask)); jset(&e, "title", jstrv(title)); jset(&e, "body", jstrv(body)); jset(&e, "options", l); jset(&e, "model", jboolv(asked));
        emit(e);
        while (choice == NONE && !g_interrupt) { arrive(-1); json_pump(); }
    }
    int r = !g_interrupt && choice >= 0 && choice < n ? choice : -1;
    open_ask = g_interrupt = 0;
    return r;
}

// ---------------------------------------------------------------- events
void json_start(void) {
    ofd = fcntl(1, F_DUPFD_CLOEXEC, 3); dup2(2, 1);   // whatever else prints goes to stderr
    tui_active = 1;
}
void json_set_commands(const char **names, const char **descs, int n) {   // once, before anything else: hello
    jv e = event("hello"), l = jarr();
    for (int i = 0; i < n; i++) {
        jv c = jobj(); char *s = xasprintf("/%s", names[i]);
        jset(&c, "name", jstrv(s)); jset(&c, "desc", jstrv(descs[i])); jappend(&l, c); free(s);
    }
    mode = C.mode; snprintf(session, sizeof session, "%s", C.session_id);
    jset(&e, "protocol", jnumv(1)); jset(&e, "session", jstrv(session)); jset(&e, "cwd", jstrv(C.cwd)); jset(&e, "model", jstrv(C.model));
    jset(&e, "url", C.local ? (jv){0} : jstrv(C.base_url)); jset(&e, "mode", jstrv(mode_name(mode))); jset(&e, "ctx", jnumv(C.ctx)); jset(&e, "commands", l);
    emit(e);
}
int json_add(int kind, int depth, const char *s) {
    static const char *names[] = { [E_USER] = "user", [E_TEXT] = "text", [E_THINK] = "think", [E_TOOL] = "tool", [E_RESULT] = "result",
                                   [E_INFO] = "info", [E_ERROR] = "error", [E_DIFF] = "diff", [E_WARN] = "warn", [E_TODO] = "todo" };
    jv e = event("add"); jset(&e, "i", jnumv(entries)); jset(&e, "kind", jstrv(names[kind])); jset(&e, "depth", jnumv(depth)); jset(&e, "text", jstrv(s));
    emit(e);
    return entries++;
}
void json_tool(int i, const char *name, const jv *input) {
    jv e = event("tool"); jset(&e, "i", jnumv(i)); jset(&e, "name", jstrv(name)); jset(&e, "input", input ? jcopy(input) : jobj()); emit(e);
}
void json_append(int i, const char *s, size_t n) {
    if (i != app.i) { flush(1); app.i = i; }
    sb_put(&app.s, s, n);
    if (now_ms() - app.t >= JOIN_MS) flush(0);
}
void json_set(int i, const char *s) { jv e = event("set"); jset(&e, "i", jnumv(i)); jset(&e, "text", jstrv(s)); emit(e); }
void json_busy(const char *what) {
    if (!what && !is_busy) return;
    is_busy = what != NULL;
    jv e = event("busy"); jset(&e, "label", what ? jstrv(what) : (jv){0}); emit(e);
}
void json_tokens(int used, int out) { out_tok = out; jv e = event("context"); jset(&e, "used", jnumv(used)); jset(&e, "out", jnumv(out)); emit(e); }
void json_todos(const jv *t) { jv e = event("todos"); jset(&e, "todos", jcopy(t)); emit(e); }
static jv tenths(double x) { char t[32]; snprintf(t, sizeof t, "%.1f", x); jv v = jstrv(t); v.t = J_NUM; return v; }
void json_stats(double tps, double turn, const char *br) {
    jv e = event("stats");
    if (tps >= 0) jset(&e, "tok_s", tenths(tps));
    if (turn >= 0) jset(&e, "turn_s", tenths(turn));
    if (br && strcmp(br, branch ? branch : "")) { free(branch); branch = xstrdup(br); jset(&e, "branch", jstrv(br)); }
    if (e.n > 1) emit(e); else jfree(&e);
}
void json_clear(void) {
    emit(event("clear")); entries = 0; app.s.n = 0;
    if (strcmp(session, C.session_id)) {
        snprintf(session, sizeof session, "%s", C.session_id);
        jv e = event("session"); jset(&e, "session", jstrv(session)); emit(e);
    }
    json_tokens(0, out_tok);   // the next reply tells how many the new transcript has
}
void json_set_input(const char *s) { free(draft); draft = xstrdup(s); }
void json_bye(void) { jv e = event("bye"); jset(&e, "session", jstrv(C.session_id)); emit(e); }

// ---------------------------------------------------------------- self-test: the program's side of the pipes, no server
static int t_in, t_out; static sb t_buf;
static void t_op(const char *s) { for (size_t n = strlen(s); n; ) { ssize_t k = write(t_in, s, n); if (k <= 0) abort(); s += k; n -= k; } }
static int t_none(void) { struct pollfd p = { t_out, POLLIN, 0 }; return !t_buf.n && poll(&p, 1, 0) <= 0; }
static jv t_ev(const char *name) {   // the next event, J_NULL unless it is this one and a line of valid UTF-8
    char t[65536], *nl; jv v = {0}; struct pollfd p = { t_out, POLLIN, 0 };
    while (!(nl = t_buf.n ? memchr(t_buf.p, '\n', t_buf.n) : NULL)) {
        ssize_t k = poll(&p, 1, 5000) > 0 ? read(t_out, t, sizeof t) : 0;
        if (k <= 0) return v;
        sb_put(&t_buf, t, k);
    }
    size_t n = nl - t_buf.p; int ok = 1; *nl = 0;
    for (char *s = t_buf.p; *s; ) { int l = u8_len((unsigned char *)s); ok &= l && strncmp(s, "\xE2\x80\xA8", 3); s += l ? l : 1; }
    if (!ok || jparse_all(t_buf.p, n, &v) || !jgets(&v, "ev") || strcmp(jgets(&v, "ev"), name)) { fprintf(stderr, "  not \"%s\": %.300s\n", name, t_buf.p); jfree(&v); }
    memmove(t_buf.p, nl + 1, t_buf.n - n - 1); t_buf.n -= n + 1;
    return v;
}
static int t_is(const jv *o, const char *key, const char *want) { const char *s = jgets(o, key); return s && !strcmp(s, want); }
static int t_texts(const jv *o) { jv *l = jget(o, "texts"); return l ? l->n : -1; }
static void *t_answer(void *u) {   // to another question, then to this one
    jv v = t_ev("ask"); int id = jgeti(&v, "id", 0); char s[160]; jfree(&v);
    snprintf(s, sizeof s, "{\"op\": \"choose\", \"id\": %d, \"option\": 0}\n{\"op\": \"choose\", \"id\": %d, \"option\": 1}\n", id + 1, id);
    t_op(s); return u;
}
static void *t_esc(void *u) { jv v = t_ev("ask"); jfree(&v); t_op("{\"op\": \"interrupt\"}\n"); return u; }
static void *t_long(void *s) { t_op(s); jv v = t_ev("add"); jfree(&v); return NULL; }   // writes it all before it reads
int json_selftest(void) {
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL json: %s (%s:%d)\n", #c, __FILE__, __LINE__); f++; } } while (0)
    int f = 0, a[2], b[2], was = C.mode; pthread_t th; jv v; char *s;
    if (pipe(a) || pipe(b)) return 1;
    ifd = a[0]; t_in = a[1]; t_out = b[0]; ofd = b[1]; C.json = tui_active = 1;
    alarm(60);   // for a side that would wait for ever
    const char *cn[] = { "help" }, *cd[] = { "commands" }, *yn[] = { "Yes", "No" };
    json_set_commands(cn, cd, 1); v = t_ev("hello"); CHECK(t_is(&v, "session", C.session_id) && jget(&v, "commands")->n == 1 && t_is(jget(&v, "commands")->a, "name", "/help")); jfree(&v);
    // whatever the bytes are, a line of valid JSON
    CHECK(json_add(E_RESULT, 1, "\"\\\n\x01 \xff \xc3 \xed\xa0\xbd \xe2\x80\xa8 \xc3\xa8 \xf0\x9f") == 0);
    v = t_ev("add"); CHECK(t_is(&v, "kind", "result") && t_is(&v, "text", "\"\\\n\x01 \xef\xbf\xbd \xef\xbf\xbd \xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd \xe2\x80\xa8 \xc3\xa8 \xef\xbf\xbd\xef\xbf\xbd")); jfree(&v);
    // streamed pieces go out together, before the next event, and a character cut in two waits for its other half
    app.t = now_ms() + 1e9; json_append(0, "a\xc3", 2); json_append(0, "\xa8 ", 2); json_append(0, "b\xe2\x82", 3); json_busy("Thinking");
    v = t_ev("append"); CHECK(t_is(&v, "text", "a\xc3\xa8 b")); jfree(&v); v = t_ev("busy"); CHECK(t_is(&v, "label", "Thinking")); jfree(&v);
    app.t = 0; json_append(0, "\xac", 1); v = t_ev("append"); CHECK(t_is(&v, "text", "\xe2\x82\xac")); jfree(&v);
    // the mode, whoever changes it, before what follows; only the figures that changed
    C.mode = MODE_PLAN; json_busy(NULL); v = t_ev("mode"); CHECK(t_is(&v, "mode", "plan")); jfree(&v); v = t_ev("busy"); CHECK(jget(&v, "label") && jget(&v, "label")->t == J_NULL); jfree(&v);
    t_op("{\"op\": \"mode\", \"mode\": \"default\"}\n"); json_pump(); v = t_ev("mode"); CHECK(t_is(&v, "mode", "default") && C.mode == MODE_DEFAULT); jfree(&v);
    json_stats(41.26, -1, "main"); v = t_ev("stats"); CHECK(v.n == 3 && !strcmp(jget(&v, "tok_s")->s, "41.3") && t_is(&v, "branch", "main")); jfree(&v);
    json_stats(-1, -1, "main"); CHECK(t_none());
    // a line that arrives in two parts, an operation from the future; the queue: prompts together, a command alone, the last one back
    t_op("{\"op\": \"prompt\", \"te"); json_pump(); CHECK(t_none());
    t_op("xt\": \"one\"}\n{\"op\": \"later\"}\n{\"op\": \"prompt\", \"text\": \"two\"}\n{\"op\": \"prompt\", \"text\": \"/compact\"}\n{\"op\": \"prompt\", \"text\": \"three\"}\n");
    json_pump(); v = t_ev("queued"); CHECK(t_texts(&v) == 4); jfree(&v);
    t_op("{\"op\": \"unqueue\"}\n"); json_pump(); v = t_ev("queued"); CHECK(t_texts(&v) == 3 && t_is(&v, "back", "three")); jfree(&v);
    s = json_take_queued(); CHECK(s && !strcmp(s, "one\n\ntwo")); free(s); v = t_ev("queued"); CHECK(t_texts(&v) == 1); jfree(&v);
    CHECK(!json_take_queued() && t_none());
    s = json_input(); CHECK(s && !strcmp(s, "/compact")); free(s); v = t_ev("queued"); CHECK(t_texts(&v) == 0); jfree(&v);
    t_op("{\"op\": \"interrupt\"}\n{\"op\": \"prompt\", \"text\": \"now\"}\n"); s = json_input(); CHECK(s && !strcmp(s, "now") && !g_interrupt && t_none()); free(s);
    // questions
    pthread_create(&th, NULL, t_answer, NULL); CHECK(json_choose("?", NULL, yn, 2, 1) == 1); pthread_join(th, NULL);
    pthread_create(&th, NULL, t_esc, NULL); CHECK(json_choose("?", NULL, yn, 2, 1) == -1 && !g_interrupt); pthread_join(th, NULL);
    // both sides write more than a pipe holds
    sb l = {0}; sb_puts(&l, "{\"op\": \"prompt\", \"text\": \""); for (int i = 0; i < 40000; i++) sb_puts(&l, "0123456789"); sb_puts(&l, "\"}\n");
    pthread_create(&th, NULL, t_long, l.p); usleep(20000); json_add(E_RESULT, 0, l.p); pthread_join(th, NULL); arrive(0);
    CHECK(next_op() && queue.n == 1 && queue.a[0].len == 400000); free(l.p); free(take(0));
    // the end of stdin, after what came before it
    t_op("{\"op\": \"prompt\", \"text\": \"last\"}\n"); close(t_in); s = json_input(); CHECK(s && !strcmp(s, "last") && !g_interrupt); free(s);
    json_pump(); CHECK(g_interrupt); CHECK(!json_input());
    alarm(0); close(a[0]); close(b[0]); close(b[1]);
    ifd = ended = C.json = tui_active = g_interrupt = 0; ofd = 1; C.mode = was;
    return f;
#undef CHECK
}
