// Anthropic Messages API on the Metal engine, for Claude Code: ANTHROPIC_BASE_URL=http://127.0.0.1:PORT.
// usage: metalmoe_server model-00001.gguf [mtp.gguf | mtp.safetensors] [-p port] [-c n_ctx|auto] [-t temp] [-e off|low|high|xhigh] [-w searxng_url]
//                    [-s snapshot_dir] [-k api_key (default $METALMOE_KEY)] [-n workers] [-v mmproj.gguf]
//        metalmoe_server --selftest   (template rendering and tool-call parsing, no model)
// POST /v1/messages (stream or not) and /v1/messages/count_tokens. One request at a time: others wait in the listen
// queue. The prompt follows the GGUF's chat template; tool calls use its XML format and come back as tool_use blocks.
// The web search server tool (Claude Code's WebSearch) runs here, on a SearXNG instance (-w): the model calls it,
// the results go back to it as a tool turn and to the client as web_search_tool_result blocks, and it goes on.
// Prompt cache: the engine keeps the last conversation, and a request that extends it evaluates only the new tokens. The
// prompt is compared as text: the reply keeps the tokens the model wrote, also when rendering it again splits it in others.
// Checkpoints at message boundaries (the last at the end of the prompt) rewind a history changed after them. The last
// NSTASH long prefixes are kept with their K/V rows: conversations left for another one (STASH_MIN tokens or more: Claude
// Code's short side requests do not cost the main one its prefill) and the system prompt with the tools (SYS_MIN), also on
// disk with -s (a new session, even after a restart, starts after it; one in another project after the part that names no
// folder).
// The model is Qwen4 (metalmoe), Muse Glimmer, Mistral 5 or Inkling 2 (inkling2_loop), told apart by the GGUF's
// architecture; each has its own template and output format. For speculative decoding Inkling takes its DSpark drafter
// (Inkling-2-Mini's mtp.safetensors) in place of the MTP GGUF; Glimmer takes no file (n-gram drafts).
#include "metalmoe.h"
#include "inkling2.h"
#include "ink2_dspark.h"
#include "glimmer.h"
#include "mistral5.h"
#include "gpu_params.h"
#include "vision.h"
#include "json.h"
#include "mac.h"
#include <arpa/inet.h>
#include <curl/curl.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

enum { NSTASH = 3, STASH_MIN = 4096, SYS_MIN = 1024, PREFILL_CHUNK = 8192, NCK = 6, CK_GAP = 2048, DISK_KEEP = 6, MAX_CALLS = 64 };

// ---------- prompt: the chat template, as tokens ----------
// Template text is tokenized with control tokens recognized, message data without (a file that contains <|im_end|>
// stays text). r.text keeps the whole prompt as text (the self-test compares it with the Jinja rendering).
// sys_end: tokens before the messages; share: of these, the ones that every project has (0: not known); bnd[nb]: token counts
// at the end of each message
// im[nim]: the images (-v), their pixels and the token where their cells start. The cells hold keys < 0 instead of the
// image_pad id ([IMG] for Mistral 5), one per cell and image content, so that the prompt cache tells images apart;
// eng_tokens gives the engine's ids.
typedef struct { uint8_t *rgb; int w, h, nx, ny, at; } rimg;
typedef struct { const tokenizer *t; sb text, pend; int special; int32_t *tok; int n, cap, sys_end, share, *bnd, nb; rimg *im; int nim; } rnd;

static void flush(rnd *r) {
    if (!r->pend.n) return;
    if (r->t) {
        if (r->n + (int)r->pend.n + 1 > r->cap) {
            r->cap = 2 * (r->n + (int)r->pend.n + 1);
            if (!(r->tok = realloc(r->tok, r->cap * sizeof *r->tok))) abort();
        }
        r->n += tok_encode(r->t, r->pend.p, (int)r->pend.n, r->tok + r->n, r->cap - r->n, r->special);
    }
    r->pend.n = 0;
}
static void emit(rnd *r, const char *s, size_t n, int special) {
    if (!n) return;
    sb_put(&r->text, s, n);
    if (special != r->special) flush(r), r->special = special;
    sb_put(&r->pend, s, n);
}
static void ctl(rnd *r, const char *s) { emit(r, s, strlen(s), 1); }
static void dat(rnd *r, const char *s, size_t n) { emit(r, s, n, 0); }
static void dat_trim(rnd *r, const char *s, size_t n) {
    while (n && strchr(" \t\n\r\v\f", *s)) s++, n--;
    while (n && strchr(" \t\n\r\v\f", s[n - 1])) n--;
    dat(r, s, n);
}

// text of a content value (string or blocks); blocks joined by a blank line, media the model cannot see named
static void content_text(const jv *c, sb *out) {
    if (!c) return;
    if (c->t == J_STR) { sb_put(out, c->s, c->len); return; }
    if (c->t != J_ARR) return;
    for (int i = 0; i < c->n; i++) {
        const char *ty = jgets(&c->a[i], "type"), *s = NULL;
        if (!ty) continue;
        if (!strcmp(ty, "text")) s = jgets(&c->a[i], "text");
        else if (!strcmp(ty, "image")) s = "[image omitted]";
        else if (!strcmp(ty, "document")) s = "[document omitted]";
        if (!s || !*s) continue;
        if (out->n) sb_puts(out, "\n\n");
        sb_puts(out, s);
    }
}

// the system prompt's text, blocks joined by a blank line; Claude Code's billing header changes per request: it would
// break the prompt cache
static void sys_text(const jv *sys, sb *s) {
    if (!sys || sys->t != J_ARR) { content_text(sys, s); return; }
    for (int i = 0; i < sys->n; i++) {
        const char *x = jgets(&sys->a[i], "text");
        if (!x || !*x || !strncmp(x, "x-anthropic-billing-header", 26)) continue;
        if (s->n) sb_puts(s, "\n\n");
        sb_puts(s, x);
    }
}

// where the first line that names the user's home folder starts, 0 without one
static size_t home_line(const char *s, const char *home) {
    const char *h = home && home[0] == '/' && home[1] ? strstr(s, home) : NULL;
    while (h && h > s && h[-1] != '\n') h--;
    return h ? h - s : 0;
}
// the system text of a template that has the tools before it: Claude Code's differs between projects from its memory folder on
static void sys_dat(rnd *r, const sb *s) {
    size_t k = home_line(s->p, getenv("HOME"));   // a line's start: the tokens stay the same
    dat(r, s->p, k); flush(r); r->share = r->n;
    dat(r, s->p + k, s->n - k);
}

// The calls written here, with their input as the model put it: Claude Code sends an Edit back with its members in another
// order and "replace_all": false added, and other text would be evaluated again
enum { NWROTE = 4096 };   // more than a conversation holds: a call that leaves the table costs what follows it
static struct { char id[32]; jv in; } wrote[NWROTE];
static int nwrote;
static void wrote_add(const char *id, const sb *in) {
    int k = nwrote++ % NWROTE;
    jfree(&wrote[k].in);
    snprintf(wrote[k].id, sizeof wrote[k].id, "%s", jparse_all(in->p, in->n, &wrote[k].in) ? "" : id);
}
static int same_json(const jv *a, const jv *b) {
    sb x = {0}, y = {0};
    jw(&x, a); jw(&y, b);
    int r = x.n == y.n && !memcmp(x.p, y.p, x.n);
    free(x.p); free(y.p);
    return r;
}
// the input of a tool_use block: the model's own when the client's has the same members, and besides them only false or null
static const jv *past_input(const jv *blk) {
    static int next;   // a conversation's calls follow one another in the table
    const jv *in = jget(blk, "input"), *w = NULL; const char *id = jgets(blk, "id");
    for (int i = 0; id && *id && i < NWROTE && !w; i++) {
        int k = (next + i) % NWROTE;
        if (!strcmp(wrote[k].id, id)) w = &wrote[k].in, next = k + 1;
    }
    if (!w || w->t != J_OBJ || !in || in->t != J_OBJ) return in;
    for (int i = 0; i < w->n; i++) { const jv *v = jget(in, w->k[i]); if (!v || !same_json(v, &w->a[i])) return in; }
    for (int i = 0; i < in->n; i++) if (in->a[i].t != J_FALSE && in->a[i].t != J_NULL && !jget(w, in->k[i])) return in;
    return w;
}

static void user_turn(rnd *r, sb *u, int *open) {
    if (!u->n && !*open) return;
    if (!*open) ctl(r, "<|im_start|>user\n");
    dat(r, u->p, u->n); ctl(r, "<|im_end|>\n");
    u->n = 0; *open = 0;
}

// ---------- images (-v mmproj) ----------
static const char *g_mmproj;   // set: image blocks go to the model (the front process only sizes them)
static vit *g_vit;             // the encoder, on the engine's GPU
static uint64_t fnv(const void *p, size_t n);
static uint8_t *b64(const char *s, size_t n, size_t *out) {
    uint8_t *o = malloc(n / 4 * 3 + 3);
    uint32_t acc = 0; int bits = 0; size_t k = 0;
    for (size_t i = 0; o && i < n; i++) {
        const char c = s[i], *q = strchr("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", c);
        if (c == '=') break;
        if (!q || !c) continue;   // line breaks and spaces
        acc = acc << 6 | (uint32_t)(q - "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"); bits += 6;
        if (bits >= 8) bits -= 8, o[k++] = (uint8_t)(acc >> bits);
    }
    *out = k;
    return o;
}
// A content value's documents (Claude Code sends a PDF it reads this way) as the text and image blocks the templates know, also
// inside tool results. What cannot be read stays and is named in the text.
static void expand_docs(jv *c) {
    for (int i = 0; c && c->t == J_ARR && i < c->n; i++) {
        jv *b = &c->a[i], *src = jget(b, "source"), *data = jget(src, "data"), x;
        const char *ty = jgets(b, "type"), *st = jgets(src, "type");
        if (ty && !strcmp(ty, "tool_result")) expand_docs(jget(b, "content"));
        if (!ty || strcmp(ty, "document") || !st || !data || data->t != J_STR) continue;
        sb o = {0}; int N = 0;
        if (!strcmp(st, "text")) { sb_puts(&o, "[{\"type\": \"text\", \"text\": "); jw_str(&o, data->s, data->len); sb_puts(&o, "}]"); N = 1; }
        else if (!strcmp(st, "base64")) { size_t n; uint8_t *p = b64(data->s, data->len, &n); N = p ? pdf_blocks(p, n, 1, 0, g_mmproj != NULL, &o) : 0; free(p); }
        if (N > 0 && !jparse_all(o.p, o.n, &x)) {   // x's blocks in the place of b
            jv t = { .t = J_ARR };
            for (int k = 0; k < c->n - 1 + x.n; k++) *jpush(&t) = k < i ? c->a[k] : k < i + x.n ? x.a[k - i] : c->a[k - x.n + 1];
            i += x.n - 1;
            jfree(b); free(c->a); free(x.a); *c = t;
        }
        free(o.p);
    }
}
static int g_ink;    // the model is Inkling 2
static int g_glim;   // the model is Muse Glimmer
static int g_mi5;    // the model is Mistral 5
static const jv *b64_image(const jv *blk) {   // the data of an image block with a base64 source, else NULL
    const jv *src = jget(blk, "source"), *data = jget(src, "data");
    const char *ty = jgets(blk, "type"), *st = jgets(src, "type");
    return g_mmproj && ty && !strcmp(ty, "image") && st && !strcmp(st, "base64") && data && data->t == J_STR ? data : NULL;
}
// How the model's prompts hold a picture: what opens it, its cells, what is between two rows of them, what closes it
typedef struct { const char *open, *cell, *row, *close; } marks;
static marks image_marks(void) {
    return g_mi5 ? (marks){ "", "[IMG]", "[IMG_BREAK]", "[IMG_END]" } : g_ink ? (marks){ "<|content_image|>", "<|unused_200054|>", NULL, "" } :
           g_glim ? (marks){ "<|image_start|>", "<|patch|>", NULL, "<|image_end|>" } : (marks){ "<|vision_start|>", "<|image_pad|>", NULL, "<|vision_end|>" };
}
// Such a block between its marks, one keyed cell per token of its grid. 0 if it is not one (or cannot be decoded): the caller
// names it in the text.
static int image_tokens(rnd *r, const jv *blk) {
    const jv *data = b64_image(blk);
    const marks mk = image_marks();
    if (!data) return 0;
    if (!r->t) { ctl(r, mk.open); ctl(r, mk.cell); ctl(r, mk.close); return 1; }   // the self-tests of the templates: one cell
    size_t len; int w, h;
    uint8_t *bytes = b64(data->s, data->len, &len), *rgb = bytes ? vision_decode(bytes, len, &w, &h) : NULL;
    free(bytes);
    if (!rgb) return 0;
    rimg im = { .rgb = rgb, .w = w, .h = h };
    vit_size(g_mi5 ? VIT_MISTRAL5 : g_ink ? VIT_INKLING2 : g_glim ? VIT_GLIMMER : VIT_QWEN4, w, h, &im.nx, &im.ny);
    uint64_t key = fnv(data->s, data->len);
    ctl(r, mk.open);
    flush(r);
    sb_puts(&r->text, mk.cell);
    int n = im.nx * im.ny, need = r->n + n + im.ny + 1;
    if (need > r->cap) { r->cap = 2 * need; if (!(r->tok = realloc(r->tok, r->cap * sizeof *r->tok))) abort(); }
    im.at = r->n;
    for (int i = 0; i < n; i++) {
        r->tok[r->n++] = -1 - (int32_t)((key + (uint64_t)i * 0x9E3779B97F4A7C15ULL) >> 34);
        if (mk.row && (i + 1) % im.nx == 0 && i + 1 < n) r->tok[r->n++] = tok_find(r->t, mk.row);
    }
    ctl(r, mk.close);
    if (!(r->im = realloc(r->im, (r->nim + 1) * sizeof *r->im))) abort();
    r->im[r->nim++] = im;
    return 1;
}
// the engine's tokens: keyed image cells -> the token of a cell
static int32_t *eng_tokens(const rnd *r) {
    int32_t *e = malloc((r->n + 1) * sizeof *e), pad = tok_find(r->t, image_marks().cell);
    if (!e) abort();
    for (int i = 0; i < r->n; i++) e[i] = r->tok[i] < 0 ? pad : r->tok[i];
    return e;
}
static void rnd_free(rnd *r) {
    for (int i = 0; i < r->nim; i++) free(r->im[i].rgb);
    free(r->im); free(r->text.p); free(r->pend.p); free(r->tok); free(r->bnd);
}
// a content value into turn text u, images in place: the text so far is written first, after the turn's opening hdr
static void content_blocks(rnd *r, const jv *c, sb *u, const char *hdr, int *open) {
    for (int i = 0; c && c->t == J_ARR && i < c->n; i++) {
        const char *ty = jgets(&c->a[i], "type");
        if (r->t && ty && !strcmp(ty, "image") && g_mmproj) {
            if (!*open) ctl(r, hdr), *open = 1;
            dat(r, u->p, u->n); u->n = 0;
            if (image_tokens(r, &c->a[i])) continue;
        }
        jv one = { .t = J_ARR, .n = 1, .a = &c->a[i] };
        content_text(&one, u);
    }
    if (!c || c->t != J_ARR) content_text(c, u);
}

// the web search server tool of a request, when a SearXNG instance is configured
static const char *g_searx;
static const jv *web_tool(const jv *tools) {
    for (int i = 0; g_searx && tools && tools->t == J_ARR && i < tools->n; i++) {
        const char *ty = jgets(&tools->a[i], "type");
        if (ty && !strncmp(ty, "web_search", 10) && jgets(&tools->a[i], "name")) return &tools->a[i];
    }
    return NULL;
}

static void render_ink(rnd *r, const jv *req, const char *effort);
static void render_glim(rnd *r, const jv *req, const char *effort);
static void render_mi5(rnd *r, const jv *req, const char *effort);
static void render(rnd *r, const jv *req, const char *effort) {
    if (g_ink) { render_ink(r, req, effort); return; }
    if (g_glim) { render_glim(r, req, effort); return; }
    if (g_mi5) { render_mi5(r, req, effort); return; }
    const jv *tools = jget(req, "tools"), *msgs = jget(req, "messages"), *sys = jget(req, "system");
    ctl(r, "<|im_start|>system\nReasoning effort is set to "); ctl(r, effort); ctl(r, ".");
    int nt = 0;
    for (int i = 0; tools && tools->t == J_ARR && i < tools->n; i++) {
        const jv *t = &tools->a[i], *schema = jget(t, "input_schema");
        const char *name = jgets(t, "name"), *desc = jgets(t, "description");
        if (!name || (!schema && t != web_tool(tools))) continue;   // other server tools: not here
        if (!nt++) ctl(r, "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                          "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        sb js = {0};
        sb_puts(&js, "{\"type\": \"function\", \"function\": {\"name\": "); jw_str(&js, name, strlen(name));
        if (desc) { sb_puts(&js, ", \"description\": "); jw_str(&js, desc, strlen(desc)); }
        if (!schema) sb_puts(&js, ", \"description\": \"Search the web. Returns the title, URL and a snippet of the top results.\", "
                              "\"parameters\": {\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"string\"}}, \"required\": [\"query\"]}}}");
        else { sb_puts(&js, ", \"parameters\": "); jw(&js, schema); sb_puts(&js, "}}"); }
        dat(r, js.p, js.n); ctl(r, "\n");
        free(js.p);
    }
    if (nt) ctl(r, "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n"
                   "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>");
    ctl(r, "<|im_end|>\n");
    sb s = {0};
    sys_text(sys, &s);
    if (s.n) { ctl(r, "<|im_start|>system\n"); sys_dat(r, &s); ctl(r, "<|im_end|>\n"); }
    free(s.p);
    flush(r); r->sys_end = r->n;

    for (int i = 0; msgs && msgs->t == J_ARR && i < msgs->n; i++) {
        if (i) { flush(r); if (!(r->bnd = realloc(r->bnd, (r->nb + 1) * sizeof *r->bnd))) abort(); r->bnd[r->nb++] = r->n; }
        const jv *msg = &msgs->a[i], *c = jget(msg, "content");
        const char *role = jgets(msg, "role");
        if (!role) continue;
        if (!strcmp(role, "user")) {   // tool_result blocks become tool turns, the rest user turns, in block order
            sb u = {0}; int open = 0;
            if (c && c->t == J_ARR) {
                for (int b = 0; b < c->n; b++) {
                    const char *ty = jgets(&c->a[b], "type");
                    if (ty && !strcmp(ty, "tool_result")) {
                        user_turn(r, &u, &open);
                        sb t = {0}; int topen = 0;
                        content_blocks(r, jget(&c->a[b], "content"), &t, "<|im_start|>tool\n", &topen);
                        if (!topen) ctl(r, "<|im_start|>tool\n");
                        dat(r, t.p, t.n); ctl(r, "\n<|im_end|>\n");
                        free(t.p);
                    } else {
                        jv one = { .t = J_ARR, .n = 1, .a = &c->a[b] };
                        content_blocks(r, &one, &u, "<|im_start|>user\n", &open);
                    }
                }
            } else content_text(c, &u);
            user_turn(r, &u, &open);
            free(u.p);
        } else if (!strcmp(role, "system") || !strcmp(role, "developer")) {   // Claude Code's hook and budget notes
            sb u = {0};
            content_text(c, &u);
            if (u.n) { ctl(r, "<|im_start|>system\n"); dat(r, u.p, u.n); ctl(r, "<|im_end|>\n"); }
            free(u.p);
        } else if (!strcmp(role, "assistant")) {
            sb think = {0}, text = {0};
            if (c && c->t == J_ARR) {
                for (int b = 0; b < c->n; b++) {
                    const char *ty = jgets(&c->a[b], "type");
                    const char *th = ty && !strcmp(ty, "thinking") ? jgets(&c->a[b], "thinking") : NULL;
                    if (th) { if (think.n) sb_puts(&think, "\n\n"); sb_puts(&think, th); }
                    else if (ty && !strcmp(ty, "text")) { jv one = { .t = J_ARR, .n = 1, .a = &c->a[b] }; content_text(&one, &text); }
                }
            } else content_text(c, &text);
            ctl(r, "<|im_start|>assistant\n<think>"); dat_trim(r, think.p, think.n); ctl(r, "</think>");
            dat_trim(r, text.p, text.n);
            for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
                const jv *blk = &c->a[b], *in = past_input(blk);
                const char *ty = jgets(blk, "type"), *name = jgets(blk, "name");
                if (!ty || strcmp(ty, "tool_use") || !name) continue;
                ctl(r, "<tool_call>\n<function="); dat(r, name, strlen(name)); ctl(r, ">\n");
                for (int k = 0; in && in->t == J_OBJ && k < in->n; k++) {
                    ctl(r, "<parameter="); dat(r, in->k[k], strlen(in->k[k])); ctl(r, ">\n");
                    if (in->a[k].t == J_STR) dat(r, in->a[k].s, in->a[k].len);
                    else { sb js = {0}; jw(&js, &in->a[k]); dat(r, js.p, js.n); free(js.p); }
                    ctl(r, "\n</parameter>\n");
                }
                ctl(r, "</function>\n</tool_call>");
            }
            ctl(r, "<|im_end|>\n");
            free(think.p); free(text.p);
        }
    }
    ctl(r, "<|im_start|>assistant\n<think>");
    if (!strcmp(effort, "off")) ctl(r, "</think>");
    flush(r);
}

// Inkling 2's template (the GGUF's tokenizer.chat_template, OpenAI-form messages): the tool specs as one system
// message of sorted compact JSON; then the system prompt; the thinking-effort line before the first other message;
// every content part its own <|message_ROLE|>[name]<|content_KIND|>...<|end_message|>; an assistant turn as its
// reasoning, its text parts, its tool calls ({"name":..,"args":{sorted keys}}), then <|content_model_end_sampling|>.
// The template has no generation prompt: <|message_model|> is added here (the model writes it first anyway).
static void ink_part(rnd *r, const char *role, const char *name, const char *kind, const char *s, size_t n) {
    ctl(r, role);
    if (name) dat(r, name, strlen(name));
    ctl(r, kind); dat(r, s, n); ctl(r, "<|end_message|>");
}
static void ink_effort(rnd *r, const char *effort, int *done) {
    if (*done) return;
    *done = 1;
    const char *num = !strcmp(effort, "off") ? "0" : !strcmp(effort, "low") ? "0.2" : !strcmp(effort, "xhigh") ? "0.99" : "0.9";
    ctl(r, "<|message_system|><|content_text|>Thinking effort level: "); ctl(r, num); ctl(r, "<|end_message|>");
}
// the name of the tool_use with this id in the messages before message `upto`
static const char *ink_tool_name(const jv *msgs, int upto, const char *id) {
    for (int i = upto - 1; id && i >= 0; i--) {
        const jv *c = jget(&msgs->a[i], "content");
        for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
            const char *ty = jgets(&c->a[b], "type"), *bid = jgets(&c->a[b], "id");
            if (ty && !strcmp(ty, "tool_use") && bid && !strcmp(bid, id)) return jgets(&c->a[b], "name");
        }
    }
    return NULL;
}
// content parts of role: a string is one part, blocks one each (text, images; media the model cannot see named)
static void ink_parts(rnd *r, const char *role, const char *name, const jv *c) {
    if (c && c->t == J_STR) { ink_part(r, role, name, "<|content_text|>", c->s, c->len); return; }
    for (int i = 0; c && c->t == J_ARR && i < c->n; i++) {
        const char *ty = jgets(&c->a[i], "type"), *s = NULL;
        if (!ty) continue;
        if (!strcmp(ty, "text")) s = jgets(&c->a[i], "text");
        else if (!strcmp(ty, "image")) {
            ctl(r, role);
            if (name) dat(r, name, strlen(name));
            if (!image_tokens(r, &c->a[i])) ctl(r, "<|content_text|>"), dat(r, "[image omitted]", 15);
            ctl(r, "<|end_message|>");
        } else if (!strcmp(ty, "document")) s = "[document omitted]";
        if (s) ink_part(r, role, name, "<|content_text|>", s, strlen(s));
    }
}
static void render_ink(rnd *r, const jv *req, const char *effort) {
    const jv *tools = jget(req, "tools"), *msgs = jget(req, "messages"), *sys = jget(req, "system");
    sb js = {0};
    int nt = 0, eff = 0;
    for (int i = 0; tools && tools->t == J_ARR && i < tools->n; i++) {
        const jv *t = &tools->a[i], *schema = jget(t, "input_schema");
        const char *name = jgets(t, "name"), *desc = jgets(t, "description");
        if (!name || (!schema && t != web_tool(tools))) continue;   // other server tools: not here
        if (!schema && (!desc || !*desc)) desc = "Search the web. Returns the title, URL and a snippet of the top results.";
        sb_puts(&js, nt++ ? ",{\"description\":" : "[{\"description\":"); jw_str(&js, desc ? desc : "", desc ? strlen(desc) : 0);
        sb_puts(&js, ",\"name\":"); jw_str(&js, name, strlen(name));
        sb_puts(&js, ",\"parameters\":");
        if (schema) jw_c(&js, schema, 1);
        else sb_puts(&js, "{\"properties\":{\"query\":{\"type\":\"string\"}},\"required\":[\"query\"],\"type\":\"object\"}");
        sb_puts(&js, ",\"type\":\"function\"}");
    }
    if (nt) { sb_puts(&js, "]"); ctl(r, "<|message_system|>"); dat(r, "tool_declare", 12); ctl(r, "<|content_xml|>"); dat(r, js.p, js.n); ctl(r, "<|end_message|>"); }
    free(js.p);
    sb s = {0};
    sys_text(sys, &s);
    if (s.n) { ctl(r, "<|message_system|><|content_text|>"); sys_dat(r, &s); ctl(r, "<|end_message|>"); }
    free(s.p);
    flush(r); r->sys_end = r->n;

    for (int i = 0; msgs && msgs->t == J_ARR && i < msgs->n; i++) {
        if (i) { flush(r); if (!(r->bnd = realloc(r->bnd, (r->nb + 1) * sizeof *r->bnd))) abort(); r->bnd[r->nb++] = r->n; }
        const jv *msg = &msgs->a[i], *c = jget(msg, "content");
        const char *role = jgets(msg, "role");
        if (!role) continue;
        if (!strcmp(role, "system") || !strcmp(role, "developer")) {   // Claude Code's hook and budget notes
            sb u = {0};
            content_text(c, &u);
            if (u.n) ink_part(r, "<|message_system|>", NULL, "<|content_text|>", u.p, u.n);
            free(u.p);
            continue;
        }
        ink_effort(r, effort, &eff);
        if (!strcmp(role, "user")) {   // tool_result blocks become tool messages, in block order
            if (!c || c->t != J_ARR) { ink_parts(r, "<|message_user|>", NULL, c); continue; }
            for (int b = 0; b < c->n; b++) {
                const char *ty = jgets(&c->a[b], "type");
                if (ty && !strcmp(ty, "tool_result")) {
                    const jv *tc = jget(&c->a[b], "content");
                    const char *name = ink_tool_name(msgs, i, jgets(&c->a[b], "tool_use_id"));
                    if (!tc || (tc->t == J_ARR && !tc->n)) ink_part(r, "<|message_tool|>", name, "<|content_text|>", "", 0);
                    else ink_parts(r, "<|message_tool|>", name, tc);
                } else { jv one = { .t = J_ARR, .n = 1, .a = &c->a[b] }; ink_parts(r, "<|message_user|>", NULL, &one); }
            }
        } else if (!strcmp(role, "assistant")) {
            sb think = {0};
            for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
                const char *ty = jgets(&c->a[b], "type"), *th = ty && !strcmp(ty, "thinking") ? jgets(&c->a[b], "thinking") : NULL;
                if (th && *th) { if (think.n) sb_puts(&think, "\n\n"); sb_puts(&think, th); }
            }
            if (think.n) ink_part(r, "<|message_model|>", NULL, "<|content_thinking|>", think.p, think.n);
            free(think.p);
            if (c && c->t == J_STR) ink_parts(r, "<|message_model|>", NULL, c);
            for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
                const char *ty = jgets(&c->a[b], "type");
                if (ty && !strcmp(ty, "text")) { jv one = { .t = J_ARR, .n = 1, .a = &c->a[b] }; ink_parts(r, "<|message_model|>", NULL, &one); }
            }
            for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
                const jv *blk = &c->a[b], *in = past_input(blk);
                const char *ty = jgets(blk, "type"), *name = jgets(blk, "name");
                if (!ty || strcmp(ty, "tool_use") || !name) continue;
                sb a = {0};
                sb_puts(&a, "{\"name\":"); jw_str(&a, name, strlen(name)); sb_puts(&a, ",\"args\":{");
                jv args = in && in->t == J_OBJ ? *in : (jv){ .t = J_OBJ };
                int *ix = malloc((args.n + 1) * sizeof *ix);
                if (!ix) abort();
                for (int k = 0; k < args.n; k++) ix[k] = k;
                for (int k = 1; k < args.n; k++)
                    for (int j = k; j > 0 && strcmp(args.k[ix[j - 1]], args.k[ix[j]]) > 0; j--) { int x = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = x; }
                for (int k = 0; k < args.n; k++) {   // keys sorted, each value compact as given
                    if (k) sb_puts(&a, ",");
                    jw_str(&a, args.k[ix[k]], strlen(args.k[ix[k]])); sb_puts(&a, ":"); jw_c(&a, &args.a[ix[k]], 0);
                }
                sb_puts(&a, "}}");
                ink_part(r, "<|message_model|>", name, "<|content_invoke_tool_json|>", a.p, a.n);
                free(a.p); free(ix);
            }
            ctl(r, "<|content_model_end_sampling|>");
        }
    }
    ink_effort(r, effort, &eff);
    ctl(r, "<|message_model|>");
    flush(r);
}

// ---------- Muse Glimmer: the GGUF's chat template (messages <|start|>ROLE[ to=RECIPIENT]<|message|>...<|eot|>) ----------
// esc(): "<|" -> "< |", "<image>" / "<video>" broken, as the template neutralises caller text
static void glim_esc(sb *o, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '<' && i + 1 < n && s[i + 1] == '|') { sb_puts(o, "< |"); i++; continue; }
        if (s[i] == '<' && i + 7 <= n && (!memcmp(s + i, "<image>", 7) || !memcmp(s + i, "<video>", 7))) { sb_puts(o, "< "); continue; }
        sb_put(o, s + i, 1);
    }
}
static void glim_msg(rnd *r, const char *head, const char *s, size_t n, const char *end) {
    sb e = {0};
    glim_esc(&e, s, n);
    ctl(r, "<|start|>"); dat(r, head, strlen(head)); ctl(r, "<|message|>"); dat(r, e.p ? e.p : "", e.n); ctl(r, end);
    free(e.p);
}
// content as one text: text blocks joined, media named
static void glim_text(const jv *c, sb *o) {
    if (c && c->t == J_STR) { sb_put(o, c->s, c->len); return; }
    for (int i = 0; c && c->t == J_ARR && i < c->n; i++) {
        const char *ty = jgets(&c->a[i], "type"), *s = NULL;
        if (!ty) continue;
        if (!strcmp(ty, "text")) s = jgets(&c->a[i], "text");
        else if (!strcmp(ty, "image")) s = "[image omitted]";
        else if (!strcmp(ty, "document")) s = "[document omitted]";
        if (s) sb_puts(o, s);
    }
}
// a user message's content but for its tool results, or a tool result's: the text escaped, images in place
static void glim_content(rnd *r, const jv *c) {
    int whole = c && c->t == J_STR;
    for (int b = 0; c && b < (whole ? 1 : c->t == J_ARR ? c->n : 0); b++) {
        const char *ty = whole ? "text" : jgets(&c->a[b], "type");
        if (!ty || !strcmp(ty, "tool_result") || (!whole && image_tokens(r, &c->a[b]))) continue;
        jv one = { .t = J_ARR, .n = 1, .a = whole ? NULL : &c->a[b] };
        sb s = {0}, e = {0};
        glim_text(whole ? c : &one, &s); glim_esc(&e, s.p ? s.p : "", s.n); dat(r, e.p ? e.p : "", e.n);
        free(s.p); free(e.p);
    }
}
static int has_block(const jv *c, const char *type) {   // the content has a block of the type, or, NULL, one that is no tool result
    for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
        const char *ty = jgets(&c->a[b], "type"), *x = jgets(&c->a[b], "text");
        if (ty && (type ? !strcmp(ty, type) : strcmp(ty, "tool_result") && (strcmp(ty, "text") || (x && *x)))) return 1;
    }
    return !type && c && c->t == J_STR && c->len;
}
static void glim_attr(sb *o, const char *s) {   // esc_attr
    for (; *s; s++)
        if (*s == '&') sb_puts(o, "&amp;"); else if (*s == '"') sb_puts(o, "&quot;"); else if (*s == '\'') sb_puts(o, "&#39;");
        else if (*s == '<') sb_puts(o, "&lt;"); else if (*s == '>') sb_puts(o, "&gt;"); else if (*s == '\n' || *s == '\r') sb_puts(o, " ");
        else sb_put(o, s, 1);
}
static void render_glim(rnd *r, const jv *req, const char *effort) {
    const jv *tools = jget(req, "tools"), *msgs = jget(req, "messages"), *sys = jget(req, "system");
    sb s = {0}, in = {0};
    char date[16]; time_t now = time(NULL); strftime(date, sizeof date, "%Y-%m-%d", localtime(&now));
    sb_puts(&s, "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: ");
    sb_puts(&s, date); sb_puts(&s, ".");
    sys_text(sys, &in);
    if (in.n) { sb_puts(&s, "\n\n"); sb_put(&s, in.p, in.n); }
    const char *first = NULL;
    int nt = 0;
    for (int i = 0; tools && tools->t == J_ARR && i < tools->n; i++) {
        const jv *t = &tools->a[i], *schema = jget(t, "input_schema");
        const char *name = jgets(t, "name"), *desc = jgets(t, "description");
        if (!name || (!schema && t != web_tool(tools))) continue;   // other server tools: not here
        if (!schema && (!desc || !*desc)) desc = "Search the web. Returns the title, URL and a snippet of the top results.";
        if (!nt++) {
            sb_puts(&s, "\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n"
                        "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
                        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
                        "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
                        "Here are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas");
            first = name;
        }
        sb_puts(&s, "\n{\"name\": "); jw_str(&s, name, strlen(name));
        sb_puts(&s, ", \"description\": "); jw_str(&s, desc ? desc : "", desc ? strlen(desc) : 0);
        sb_puts(&s, ", \"parameters\": ");
        if (!schema) sb_puts(&s, "{\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"string\"}}, \"required\": [\"query\"], \"additionalProperties\": false}");
        else if (schema->t != J_OBJ || !schema->n) sb_puts(&s, "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}");
        else {
            sb p = {0};
            jw(&p, schema);
            if (!jget(schema, "additionalProperties")) { p.n--; sb_puts(&p, ", \"additionalProperties\": false}"); }
            sb_put(&s, p.p, p.n); free(p.p);
        }
        sb_puts(&s, "}");
    }
    if (nt) sb_puts(&s, "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
                        "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
                        "to=example_tool_name_1.example_function_name_1\n\n"
                        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
                        "to=example_tool_name_2.example_function_name_2\n\n"
                        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>\n\n"
                        "Tool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.");
    // reasoning_effort_map: low 8, medium 32, high 256, xhigh 512 (off: the lowest)
    sb_puts(&s, !strcmp(effort, "xhigh") ? "\n\nReasoning strength: 512." : !strcmp(effort, "high") ? "\n\nReasoning strength: 256." :
                !strcmp(effort, "medium") ? "\n\nReasoning strength: 32." : "\n\nReasoning strength: 8.");
    sb_puts(&s, "\n\nUse the appropriate recipient for each message:\n\n- \"self\": private reasoning and tool planning.\n"
                "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n");
    if (nt) sb_puts(&s, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
    sb_puts(&s, "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
                "\n# Valid recipients: \"self\", \"commentary\", ");
    if (nt) { sb_puts(&s, "\"[func_name] (e.g., "); sb_puts(&s, first); sb_puts(&s, ")\", "); }
    sb_puts(&s, "\"user\".");
    ctl(r, "<|begin_of_text|><|start|>system<|message|>"); dat(r, s.p, s.n); ctl(r, "<|eot|>");   // the template does not escape the system text
    free(s.p); free(in.p);
    flush(r); r->sys_end = r->n;

    for (int i = 0; msgs && msgs->t == J_ARR && i < msgs->n; i++) {
        if (i) { flush(r); if (!(r->bnd = realloc(r->bnd, (r->nb + 1) * sizeof *r->bnd))) abort(); r->bnd[r->nb++] = r->n; }
        const jv *msg = &msgs->a[i], *c = jget(msg, "content");
        const char *role = jgets(msg, "role");
        if (!role) continue;
        if (!strcmp(role, "system") || !strcmp(role, "developer")) {   // Claude Code's hook and budget notes
            sb u = {0}; content_text(c, &u);
            if (u.n) glim_msg(r, "system", u.p, u.n, "<|eot|>");
            free(u.p);
        } else if (!strcmp(role, "user")) {   // tool_result blocks become tool messages, the rest one user message
            for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
                const char *ty = jgets(&c->a[b], "type");
                if (!ty || strcmp(ty, "tool_result")) continue;
                const char *name = ink_tool_name(msgs, i, jgets(&c->a[b], "tool_use_id"));
                sb h = {0}, t = {0};
                sb_puts(&h, "tool "); sb_puts(&h, name ? name : "tool");
                sb_puts(&t, "<tool_output name=\""); glim_attr(&t, name ? name : "tool"); sb_puts(&t, "\">\n");
                ctl(r, "<|start|>"); dat(r, h.p, h.n); ctl(r, "<|message|>"); dat(r, t.p, t.n);
                glim_content(r, jget(&c->a[b], "content"));
                dat(r, "\n</tool_output>", 15); ctl(r, "<|eot|>");
                free(h.p); free(t.p);
            }
            if (has_block(c, NULL)) { ctl(r, "<|start|>"); dat(r, "user", 4); ctl(r, "<|message|>"); glim_content(r, c); ctl(r, "<|eot|>"); }
        } else if (!strcmp(role, "assistant")) {
            // the turn ends with <|eot|> unless the next message is the assistant's too
            const char *next = i + 1 < msgs->n ? jgets(&msgs->a[i + 1], "role") : NULL, *end = next && !strcmp(next, "assistant") ? "<|eom|>" : "<|eot|>";
            sb think = {0}, body = {0};
            int ncall = 0;
            for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
                const char *ty = jgets(&c->a[b], "type"), *th = ty && !strcmp(ty, "thinking") ? jgets(&c->a[b], "thinking") : NULL;
                if (th && *th) { if (think.n) sb_puts(&think, "\n\n"); sb_puts(&think, th); }
                if (ty && !strcmp(ty, "text")) { const char *x = jgets(&c->a[b], "text"); if (x) sb_puts(&body, x); }
                ncall += ty && !strcmp(ty, "tool_use") && jgets(&c->a[b], "name");
            }
            if (c && c->t == J_STR) sb_put(&body, c->s, c->len);
            if (think.n) glim_msg(r, "assistant to=self", think.p, think.n, "<|eom|>");
            if (ncall) {
                if (body.n) glim_msg(r, "assistant to=commentary", body.p, body.n, "<|eom|>");
                for (int b = 0, k = 0; b < c->n; b++) {
                    const jv *blk = &c->a[b], *args = past_input(blk);
                    const char *ty = jgets(blk, "type"), *name = jgets(blk, "name");
                    if (!ty || strcmp(ty, "tool_use") || !name) continue;
                    sb h = {0}, a = {0};
                    sb_puts(&h, "assistant to="); sb_puts(&h, name);
                    sb_puts(&a, "<atem:function_calls>\n<atem:invoke name=\""); glim_attr(&a, name); sb_puts(&a, "\">\n");
                    for (int j = 0; args && args->t == J_OBJ && j < args->n; j++) {
                        const jv *v = &args->a[j];
                        sb_puts(&a, "<atem:parameter name=\""); glim_attr(&a, args->k[j]); sb_puts(&a, "\">");
                        sb x = {0};
                        if (v->t == J_STR) sb_put(&x, v->s, v->len); else jw(&x, v);   // strings as is, the rest as JSON
                        glim_esc(&a, x.p ? x.p : "", x.n); free(x.p);
                        sb_puts(&a, "</atem:parameter>\n");
                    }
                    sb_puts(&a, "</atem:invoke>\n</atem:function_calls>");
                    ctl(r, "<|start|>"); dat(r, h.p, h.n); ctl(r, "<|message|>"); dat(r, a.p, a.n); ctl(r, ++k == ncall ? end : "<|eom|>");
                    free(h.p); free(a.p);
                }
            } else if (body.n || !think.n) glim_msg(r, "assistant to=user", body.p ? body.p : "", body.n, "<|eot|>");
            free(think.p); free(body.p);
        }
    }
    ctl(r, "<|start|>assistant");
    flush(r);
}

// ---------- Mistral 5: the GGUF's chat template ([INST] user [/INST] [THINK] reasoning [/THINK] text [TOOL_CALLS] ... </s>) ----------
// [/INST] and </s> are written when the turn's run of messages is over: messages in a row of one role are one turn.
static void mi5_close(rnd *r, int *turn, int next) {
    if (*turn && *turn != next) ctl(r, *turn == 1 ? "[/INST]" : "</s>");
    *turn = next;
}
static void mi5_result(rnd *r, const char *s, size_t n) { ctl(r, "[TOOL_RESULTS]"); dat(r, s, n); ctl(r, "[/TOOL_RESULTS]"); }
// a user turn's or a tool result's content, but for its tool_result blocks and the image front, written already: text joined, a blank
// line before it if the turn has some already (*text) and no image since, images in place
static void mi5_content(rnd *r, const jv *c, const jv *front, int *text) {
    int sep = *text, whole = c && c->t == J_STR;
    for (int b = 0; c && b < (whole ? 1 : c->t == J_ARR ? c->n : 0); b++) {
        const char *ty = whole ? "text" : jgets(&c->a[b], "type");
        if (!ty || !strcmp(ty, "tool_result") || (front && &c->a[b] == front)) continue;
        if (!whole && image_tokens(r, &c->a[b])) { sep = *text = 0; continue; }
        jv one = { .t = J_ARR, .n = 1, .a = whole ? NULL : &c->a[b] };
        sb s = {0}; glim_text(whole ? c : &one, &s);
        if (s.n) { if (sep) dat(r, "\n\n", 2); dat(r, s.p, s.n); sep = 0; *text = 1; }
        free(s.p);
    }
}
// the image that the template moves to the front of the user turn starting with message i: its only one, last, after some text
static const jv *mi5_front(const jv *msgs, int i) {
    const jv *im = NULL; int n = 0, text = 0;
    for (int j = i; j < msgs->n; j++) {
        const jv *c = jget(&msgs->a[j], "content"); const char *role = jgets(&msgs->a[j], "role");
        if (!role) continue;
        if (strcmp(role, "user") || (j > i && has_block(c, "tool_result"))) break;
        if (c && c->t == J_STR && c->len) text = 1, im = NULL;
        for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
            jv one = { .t = J_ARR, .n = 1, .a = &c->a[b] };
            if (b64_image(&c->a[b])) im = &c->a[b], n++; else if (has_block(&one, NULL)) text = 1, im = NULL;
        }
    }
    return n == 1 && text ? im : NULL;
}
static const char *mi5_id(const jv *blk, const char *type, const char *key) {   // of a tool_use or tool_result block, else NULL
    const char *ty = jgets(blk, "type");
    return ty && !strcmp(ty, type) ? jgets(blk, key) : NULL;
}
// the tool results of a message, in the order of the calls of messages a0 .. a1, then those of no call
static void mi5_results(rnd *r, const jv *c, const jv *msgs, int a0, int a1) {
    for (int j = a0; j <= a1 + 1; j++) {
        const jv *calls = j <= a1 ? jget(&msgs->a[j], "content") : NULL;
        for (int k = 0; k < (j > a1 ? 1 : calls && calls->t == J_ARR ? calls->n : 0); k++) {
            const char *id = j <= a1 ? mi5_id(&calls->a[k], "tool_use", "id") : NULL;
            for (int b = 0; (id || j > a1) && b < c->n; b++) {
                const char *ty = jgets(&c->a[b], "type"), *tid = mi5_id(&c->a[b], "tool_result", "tool_use_id");
                int hit = id ? tid && !strcmp(tid, id) : ty && !strcmp(ty, "tool_result");
                for (int m = a0; hit && !id && tid && m <= a1; m++) {
                    const jv *mc = jget(&msgs->a[m], "content");
                    for (int q = 0; mc && mc->t == J_ARR && q < mc->n; q++) { const char *x = mi5_id(&mc->a[q], "tool_use", "id"); hit &= !x || strcmp(x, tid); }
                }
                if (!hit) continue;
                int text = 0;
                ctl(r, "[TOOL_RESULTS]"); mi5_content(r, jget(&c->a[b], "content"), NULL, &text); ctl(r, "[/TOOL_RESULTS]");
            }
        }
    }
}
// the run of assistant messages from i on: *end, its last one; returns the last with text if none thinks (that text loses its
// trailing spaces), else -1
static int mi5_run(const jv *msgs, int i, int *end) {
    int strip = -1, think = 0;
    for (*end = i; i < msgs->n; i++) {
        const jv *c = jget(&msgs->a[i], "content"); const char *role = jgets(&msgs->a[i], "role");
        if (!role) continue;
        if (strcmp(role, "assistant")) break;
        *end = i;
        if (c && c->t == J_STR && c->len) strip = i;
        for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
            const char *x = jgets(&c->a[b], "text"), *th = jgets(&c->a[b], "thinking");
            think |= th && *th;
            if (x && *x) strip = i;
        }
    }
    return think ? -1 : strip;
}
static void render_mi5(rnd *r, const jv *req, const char *effort) {
    const jv *tools = jget(req, "tools"), *msgs = jget(req, "messages"), *sys = jget(req, "system"), *front = NULL;
    sb s = {0};
    ctl(r, "<s>");
    sys_text(sys, &s);
    if (s.n) { ctl(r, "[SYSTEM_PROMPT]"); dat(r, s.p, s.n); ctl(r, "[/SYSTEM_PROMPT]"); }
    flush(r); r->sys_end = r->n;
    int turn = 0, sep = 0, first = 1;   // turn: 1 user, 2 assistant; sep: the turn already has text
    int a0 = 0, a1 = -1, strip = -1;    // the last run of assistant messages, see mi5_run
    for (int i = 0; msgs && msgs->t == J_ARR && i < msgs->n; i++) {
        if (i) { flush(r); if (!(r->bnd = realloc(r->bnd, (r->nb + 1) * sizeof *r->bnd))) abort(); r->bnd[r->nb++] = r->n; }
        const jv *msg = &msgs->a[i], *c = jget(msg, "content");
        const char *role = jgets(msg, "role");
        if (!role) continue;
        if (!strcmp(role, "system") || !strcmp(role, "developer")) {   // Claude Code's hook and budget notes
            s.n = 0; content_text(c, &s);
            if (s.n) { mi5_close(r, &turn, 0); ctl(r, "[SYSTEM_PROMPT]"); dat(r, s.p, s.n); ctl(r, "[/SYSTEM_PROMPT]"); }
        } else if (!strcmp(role, "user")) {   // tool results first, in the order of the calls, then the text
            if (has_block(c, "tool_result")) {
                mi5_close(r, &turn, 0);
                mi5_results(r, c, msgs, a0, a1);
            }
            if (!has_block(c, NULL)) continue;
            if (first) {   // the tools and the settings go before the first user turn
                first = 0;
                mi5_close(r, &turn, 0);
                sb js = {0};
                for (int k = 0; tools && tools->t == J_ARR && k < tools->n; k++) {
                    const jv *t = &tools->a[k], *schema = jget(t, "input_schema");
                    const char *name = jgets(t, "name"), *desc = jgets(t, "description");
                    if (!name || (!schema && t != web_tool(tools))) continue;   // other server tools: not here
                    if (!schema && (!desc || !*desc)) desc = "Search the web. Returns the title, URL and a snippet of the top results.";
                    sb_puts(&js, js.n ? ", " : "["); sb_puts(&js, "{\"type\": \"function\", \"function\": {\"name\": "); jw_str(&js, name, strlen(name));
                    sb_puts(&js, ", \"description\": "); jw_str(&js, desc ? desc : "", desc ? strlen(desc) : 0); sb_puts(&js, ", \"parameters\": ");
                    if (schema) jw(&js, schema);
                    else sb_puts(&js, "{\"type\": \"object\", \"properties\": {\"query\": {\"type\": \"string\"}}, \"required\": [\"query\"]}");
                    sb_puts(&js, "}}");
                }
                if (js.n) { sb_puts(&js, "]"); ctl(r, "[AVAILABLE_TOOLS]"); dat(r, js.p, js.n); ctl(r, "[/AVAILABLE_TOOLS]"); }
                js.n = 0;   // efforts: low, high, max
                sb_puts(&js, "{\"reasoning_effort\": \""); sb_puts(&js, !strcmp(effort, "xhigh") ? "max" : !strcmp(effort, "off") || !strcmp(effort, "low") ? "low" : "high"); sb_puts(&js, "\"}");
                ctl(r, "[MODEL_SETTINGS]"); dat(r, js.p, js.n); ctl(r, "[/MODEL_SETTINGS]");
                free(js.p);
                if (!i) { flush(r); r->sys_end = r->n; }
            }
            if (turn != 1) {
                mi5_close(r, &turn, 1); ctl(r, "[INST]");
                sep = 0; front = mi5_front(msgs, i);
                if (front && !image_tokens(r, front)) front = NULL;
            }
            mi5_content(r, c, front, &sep);
        } else if (!strcmp(role, "assistant")) {
            sb think = {0};
            s.n = 0;
            if (c && c->t == J_STR) sb_put(&s, c->s, c->len);
            for (int b = 0; c && c->t == J_ARR && b < c->n; b++) {
                const char *ty = jgets(&c->a[b], "type"), *th = ty && !strcmp(ty, "thinking") ? jgets(&c->a[b], "thinking") : NULL;
                if (th && *th) { if (think.n) sb_puts(&think, "\n\n"); sb_puts(&think, th); }
                if (ty && !strcmp(ty, "text")) { const char *x = jgets(&c->a[b], "text"); if (x) sb_puts(&s, x); }
            }
            if (turn != 2) sep = 0;
            if (turn != 2 || i > a1) a0 = i, strip = mi5_run(msgs, i, &a1);   // i > a1: after a message that wrote nothing
            mi5_close(r, &turn, 2);
            if (think.n) { ctl(r, "[THINK]"); dat(r, think.p, think.n); ctl(r, "[/THINK]"); sep = 0; }
            else while (i == strip && s.n && s.p[s.n - 1] == ' ') s.n--;
            if (s.n) { if (sep) dat(r, "\n\n", 2); dat(r, s.p, s.n); sep = 1; }
            free(think.p);
            for (int j = a0; i == a1 && j <= a1; j++) for (int b = 0; (c = jget(&msgs->a[j], "content")) && c->t == J_ARR && b < c->n; b++) {   // the run's calls, at its end
                const jv *in = past_input(&c->a[b]);
                const char *name = mi5_id(&c->a[b], "tool_use", "name");
                if (!name) continue;
                ctl(r, "[TOOL_CALLS]"); dat(r, name, strlen(name)); ctl(r, "[ARGS]");
                sb a = {0};
                if (in && in->t == J_OBJ) jw(&a, in); else sb_puts(&a, "{}");
                dat(r, a.p, a.n); free(a.p);
            }
        }
    }
    mi5_close(r, &turn, 0);   // no generation prompt: the model opens [THINK] itself
    free(s.p);
    flush(r);
}

// ---------- tool calls in the model's output ----------
// A parameter's value is JSON unless the tool's schema says string (the template writes non-strings as JSON).
static void call_input(const jv *tools, const char *name, const char *k, const char *v, size_t n, sb *out) {
    const char *type = NULL;
    for (int i = 0; tools && tools->t == J_ARR && i < tools->n; i++) {
        const char *tn = jgets(&tools->a[i], "name");
        const jv *schema = jget(&tools->a[i], "input_schema");
        if (tn && !strcmp(tn, name)) type = schema ? jgets(jget(jget(schema, "properties"), k), "type") : "string";
    }
    jv x;
    if ((!type || strcmp(type, "string")) && !jparse_all(v, n, &x)) { jw(out, &x); jfree(&x); }
    else jw_str(out, v, n);
}

typedef struct { char name[256]; sb input; } call;

// Where the value at v ends: at the </parameter> that another parameter or the end of the call follows. A value may hold such tags
// itself (a file about this format): pairs of them are skipped. If they do not pair up, at the first such place, but only in a whole
// reply: in one cut short the real end is missing.
static const char *value_end(const char *v) {
    const char *first = NULL; int open = 0;
    for (const char *p = v; (p = strstr(p, "parameter")); p += 9) {
        if (p[-1] == '<' && p[9] == '=') open++;
        if (p[-1] != '/' || p[-2] != '<' || p[9] != '>') continue;
        const char *a = p + 10; while (*a == '\n' || *a == ' ') a++;
        int ends = !strncmp(a, "<parameter=", 11) || !strncmp(a, "</function>", 11);
        if (ends && !open) return p - 2;
        if (ends && !first) first = p - 2;
        if (open) open--;
    }
    size_t n = strlen(v);
    while (n && strchr(" \n", v[n - 1])) n--;
    return n >= 12 && !strncmp(v + n - 12, "</tool_call>", 12) ? first : NULL;
}
// "<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n...</function>\n</tool_call>", repeated; at most max.
// Only whole calls: one cut short (the reply hit max_tokens or the context) would reach the client without its last
// parameters.
static int parse_calls(const char *s, const jv *tools, call *calls, int max) {
    int nc = 0;
    while (nc < max && (s = strstr(s, "<function="))) {
        s += 10;
        const char *e = strchr(s, '>');
        if (!e || e - s >= 256) break;
        call *c = &calls[nc];
        memcpy(c->name, s, e - s); c->name[e - s] = 0;
        memset(&c->input, 0, sizeof c->input);
        sb_puts(&c->input, "{");
        s = e + 1;
        for (int np = 0; ; np++) {
            while (*s == '\n' || *s == ' ') s++;
            if (strncmp(s, "<parameter=", 11)) break;
            const char *k = s + 11, *ke = strchr(k, '>'), *v, *ve;
            if (!ke) break;
            v = ke + 1 + (ke[1] == '\n');
            if (!(ve = value_end(v))) break;
            s = ve + 12;
            if (ve > v && ve[-1] == '\n') ve--;
            char key[256]; snprintf(key, sizeof key, "%.*s", (int)(ke - k), k);
            if (np) sb_puts(&c->input, ", ");
            jw_str(&c->input, key, strlen(key)); sb_puts(&c->input, ": ");
            call_input(tools, c->name, key, v, ve - v, &c->input);
        }
        while (*s == '\n' || *s == ' ') s++;
        if (strncmp(s, "</function>", 11)) { free(c->input.p); break; }
        sb_puts(&c->input, "}");
        nc++;
    }
    return nc;
}

// ---------- response: SSE events or one JSON message ----------
typedef struct {
    int fd, stream, err;   // err: the client is gone
    int idx, open;         // index of the next block; the open one: 0 none, 1 text, 2 thinking
    sb cur, body;          // not streaming: the open block's text, the finished blocks
} out_t;

static void send_all(out_t *o, const char *p, size_t n) {
    while (n && !o->err) {
        ssize_t k = write(o->fd, p, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { o->err = 1; break; }
        p += k; n -= k;
    }
}
static int gone(int fd) {   // the client has closed its end
    char c; ssize_t k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
    return !k || (k < 0 && errno == ECONNRESET);
}
static void event(out_t *o, const char *name, const sb *data) {
    sb s = {0};
    sb_printf(&s, "event: %s\ndata: ", name); sb_put(&s, data->p, data->n); sb_puts(&s, "\n\n");
    send_all(o, s.p, s.n);
    free(s.p);
}
// between two pieces of work: is the client still there? One that streams gets a sign of life (a tool call is sent whole, at its end)
static void alive(out_t *o) {
    if (gone(o->fd)) o->err = 1;
    if (!o->stream) return;
    sb d = {0}; sb_puts(&d, "{\"type\": \"ping\"}");
    event(o, "ping", &d);
    free(d.p);
}
static void blk_close(out_t *o) {
    if (!o->open) return;
    sb d = {0};
    if (o->stream) { sb_printf(&d, "{\"type\": \"content_block_stop\", \"index\": %d}", o->idx); event(o, "content_block_stop", &d); }
    else {
        if (o->body.n) sb_puts(&o->body, ", ");
        sb_puts(&o->body, o->open == 1 ? "{\"type\": \"text\", \"text\": " : "{\"type\": \"thinking\", \"thinking\": ");
        jw_str(&o->body, o->cur.p ? o->cur.p : "", o->cur.n);
        sb_puts(&o->body, o->open == 1 ? "}" : ", \"signature\": \"\"}");
    }
    free(d.p);
    o->idx++; o->open = 0;
}
static void blk_text(out_t *o, int kind, const char *s, size_t n) {
    if (!n) return;
    sb d = {0};
    if (o->open != kind) {
        blk_close(o);
        o->open = kind; o->cur.n = 0;
        if (o->stream) {
            sb_printf(&d, "{\"type\": \"content_block_start\", \"index\": %d, \"content_block\": %s}", o->idx,
                      kind == 1 ? "{\"type\": \"text\", \"text\": \"\"}" : "{\"type\": \"thinking\", \"thinking\": \"\", \"signature\": \"\"}");
            event(o, "content_block_start", &d); d.n = 0;
        }
    }
    if (o->stream) {
        sb_printf(&d, "{\"type\": \"content_block_delta\", \"index\": %d, \"delta\": {\"type\": \"%s\", \"%s\": ", o->idx,
                  kind == 1 ? "text_delta" : "thinking_delta", kind == 1 ? "text" : "thinking");
        jw_str(&d, s, n); sb_puts(&d, "}}");
        event(o, "content_block_delta", &d);
    } else sb_put(&o->cur, s, n);
    free(d.p);
}
// a tool_use (or server_tool_use, srv set) block; its id in id[32]
static void blk_tool(out_t *o, const call *c, int srv, char *id) {
    snprintf(id, 32, "%s_%08x%08x%08x", srv ? "srvtoolu" : "toolu", arc4random(), arc4random(), arc4random());
    const char *type = srv ? "server_tool_use" : "tool_use";
    blk_close(o);
    sb d = {0};
    if (o->stream) {
        sb_printf(&d, "{\"type\": \"content_block_start\", \"index\": %d, \"content_block\": {\"type\": \"%s\", \"id\": \"%s\", \"name\": ", o->idx, type, id);
        jw_str(&d, c->name, strlen(c->name)); sb_puts(&d, ", \"input\": {}}}");
        event(o, "content_block_start", &d); d.n = 0;
        sb_printf(&d, "{\"type\": \"content_block_delta\", \"index\": %d, \"delta\": {\"type\": \"input_json_delta\", \"partial_json\": ", o->idx);
        jw_str(&d, c->input.p, c->input.n); sb_puts(&d, "}}");
        event(o, "content_block_delta", &d); d.n = 0;
        sb_printf(&d, "{\"type\": \"content_block_stop\", \"index\": %d}", o->idx);
        event(o, "content_block_stop", &d);
    } else {
        if (o->body.n) sb_puts(&o->body, ", ");
        sb_printf(&o->body, "{\"type\": \"%s\", \"id\": \"%s\", \"name\": ", type, id); jw_str(&o->body, c->name, strlen(c->name));
        sb_puts(&o->body, ", \"input\": "); sb_put(&o->body, c->input.p, c->input.n); sb_puts(&o->body, "}");
    }
    free(d.p);
    o->idx++;
}
// a block sent whole (web_search_tool_result)
static void blk_whole(out_t *o, const sb *block) {
    blk_close(o);
    sb d = {0};
    if (o->stream) {
        sb_printf(&d, "{\"type\": \"content_block_start\", \"index\": %d, \"content_block\": ", o->idx);
        sb_put(&d, block->p, block->n); sb_puts(&d, "}");
        event(o, "content_block_start", &d); d.n = 0;
        sb_printf(&d, "{\"type\": \"content_block_stop\", \"index\": %d}", o->idx);
        event(o, "content_block_stop", &d);
    } else {
        if (o->body.n) sb_puts(&o->body, ", ");
        sb_put(&o->body, block->p, block->n);
    }
    free(d.p);
    o->idx++;
}

// ---------- web search on SearXNG ----------
static size_t curl_sink(char *p, size_t size, size_t n, void *b) { sb_put(b, p, size * n); return size * n; }

// the host of url is d or below it
static int in_domain(const char *url, const char *d) {
    const char *h = strstr(url, "://"), *e;
    h = h ? h + 3 : url;
    size_t n = strcspn(h, "/?#");
    while ((e = memchr(h, '@', n))) n -= e + 1 - h, h = e + 1;   // https://user:password@host
    e = h + strcspn(h, ":/?#");
    size_t hn = e - h, dn = strlen(d);
    return hn >= dn && !strncasecmp(e - dn, d, dn) && (hn == dn || e[-dn - 1] == '.');
}
static int domain_listed(const char *url, const jv *list) {
    for (int i = 0; list && list->t == J_ARR && i < list->n; i++) if (list->a[i].t == J_STR && in_domain(url, list->a[i].s)) return 1;
    return 0;
}

// Top results for query, as text for the model and as web_search_result blocks (a JSON array) for the client;
// the tool's allowed_domains / blocked_domains filter them. 0, or -1 with the reason in text.
static int web_search(const jv *tool, const char *query, sb *text, sb *results) {
    sb body = {0}, url = {0};
    CURL *c = curl_easy_init();
    char *q = c ? curl_easy_escape(c, query, 0) : NULL;
    long code = 0;
    int rc = -1;
    sb_puts(&url, g_searx); sb_puts(&url, "/search?format=json&q="); sb_puts(&url, q ? q : "");
    if (q) {
        curl_easy_setopt(c, CURLOPT_URL, url.p);
        curl_easy_setopt(c, CURLOPT_WRITEFUNCTION, curl_sink);
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &body);
        curl_easy_setopt(c, CURLOPT_TIMEOUT, 20L);
        curl_easy_setopt(c, CURLOPT_USERAGENT, "metalmoe_server");
        CURLcode e = curl_easy_perform(c);
        curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &code);
        if (e != CURLE_OK) sb_printf(text, "Search failed: %s.", curl_easy_strerror(e));
        else if (code != 200) sb_printf(text, "Search failed: SearXNG answered HTTP %ld (is the json format enabled?).", code);
    }
    jv r = {0}, *list;
    if (code == 200 && !jparse_all(body.p ? body.p : "", body.n, &r) && (list = jget(&r, "results")) && list->t == J_ARR) {
        sb_puts(text, "Web search results for \""); sb_puts(text, query); sb_puts(text, "\":\n");   // sb_printf cuts at 512 bytes
        sb_puts(results, "[");
        int k = 0;
        for (int i = 0; i < list->n && k < 8; i++) {
            const char *u = jgets(&list->a[i], "url"), *title = jgets(&list->a[i], "title"), *snip = jgets(&list->a[i], "content"),
                       *age = jgets(&list->a[i], "publishedDate");
            if (!u || (jget(tool, "allowed_domains") && !domain_listed(u, jget(tool, "allowed_domains"))) ||
                domain_listed(u, jget(tool, "blocked_domains"))) continue;
            if (!title) title = u;
            sb_printf(text, "\n[%d] ", ++k); sb_puts(text, title); sb_puts(text, "\nURL: "); sb_puts(text, u);
            if (snip && *snip) { sb_puts(text, "\n"); sb_puts(text, snip); }
            sb_puts(text, "\n");
            if (k > 1) sb_puts(results, ", ");
            sb_puts(results, "{\"type\": \"web_search_result\", \"title\": "); jw_str(results, title, strlen(title));
            sb_puts(results, ", \"url\": "); jw_str(results, u, strlen(u));
            sb_puts(results, ", \"encrypted_content\": \"\", \"page_age\": ");
            if (age) jw_str(results, age, strlen(age)); else sb_puts(results, "null");
            sb_puts(results, "}");
        }
        sb_puts(results, "]");
        if (!k) sb_puts(text, "\nNo results.\n");
        rc = 0;
    } else if (code == 200) sb_puts(text, "Search failed: SearXNG returned no results list.");
    jfree(&r);
    curl_free(q);
    if (c) curl_easy_cleanup(c);
    free(body.p); free(url.p);
    return rc;
}

// Generated text, streamed as it comes: thinking up to </think> (when effort is not off), then text up to the first
// <tool_call>, then the calls, parsed at the end. Bytes that may start a tag or end inside a UTF-8 character wait.
// stops: the request's stop_sequences; stop: the one met (the text ends before it, phase 3)
// Qwen4: phase 0 thinking, 1 text, 2 tool calls, 3 stopped. Inkling: ip, the part being read (advance_ink), and the
// whole tool calls met so far in ic[nic].
typedef struct {
    sb all; size_t sent, calls; int phase; const jv *stops; const char *stop;
    int ip, nic; char name[256]; call ic[MAX_CALLS];
    int nthink;   // tokens generated in the thinking part
    const jv *tools;   // Muse Glimmer: parameter types of the calls
} gen_t;
static int thinking(const gen_t *g) { return g_ink || g_glim || g_mi5 ? g->ip == 1 : g->phase == 0; }
static gen_t gen_new(const char *effort, const jv *stops) {
    return (gen_t){ .phase = strcmp(effort, "off") ? 0 : 1, .stops = stops, .ip = g_mi5 ? 2 : 3 };   // Inkling: after <|message_model|>
}

static size_t holdback(const char *s, size_t n, const char *tag) {
    size_t h = 0, u = 0;
    for (size_t k = strlen(tag) - 1; k > 0; k--) if (k <= n && !memcmp(s + n - k, tag, k)) { h = k; break; }
    for (size_t i = 1; i <= 3 && i <= n; i++) {
        unsigned char c = s[n - i];
        if ((c & 0xC0) == 0x80) continue;
        if (c >= 0xC0 && (size_t)(c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : 2) > i) u = i;
        break;
    }
    return h > u ? h : u;
}
// The unsent text of a part goes out as kind (2 thinking, 1 text), up to its end tag at f, tl long (NULL: not met yet, and the last h
// bytes may begin it) or, in text, up to a stop sequence. 1: the part has ended; g->stop: at that sequence
static int send_part(gen_t *g, out_t *o, int kind, const char *f, size_t tl, size_t h, int final) {
    const char *s = g->all.p + g->sent, *stop = NULL;
    size_t n = g->all.n - g->sent, sl = 0;
    for (int i = 0; n && kind == 1 && g->stops && g->stops->t == J_ARR && i < g->stops->n; i++) {
        const jv *x = &g->stops->a[i];
        if (x->t != J_STR || !x->len) continue;
        const char *e = memmem(s, f ? (size_t)(f - s) : n, x->s, x->len);
        if (e && (!stop || e < stop)) stop = e, sl = x->len, g->stop = x->s;
        size_t hx = holdback(s, n, x->s);
        if (hx > h) h = hx;
    }
    if (stop) f = stop, tl = sl, g->phase = 3;
    size_t k = f ? (size_t)(f - s) : final ? n : n - h;
    blk_text(o, kind, s, k);
    if (f) blk_close(o);
    g->sent += k + (f ? tl : 0);
    return f != NULL;
}
// Inkling: parts <|message_model|>[name]<|content_KIND|>...<|end_message|>. ip: 0 between parts, 1 thinking, 2 text,
// 3 in the header, 4 a tool call (JSON {"name":..,"args":{..}}, taken whole), 5 another kind (dropped).
static void advance_ink(gen_t *g, out_t *o, int final) {
    static const char END[] = "<|end_message|>";
    for (;;) {
        const char *s = g->all.p + g->sent, *f;
        size_t n = g->all.n - g->sent;
        if (g->ip == 0) {
            if (!n || !(f = memmem(s, n, "<|message_model|>", 17))) return;
            g->sent += f - s + 17; g->ip = 3; g->name[0] = 0;
            continue;
        }
        if (g->ip == 3) {
            const char *e = n ? memmem(s, n, "<|content_", 10) : NULL;
            const char *k = e ? memmem(e, n - (e - s), "|>", 2) : NULL;
            if (!k) return;
            snprintf(g->name, sizeof g->name, "%.*s", (int)(e - s), s);
            size_t kl = k - e - 10;
            e += 10;
            g->ip = kl == 8 && !memcmp(e, "thinking", 8) ? 1 : kl == 4 && !memcmp(e, "text", 4) ? 2 :
                    kl == 16 && !memcmp(e, "invoke_tool_json", 16) ? 4 : 5;
            g->sent += k + 2 - s;
            continue;
        }
        f = n ? memmem(s, n, END, sizeof END - 1) : NULL;
        if (g->ip <= 2) {
            if (!send_part(g, o, g->ip == 1 ? 2 : 1, f, sizeof END - 1, holdback(s, n, END), final) || g->stop) return;
            g->ip = 0;
            continue;
        }
        if (!f) return;
        if (g->ip == 4) {   // a call: its args go to the client; unparsable, the text is shown instead
            jv x;
            int parsed = !jparse_all(s, f - s, &x);
            const jv *args = parsed ? jget(&x, "args") : NULL;
            const char *nm = jgets(&x, "name");
            if (args && args->t == J_OBJ && g->nic < MAX_CALLS) {
                call *c = &g->ic[g->nic++];
                snprintf(c->name, sizeof c->name, "%s", nm ? nm : g->name);
                memset(&c->input, 0, sizeof c->input);
                jw(&c->input, args);
            } else { blk_text(o, 1, s, f - s); blk_close(o); }
            if (parsed) jfree(&x);
        }
        g->sent += f - s + sizeof END - 1; g->ip = 0;
    }
}
// Muse Glimmer: after the prompt's "<|start|>assistant", messages " to=RECIPIENT<|message|>...<|eom|>" joined by
// "<|start|>assistant"; the last ends with <|eot|> (end of generation, not in all). ip: 0 between messages, 1 thinking
// (to=self), 2 text (user, commentary), 3 in the header, 4 a tool call (<atem:function_calls>, parsed whole).
static void glim_unattr(char *s) {   // the reverse of esc_attr, in place
    static const char *ent[] = { "&amp;", "&", "&quot;", "\"", "&#39;", "'", "&lt;", "<", "&gt;", ">" };
    for (char *d = s; ; ) {
        int k = -1;
        for (int i = 0; i < 10 && *s == '&'; i += 2) if (!strncmp(s, ent[i], strlen(ent[i]))) { k = i; break; }
        if (k >= 0) { *d++ = *ent[k + 1]; s += strlen(ent[k]); }
        else if (!(*d++ = *s++)) return;
    }
}
// the invokes of a <atem:function_calls> block into calls[nc..max); whole ones only
static int glim_calls(const char *s, size_t n, const jv *tools, call *calls, int nc, int max) {
    const char *end = s + n;
    while (nc < max && (s = memmem(s, end - s, "<atem:invoke name=\"", 19))) {
        s += 19;
        const char *e = memchr(s, '"', end - s), *close;
        if (!e || e - s >= 256 || !(close = memmem(e, end - e, "</atem:invoke>", 14))) break;
        call *c = &calls[nc];
        snprintf(c->name, sizeof c->name, "%.*s", (int)(e - s), s); glim_unattr(c->name);
        for (int i = 0; tools && tools->t == J_ARR && i < tools->n; i++) {   // "Bash.Bash": the template's examples put a namespace first
            const char *tn = jgets(&tools->a[i], "name"), *dot = strrchr(c->name, '.');
            if (tn && dot && !strcmp(dot + 1, tn)) { memmove(c->name, dot + 1, strlen(dot)); break; }
        }
        memset(&c->input, 0, sizeof c->input);
        sb_puts(&c->input, "{");
        int np = 0;
        for (const char *p = e; (p = memmem(p, close - p, "<atem:parameter name=\"", 22)); np++) {
            const char *k = p + 22, *ke = memchr(k, '"', close - k), *v, *ve;
            if (!ke || ke[1] != '>' || ke - k >= 256) break;
            v = ke + 2;
            if (!(ve = memmem(v, close - v, "</atem:parameter>", 17))) break;
            p = ve + 17;
            char key[256]; snprintf(key, sizeof key, "%.*s", (int)(ke - k), k); glim_unattr(key);
            if (np) sb_puts(&c->input, ", ");
            jw_str(&c->input, key, strlen(key)); sb_puts(&c->input, ": ");
            call_input(tools, c->name, key, v, ve - v, &c->input);
        }
        sb_puts(&c->input, "}");
        nc++;
        s = close + 14;
    }
    return nc;
}
static void advance_glim(gen_t *g, out_t *o, int final) {
    static const char EOM[] = "<|eom|>";
    for (;;) {
        const char *s = g->all.p + g->sent, *f;
        size_t n = g->all.n - g->sent;
        if (g->ip == 0) {
            if (!n || !(f = memmem(s, n, "<|start|>", 9))) return;
            g->sent += f - s + 9; g->ip = 3;
            continue;
        }
        if (g->ip == 3) {   // "assistant to=NAME" (or just " to=NAME" after the prompt's "<|start|>assistant")
            const char *e = n ? memmem(s, n, "<|message|>", 11) : NULL;
            if (!e) return;
            const char *to = memmem(s, e - s, "to=", 3);
            const char *nm = to ? to + 3 : e;
            size_t nl = e - nm;
            while (nl && (nm[nl - 1] == ' ' || nm[nl - 1] == '\n')) nl--;
            snprintf(g->name, sizeof g->name, "%.*s", (int)nl, nm);
            g->ip = !strcmp(g->name, "self") ? 1 : !*g->name || !strcmp(g->name, "user") || !strcmp(g->name, "commentary") ? 2 : 4;
            g->sent += e + 11 - s;
            continue;
        }
        f = n ? memmem(s, n, EOM, sizeof EOM - 1) : NULL;
        if (g->ip <= 2) {
            if (!send_part(g, o, g->ip == 1 ? 2 : 1, f, sizeof EOM - 1, holdback(s, n, EOM), final) || g->stop) return;
            g->ip = 0;
            continue;
        }
        if (!f && !final) return;   // a call is taken whole: at its <|eom|>, or at the end of generation (<|eot|>)
        size_t len = f ? (size_t)(f - s) : n;
        int before = g->nic;
        g->nic = glim_calls(s, len, g->tools, g->ic, g->nic, MAX_CALLS);
        if (g->nic == before && len) { blk_text(o, 1, s, len); blk_close(o); }   // not a call after all: shown as text
        g->sent += len + (f ? sizeof EOM - 1 : 0); g->ip = 0;
        if (!f) return;
    }
}
// Mistral 5: [THINK]..[/THINK], text, then [TOOL_CALLS]NAME[ARGS]{json} repeated. ip: 1 thinking, 2 text, 4 a call (taken
// whole: at the next one, or at the end of generation)
static void advance_mi5(gen_t *g, out_t *o, int final) {
    for (;;) {
        const char *s = g->all.p + g->sent, *tag = g->ip == 1 ? "[/THINK]" : "[TOOL_CALLS]";
        size_t n = g->all.n - g->sent, tl = strlen(tag);
        const char *f = n ? memmem(s, n, tag, tl) : NULL;
        if (g->ip == 4) {
            if (!f && !final) return;
            size_t len = f ? (size_t)(f - s) : n;
            const char *a = len ? memmem(s, len, "[ARGS]", 6) : NULL;
            jv x;
            if (a && a > s && a - s < 256 && g->nic < MAX_CALLS && !jparse_all(a + 6, s + len - a - 6, &x)) {
                if (x.t == J_OBJ) {
                    call *c = &g->ic[g->nic++];
                    snprintf(c->name, sizeof c->name, "%.*s", (int)(a - s), s);
                    memset(&c->input, 0, sizeof c->input);
                    jw(&c->input, &x);
                } else a = NULL;
                jfree(&x);
            } else a = NULL;
            if (!a && len) { blk_text(o, 1, s, len); blk_close(o); }   // cut short, or not a call: shown as text
            g->sent += len + (f ? tl : 0);
            if (!f) { g->ip = 2; return; }
            continue;
        }
        int next = g->ip == 1 ? 2 : 4;
        size_t h = holdback(s, n, tag);
        if (g->ip == 2) {   // text may also turn to thinking
            const char *th = n ? memmem(s, f ? (size_t)(f - s) : n, "[THINK]", 7) : NULL;
            size_t ht = holdback(s, n, "[THINK]");
            if (th) f = th, tl = 7, next = 1;
            if (ht > h) h = ht;
        }
        if (!send_part(g, o, g->ip == 1 ? 2 : 1, f, tl, h, final) || g->stop) return;
        g->ip = next;
    }
}
static void advance(gen_t *g, out_t *o, int final) {
    if (g_ink) { advance_ink(g, o, final); return; }
    if (g_glim) { advance_glim(g, o, final); return; }
    if (g_mi5) { advance_mi5(g, o, final); return; }
    while (g->phase < 2) {
        const char *tag = g->phase ? "<tool_call>" : "</think>", *s = g->all.p + g->sent;
        size_t n = g->all.n - g->sent, tl = strlen(tag);
        int kind = g->phase ? 1 : 2;
        if (o->open != kind) while (n && strchr(" \t\n\r", *s)) s++, n--, g->sent++;   // the template trims both
        if (!send_part(g, o, kind, n ? memmem(s, n, tag, tl) : NULL, tl, holdback(s, n, tag), final) || g->stop) return;
        g->calls = g->sent - tl; g->phase++;
    }
}

// ---------- prompt cache ----------
// ---------- engine: Qwen4 (M), Inkling 2 (I2), Muse Glimmer (GL) or Mistral 5 (MI) ----------
static metalmoe *M; static ink2 *I2; static ink2_dspark *DS; static glim *GL; static mi5 *MI;
#define SPEC_CAP GLIM_SPEC_MAX   // tokens per speculative step at most (Qwen4: METALMOE_SPEC_MAX, Inkling 2: INK2_DSPARK_MAX + 1)
typedef void snap_t;   // metalmoe_snap, ink2_snap, glim_snap or mi5_snap
static const tokenizer *e_tok(void) { return MI ? mi5_tok(MI) : GL ? glim_tok(GL) : I2 ? ink2_tok(I2) : metalmoe_tok(M); }
static int e_n_vocab(void) { return MI ? mi5_n_vocab(MI) : GL ? glim_n_vocab(GL) : I2 ? ink2_n_vocab(I2) : metalmoe_n_vocab(M); }
static int e_n_past(void) { return MI ? mi5_n_past(MI) : GL ? glim_n_past(GL) : I2 ? ink2_n_past(I2) : metalmoe_n_past(M); }
static void e_reset(void) { if (MI) mi5_reset(MI); else if (GL) glim_reset(GL); else if (I2) ink2_reset(I2); else metalmoe_gpu_reset(M); }
static float *e_eval(const int32_t *t, int n) { return MI ? mi5_eval_gpu(MI, t, n) : GL ? glim_eval_gpu(GL, t, n) : I2 ? ink2_eval_gpu(I2, t, n) : metalmoe_eval_gpu(M, t, n); }
static float *e_step(int32_t t) { return MI ? mi5_eval_gpu(MI, &t, 1) : GL ? glim_eval_gpu(GL, &t, 1) : I2 ? ink2_eval_gpu(I2, &t, 1) : metalmoe_step_gpu(M, t); }
static snap_t *e_snap(int kv) { return MI ? (snap_t *)mi5_gpu_snap(MI, kv) : GL ? (snap_t *)glim_gpu_snap(GL, kv) : I2 ? (snap_t *)ink2_gpu_snap(I2, kv) : (snap_t *)metalmoe_gpu_snap(M, kv); }
static int e_restore(const snap_t *s) { return MI ? mi5_gpu_restore(MI, s) : GL ? glim_gpu_restore(GL, s) : I2 ? ink2_gpu_restore(I2, s) : metalmoe_gpu_restore(M, s); }
static void e_snap_free(snap_t *s) { if (MI) mi5_snap_free(s); else if (GL) glim_snap_free(s); else if (I2) ink2_snap_free(s); else metalmoe_snap_free(s); }
static int e_snap_n(const snap_t *s) { return MI ? mi5_snap_n(s) : GL ? glim_snap_n(s) : I2 ? ink2_snap_n(s) : metalmoe_snap_n(s, NULL); }
static int e_snap_write(const snap_t *s, FILE *f) { return MI ? mi5_snap_write(s, f) : GL ? glim_snap_write(s, f) : I2 ? ink2_snap_write(s, f) : metalmoe_snap_write(s, f); }
static snap_t *e_snap_read(FILE *f) { return MI ? (snap_t *)mi5_snap_read(MI, f) : GL ? (snap_t *)glim_snap_read(GL, f) : I2 ? (snap_t *)ink2_snap_read(I2, f) : (snap_t *)metalmoe_snap_read(M, f); }

typedef struct { snap_t *s; int32_t *t; int n, sys; } slot;   // sys: a system prompt with its tools
static int32_t *hist; static int nh, hcap;   // the engine's token history (e_n_past tokens)
static slot ck[NCK], stash[NSTASH];          // ck[0..nck): checkpoints of the history, by position; stash: newest first
static int nck;
static double t_snap;   // seconds spent taking snapshots in this request (log)
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static const char *g_snapdir; static uint64_t g_model_key;

static void hist_push(const int32_t *t, int n) {
    if (nh + n > hcap) { hcap = 2 * (nh + n); if (!(hist = realloc(hist, hcap * sizeof *hist))) abort(); }
    memcpy(hist + nh, t, n * sizeof *t); nh += n;
}
static int prefix(const int32_t *a, int na, const int32_t *b, int nb) { int i = 0; while (i < na && i < nb && a[i] == b[i]) i++; return i; }
static void slot_free(slot *s) { e_snap_free(s->s); free(s->t); memset(s, 0, sizeof *s); }
static slot slot_new(snap_t *s, const int32_t *t, int n) {
    slot r = { s, malloc((n + 1) * sizeof *t), n, 0 };
    if (!r.t) abort();
    memcpy(r.t, t, n * sizeof *t);
    return r;
}
// the slot's tokens start the prompt, which has at least one more (its logits are needed)
static int covers(const slot *s, const int32_t *R, int n) { return s->s && s->n < n && prefix(R, n, s->t, s->n) == s->n; }
static void ck_drop_from(int i) { while (nck > i) slot_free(&ck[--nck]); }
static void drop_all(void) {
    ck_drop_from(0);
    for (int i = 0; i < NSTASH; i++) slot_free(&stash[i]);
    e_reset(); nh = 0;
}

// a checkpoint at the end of the history; when full, the one closest to its predecessor leaves (the first stays)
static void ck_add(void) {
    if (nck && ck[nck - 1].n >= nh) return;
    double t = now();
    snap_t *s = e_snap(0);
    t_snap += now() - t;
    if (!s) return;
    if (nck == NCK) {
        int j = 1;
        for (int i = 2; i < nck; i++) if (ck[i].n - ck[i - 1].n < ck[j].n - ck[j - 1].n) j = i;
        slot_free(&ck[j]);
        memmove(ck + j, ck + j + 1, (nck - j - 1) * sizeof *ck); nck--;
    }
    ck[nck++] = slot_new(s, hist, nh);
}

static void stash_front(slot s) {
    slot_free(&stash[NSTASH - 1]);
    memmove(stash + 1, stash, (NSTASH - 1) * sizeof *stash);
    stash[0] = s;
}
// the current state, with its K/V rows, to the front of the stash
static void stash_push(void) {
    double t = now();
    snap_t *k = e_snap(1);
    t_snap += now() - t;
    if (k) stash_front(slot_new(k, hist, nh));
}
// the earlier states of the history leave the stash, system prompts or conversations (not keep: about to be restored)
static void stash_drop(int sys, const snap_t *keep) {
    for (int i = 0, k = 0; i < NSTASH; i++) {
        slot s = stash[i];
        memset(&stash[i], 0, sizeof s);
        if (s.s && s.s != keep && s.sys == sys && s.n <= nh && prefix(hist, nh, s.t, s.n) == s.n) slot_free(&s);
        else stash[k++] = s;
    }
}
// the current conversation, as of its last checkpoint, goes to the stash if long enough, in place of its earlier states there;
// the checkpoints go
static void stash_current(const snap_t *keep) {
    if (nck && ck[nck - 1].n >= STASH_MIN && !e_restore(ck[nck - 1].s)) {
        nh = ck[nck - 1].n;
        stash_drop(0, keep);
        stash_push();
    }
    ck_drop_from(0);
}

// ---- snapshots on disk (-s): file = magic, n, model key, the n tokens, then metalmoe_snap_write's bytes
typedef struct { uint32_t magic, n; uint64_t key; } dhead;
#define DISK_MAGIC 0x31533451u
static uint64_t fnv(const void *p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 1099511628211ULL;
    return h;
}
static int is_snap(const char *name) { size_t l = strlen(name); return l > 6 && !strcmp(name + l - 6, ".qsnap"); }
// the DISK_KEEP most recently used files stay
static void disk_prune(void) {
    DIR *d = opendir(g_snapdir);
    if (!d) return;
    for (;;) {
        char old[1024] = ""; time_t t = 0; int n = 0;
        struct dirent *e;
        rewinddir(d);
        while ((e = readdir(d))) {
            char p[1024]; struct stat st;
            if (!is_snap(e->d_name)) continue;
            snprintf(p, sizeof p, "%s/%s", g_snapdir, e->d_name);
            if (stat(p, &st)) continue;
            n++;
            if (!*old || st.st_mtime < t) t = st.st_mtime, snprintf(old, sizeof old, "%s", p);
        }
        if (n <= DISK_KEEP || unlink(old)) break;
    }
    closedir(d);
}
static void disk_save(const slot *s) {
    char path[1024], tmp[1100];
    snprintf(path, sizeof path, "%s/%016llx.qsnap", g_snapdir, (unsigned long long)(fnv(s->t, s->n * sizeof *s->t) ^ g_model_key));
    if (!access(path, F_OK)) return;
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    FILE *f = fopen(tmp, "wb");
    if (!f) return;
    dhead h = { DISK_MAGIC, (uint32_t)s->n, g_model_key };
    int ok = fwrite(&h, sizeof h, 1, f) == 1 && fwrite(s->t, sizeof *s->t, s->n, f) == (size_t)s->n && !e_snap_write(s->s, f);
    ok = !fclose(f) && ok;
    if (ok && !rename(tmp, path)) { fprintf(stderr, "saved %d positions to %s\n", s->n, path); disk_prune(); }
    else unlink(tmp);
}
// the longest file prefix of R longer than `than` goes to the front of the stash; 1 if there was one
static int disk_load(const int32_t *R, int n, int than) {
    DIR *d = opendir(g_snapdir);
    char best[1024] = "";
    int bn = than;
    int32_t *bt = NULL;   // the file's tokens (image cells keyed as in the prompt; the snapshot holds the engine's)
    for (struct dirent *e; d && (e = readdir(d)); ) {
        char p[1024]; dhead h;
        if (!is_snap(e->d_name)) continue;
        snprintf(p, sizeof p, "%s/%s", g_snapdir, e->d_name);
        FILE *f = fopen(p, "rb");
        if (!f) continue;
        if (fread(&h, sizeof h, 1, f) == 1 && h.magic == DISK_MAGIC && h.key == g_model_key && (int)h.n > bn && (int)h.n < n) {
            int32_t *t = malloc(h.n * sizeof *t);
            if (t && fread(t, sizeof *t, h.n, f) == h.n && prefix(R, n, t, h.n) == (int)h.n) {
                bn = h.n, snprintf(best, sizeof best, "%s", p);
                free(bt); bt = t; t = NULL;
            }
            free(t);
        }
        fclose(f);
    }
    if (d) closedir(d);
    if (!*best) return 0;
    FILE *f = fopen(best, "rb");
    snap_t *s = f && !fseek(f, sizeof(dhead) + bn * sizeof(int32_t), SEEK_SET) ? e_snap_read(f) : NULL;
    if (f) fclose(f);
    if (!s || e_snap_n(s) != bn) { if (s) e_snap_free(s); unlink(best); free(bt); return 0; }   // damaged: this prompt saves it again
    utimes(best, NULL);   // recently used: pruned last
    stash_front(slot_new(s, bt, bn)); stash[0].sys = 1;   // only those are saved
    free(bt);
    fprintf(stderr, "loaded %d positions from %s\n", bn, best);
    return 1;
}

// How far the texts of R[0..n) and C[0..nc) agree, up to the last place where a token ends in both: that many tokens of R, *bi of C.
// Control tokens and image cells are equal only to themselves: the text of a control token inside data is not one.
// at[j]: the tokens of C at R's token j (inside a stretch split in another way: those before it)
static int same_text(const tokenizer *t, const int32_t *R, int n, const int32_t *C, int nc, int *bi, int *at) {
    int i = 0, j = 0, x = 0, y = 0, bj = 0;   // x, y: bytes compared already of C[i] and of R[j]
    for (;;) {
        if (!x && !y) *bi = i, bj = j;
        at[j] = *bi;
        if (i == nc || j == n) return bj;
        if (!x && !y && C[i] == R[j]) { i++; j++; continue; }
        if (C[i] < 0 || R[j] < 0 || tok_is_control(t, C[i]) || tok_is_control(t, R[j])) return bj;
        char a[1024], b[1024];
        int na = tok_piece(t, C[i], a, sizeof a), nb = tok_piece(t, R[j], b, sizeof b), k = na - x < nb - y ? na - x : nb - y;
        if (k <= 0 || na == sizeof a || nb == sizeof b || memcmp(a + x, b + y, k)) return bj;   // sizeof: maybe cut
        if ((x += k) == na) i++, x = 0;
        if ((y += k) == nb) j++, y = 0;
    }
}
// The prompt's start in the tokens of the cached state that gives most of it back: the model does not always write the tokens
// that its text is split into here (a call's "=Bash" is "=B", "ash" there and "=", "B", "ash" here)
static void as_cached(rnd *r) {
    int *at = malloc((r->n + 1) * sizeof *at), *to = malloc((r->n + 1) * sizeof *to), best = 0, bi = 0, bj = 0;
    const int32_t *C = NULL;
    if (!at || !to) abort();
    for (int s = -1; s < NSTASH; s++) {   // -1: the history, usable whole or from a checkpoint; a stashed state only whole
        const int32_t *c = s < 0 ? hist : stash[s].t;
        int nc = s < 0 ? nh : stash[s].n, i, j = same_text(r->t, r->tok, r->n, c, nc, &i, at), use = i == nc ? nc : 0;
        for (int k = 0; s < 0 && i < nc && k < nck; k++) if (ck[k].n <= i) use = ck[k].n;
        if (use <= best) continue;
        best = use; bi = i; bj = j; C = c;
        int *x = at; at = to; to = x;
    }
    if (C && (bi != bj || memcmp(C, r->tok, bi * sizeof *C))) {
        int d = bi - bj;
        if (r->n + d > r->cap && !(r->tok = realloc(r->tok, (r->cap = r->n + d) * sizeof *r->tok))) abort();
        memmove(r->tok + bi, r->tok + bj, (r->n - bj) * sizeof *C);
        memcpy(r->tok, C, bi * sizeof *C);
        r->n += d;
        #define MOVED(p) ((p) <= bj ? to[p] : (p) + d)
        for (int k = 0; k < r->nb; k++) r->bnd[k] = MOVED(r->bnd[k]);
        for (int k = 0; k < r->nim; k++) r->im[k].at = MOVED(r->im[k].at);
        r->sys_end = MOVED(r->sys_end); r->share = MOVED(r->share);
        #undef MOVED
    }
    free(at); free(to);
}

// Bring the engine to the longest cached prefix of prompt R; returns the positions kept.
static int plan(const int32_t *R, int n) {
    int ext = nh < n && prefix(R, n, hist, nh) == nh ? nh : -1;   // the prompt extends the history
    if (ext > 0 && ext >= STASH_MIN) return ext;
    int c = -1, b = -1;
    for (int i = 0; i < nck; i++) if (covers(&ck[i], R, n)) c = i;
    for (int i = 0; i < NSTASH; i++) if (covers(&stash[i], R, n) && (b < 0 || stash[i].n > stash[b].n)) b = i;
    int cn = c >= 0 ? ck[c].n : 0, bn = b >= 0 ? stash[b].n : 0, top = cn > bn ? cn : bn;
    if (g_snapdir && disk_load(R, n, top > ext ? top : ext)) b = 0, bn = top = stash[0].n;
    if (ext >= top) return ext;
    if (c >= 0 && cn >= bn) {   // rewind; the checkpoints after it no longer match the K/V rows to come
        if (e_restore(ck[c].s)) { drop_all(); return 0; }
        ck_drop_from(c + 1);
        nh = 0; hist_push(ck[c].t, ck[c].n);
        return nh;
    }
    if (b >= 0) {   // it stays in the stash, as the newest; the current conversation is pushed in front of it
        slot s = stash[b];
        memmove(stash + 1, stash, b * sizeof *stash);
        stash[0] = s;
        stash_current(s.s);
        if (e_restore(s.s)) { drop_all(); return 0; }
        nh = 0; hist_push(s.t, s.n);
        return nh;
    }
    stash_current(NULL);
    e_reset(); nh = 0;
    return 0;
}

// ---------- requests ----------
static const char *g_key;   // -k: the API key requests must carry
// sampling defaults: Qwen's for thinking (temperature 0.6, top-k 20, top-p 0.95), with min-p 0.05
static float g_temp = -1, g_minp, g_topp; static int g_topk, g_ctx = 65536, g_mtp;   // sampling: see engine_init; -1: no -t
static const char *g_effort = "high";

static void reply(int fd, int code, const char *type, const sb *body) {
    sb h = {0};
    sb_printf(&h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
              code, code == 200 ? "OK" : code == 404 ? "Not Found" : code == 400 ? "Bad Request" : code == 401 ? "Unauthorized" : code == 403 ? "Forbidden" : "Internal Server Error", type, body->n);
    sb_put(&h, body->p ? body->p : "", body->n);
    out_t o = { .fd = fd };
    send_all(&o, h.p, h.n);
    free(h.p);
}
static void error_json(sb *b, const char *type, const char *msg) {
    sb_printf(b, "{\"type\": \"error\", \"error\": {\"type\": \"%s\", \"message\": ", type); jw_str(b, msg, strlen(msg)); sb_puts(b, "}}");
}
static void reply_error(int fd, int code, const char *type, const char *msg) {
    sb b = {0}; error_json(&b, type, msg); reply(fd, code, "application/json", &b); free(b.p);
}

// Claude Code's compaction: its summary instructions close the last user message; the string holding them, or NULL
static jv *compaction(const jv *req) {
    static const char KEY[] = "create a detailed summary of the conversation";
    const jv *ms = jget(req, "messages");
    jv *c = ms && ms->t == J_ARR && ms->n ? jget(&ms->a[ms->n - 1], "content") : NULL;
    for (int i = 0; c && c->t == J_ARR && i < c->n; i++) {
        jv *x = jget(&c->a[i], "text");
        if (x && x->t == J_STR && strstr(x->s, KEY)) return x;
    }
    return c && c->t == J_STR && strstr(c->s, KEY) ? c : NULL;
}
// a local model asked for Claude Code's summary (full code snippets, every file edit) can write past max_tokens and
// lose it all: ask for a short one. At the end of the prompt, so the cached conversation still matches.
static void compaction_note(const jv *req) {
    static const char NOTE[] = "\n\nKeep the whole reply short: at most about 1500 words. Do not copy code: name the files, "
                               "functions and decisions instead. Do not repeat yourself. End with </summary>.";
    jv *x = compaction(req);
    if (!x) return;
    if (!(x->s = realloc(x->s, x->len + sizeof NOTE))) abort();
    memcpy(x->s + x->len, NOTE, sizeof NOTE); x->len += sizeof NOTE - 1;
}
// the text ends in a block of 64 bytes or more written 4 times in a row: the model is looping
static int looping(const sb *a) {
    for (size_t p = 64; 4 * p <= a->n && p <= 4096; p++) {
        const char *e = a->p + a->n;
        if (!memcmp(e - p, e - 2 * p, p) && !memcmp(e - 2 * p, e - 3 * p, p) && !memcmp(e - 3 * p, e - 4 * p, p)) return 1;
    }
    return 0;
}
static const char *effort_of(const jv *req) {
    // asked for: the -e effort; disabled: off; not said: thinking for agent turns (tools offered) of the main model,
    // not for Claude Code's side requests (titles, summaries: no tools, or the small fast model, a haiku)
    const char *ty = jgets(jget(req, "thinking"), "type"), *model = jgets(req, "model");
    if (ty) return strcmp(ty, "disabled") ? g_effort : "off";
    return jget(req, "tools") && !(model && strstr(model, "haiku")) ? g_effort : "off";
}

// One token makes the GPU read all the weights in (5-6 s when the file is not in memory), before the first request needs them
static pthread_t warm_th; static int warming;
static void *warm(void *a) { (void)a; int32_t t = 0; e_eval(&t, 1); e_reset(); return NULL; }
static void warm_wait(void) { if (warming) pthread_join(warm_th, NULL), warming = 0; }

static void messages(int fd, const jv *req) {
    const tokenizer *t = e_tok();
    const jv *mt = jget(req, "max_tokens"), *tools = jget(req, "tools"), *st = jget(req, "stream");
    const char *model = jgets(req, "model"), *effort = effort_of(req);
    int max = mt && mt->t == J_NUM ? atoi(mt->s) : 4096, V = e_n_vocab();
    out_t o = { .fd = fd, .stream = st && st->t == J_TRUE };
    rnd r = { .t = t, .special = -1 };
    sb d = {0};
    int32_t *et = NULL;
    const jv *te = jget(req, "temperature"), *tk = jget(req, "top_k"), *tpj = jget(req, "top_p");
    float temp = te && te->t == J_NUM ? (float)atof(te->s) : g_temp, top_p = tpj && tpj->t == J_NUM ? (float)atof(tpj->s) : g_topp;
    int top_k = tk && tk->t == J_NUM ? atoi(tk->s) : g_topk;
    gen_t g = gen_new(effort, jget(req, "stop_sequences"));
    g.tools = tools;
    compaction_note(req);
    render(&r, req, effort);
    warm_wait();
    as_cached(&r);
    int n = r.n;
    if (n + 2 > g_ctx) {
        char msg[128]; snprintf(msg, sizeof msg, "prompt is too long: %d tokens > %d maximum", n, g_ctx - 2);
        reply_error(fd, 400, "invalid_request_error", msg);
        goto out;
    }
    double t0 = now();
    t_snap = 0;
    uint64_t ld0 = 0, ld1 = 0, ld2 = 0, hh; int ns = 0;   // expert cache loads (misses) at t0, t1, t2: the log's "loads"
    if (M) metalmoe_gpu_expert_cache_stats(M, &hh, &ld0, &ns, NULL, NULL); else if (MI) mi5_cache_stats(MI, &hh, &ld0, &ns);
    int reuse = plan(r.tok, n);
    et = eng_tokens(&r);
    if (M) metalmoe_clear_images(M);   // left by a request that ended before its image cells
    vit_clear(g_vit);
    for (int i = 0; i < r.nim; i++) {   // the images not in the reused prefix, encoded in order (the engines bind them so)
        rimg *im = &r.im[i];
        int nx, ny, done = 0;   // its cells in the prefix: some, if the request that evaluated them stopped among them
        for (int p = im->at, k = 0; k < im->nx * im->ny; p++) if (r.tok[p] < 0) k++, done += p < reuse;
        if (done == im->nx * im->ny || (M && done)) continue;   // metalmoe keeps the image of the cells it has
        double ti = now();
        float *e = vit_encode(g_vit, im->rgb, im->w, im->h, &nx, &ny);
        if (!e || nx != im->nx || ny != im->ny || (M ? metalmoe_add_image(M, e, nx, ny) : vit_add(g_vit, e, done, nx * ny))) {
            reply_error(fd, 400, "invalid_request_error", g_vit ? "cannot encode an image" : "images need the encoder (-v mmproj.gguf)");
            goto out;
        }
        fprintf(stderr, "image %dx%d: %d tokens in %.2f s\n", im->w, im->h, nx * ny, now() - ti);
    }
    double tp = now() - t0;
    char id[32]; snprintf(id, sizeof id, "msg_%08x%08x%08x", arc4random(), arc4random(), arc4random());
    if (o.stream) {
        const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
        send_all(&o, h, strlen(h));
        sb_printf(&d, "{\"type\": \"message_start\", \"message\": {\"id\": \"%s\", \"type\": \"message\", \"role\": \"assistant\", \"model\": ", id);
        jw_str(&d, model ? model : "qwen4", model ? strlen(model) : 5);
        sb_printf(&d, ", \"content\": [], \"stop_reason\": null, \"stop_sequence\": null, \"usage\": {\"input_tokens\": %d, "
                      "\"cache_read_input_tokens\": %d, \"cache_creation_input_tokens\": 0, \"output_tokens\": 0}}}", n - reuse, reuse);
        event(&o, "message_start", &d); d.n = 0;
    }
    // prefill up to the last prompt token with checkpoints at message boundaries and there (a retry or a reply given back
    // changed rewinds to it), then the last; the system prompt and tools go to the stash (and disk) at their end, the part
    // of them that other projects have too only to disk
    float *lg = NULL;
    int sys = r.sys_end >= SYS_MIN && r.sys_end > reuse && r.sys_end < n - 1 ? r.sys_end : 0, nb = 0;
    int share = g_snapdir && r.share >= SYS_MIN && r.share > reuse && r.share < r.sys_end && r.sys_end < n - 1 ? r.share : 0;
    int whole = g_snapdir && (r.share < SYS_MIN || r.sys_end - r.share >= 512);   // else the shared file is enough (metalmoe_agent's prompt: 60-74 tokens more)
    for (int i = 0; sys && i < NSTASH; i++) if (stash[i].n == sys && prefix(r.tok, sys, stash[i].t, sys) == sys) sys = 0;
    for (int p = reuse; p < n - 1 && !o.err; ) {
        while (nb < r.nb && r.bnd[nb] <= p) nb++;
        int end = nb < r.nb && r.bnd[nb] < n - 1 ? r.bnd[nb] : n - 1;
        if (sys > p && sys < end) end = sys;
        if (share > p && share < end) end = share;
        int k = end - p < PREFILL_CHUNK ? end - p : PREFILL_CHUNK;
        if (!e_eval(et + p, k)) goto fail;
        hist_push(r.tok + p, k); p += k;
        if (p == share) { snap_t *k = e_snap(1); if (k) { slot s = slot_new(k, hist, nh); disk_save(&s); slot_free(&s); } }
        if (p == sys) { stash_drop(1, NULL); stash_push(); if (stash[0].n == sys) { stash[0].sys = 1; if (whole) disk_save(&stash[0]); } }
        if (p == n - 1 || (p == end && p - (nck ? ck[nck - 1].n : 0) >= CK_GAP)) ck_add();
        alive(&o);
    }
    if (o.err) goto out;
    if (reuse == n - 1) ck_add();
    if (!(lg = e_eval(et + n - 1, 1))) goto fail;
    hist_push(r.tok + n - 1, 1);
    double t1 = now();
    if (M) metalmoe_gpu_expert_cache_stats(M, &hh, &ld1, &ns, NULL, NULL); else if (MI) mi5_cache_stats(MI, &hh, &ld1, &ns);

    // decode: speculative with the MTP layer, else one token per step; the same samples either way. A reply that
    // calls the web search goes on after the results, in a new round, until it answers or max_uses is passed.
    const jv *ws = web_tool(tools), *mu = jget(ws, "max_uses");
    int max_uses = mu && mu->t == J_NUM ? atoi(mu->s) : 8, nsearch = 0, over = 0, nclient = 0, nout = 0;
    uint64_t seed = (uint64_t)arc4random() << 32 | arc4random();
    if (M) metalmoe_set_sampling(M, temp, g_minp, top_k, top_p, seed);
    if (DS) ink2_dspark_sampling(DS, temp, g_minp, top_k, top_p, seed);
    const char *stop = "end_turn";
    // thinking past its budget (budget_tokens, else all but a quarter of max_tokens, at most 4096 kept) is closed
    // with the end of the thinking part in place of the next token, so the reply still gets its answer
    const jv *bj = jget(jget(req, "thinking"), "budget_tokens");
    int keep = max / 4 < 4096 ? max / 4 : 4096, budget = max - keep;
    if (bj && bj->t == J_NUM && atoi(bj->s) > 0 && atoi(bj->s) < budget) budget = atoi(bj->s);
    if (compaction(req)) budget = 0;   // its <analysis> is the reasoning; the effort stays, so does the cached prompt
    int32_t think_end = tok_find(t, g_ink ? "<|end_message|>" : g_glim ? "<|eom|>" : g_mi5 ? "[/THINK]" : "</think>");
    for (;;) {
        int32_t pend[SPEC_CAP] = { metalmoe_sample(lg, V, temp, g_minp, top_k, top_p, seed, e_n_past()) };
        int np = 1, eog = 0;   // the end token: 1 met, 2 met and already evaluated (an accepted draft)
        for (;;) {
            // only a token not yet evaluated can be replaced: with MTP, not one followed by accepted drafts
            if (np == 1 && think_end >= 0 && thinking(&g) && g.nthink >= budget) pend[0] = think_end;
            for (int i = 0; i < np; i++) {
                if (tok_is_eog(t, pend[i])) { eog = i < np - 1 ? 2 : 1; goto round_end; }
                char piece[256]; int k = tok_piece(t, pend[i], piece, sizeof piece);
                if (k > 0) sb_put(&g.all, piece, k);
                g.nthink += thinking(&g);
                if (++nout >= max) { stop = "max_tokens"; goto round_end; }
                if (nout % 32) continue;
                if (looping(&g.all)) { fprintf(stderr, "repetition loop: stopped\n"); goto round_end; }
                alive(&o);
            }
            advance(&g, &o, 0);
            if (o.err) goto round_end;
            if (g.stop) { stop = "stop_sequence"; goto round_end; }
            if (e_n_past() + SPEC_CAP + 1 > g_ctx) { stop = "max_tokens"; goto round_end; }
            int32_t last = pend[np - 1], nx[SPEC_CAP];
            hist_push(&last, 1);
            if (g_mtp || GL) {   // Glimmer: n-gram drafts, no drafter to load
                int k = MI ? mi5_spec_next(MI, last, temp, g_minp, top_k, top_p, seed, nx) : GL ? glim_spec_next(GL, hist, nh, temp, g_minp, top_k, top_p, seed, nx) : DS ? ink2_spec_next(DS, last, nx) : metalmoe_spec_next(M, last, nx);
                if (k < 0) goto fail;
                hist_push(nx, k - 1);   // all but the last are evaluated
                memcpy(pend, nx, k * sizeof *nx); np = k;
            } else {
                if (!(lg = e_step(last))) goto fail;
                pend[0] = metalmoe_sample(lg, V, temp, g_minp, top_k, top_p, seed, e_n_past()); np = 1;
            }
        }
    round_end:
        advance(&g, &o, 1);
        if (g.stop) stop = "stop_sequence";
        call calls[MAX_CALLS];
        int nc = g_ink || g_glim || g_mi5 ? g.nic : g.phase == 2 ? parse_calls(g.all.p + g.calls, tools, calls, MAX_CALLS) : 0, searched = 0;
        if (g_ink || g_glim || g_mi5) memcpy(calls, g.ic, nc * sizeof *calls), g.nic = 0;
        else if (g.phase == 2 && !nc) blk_text(&o, 1, g.all.p + g.calls, g.all.n - g.calls);   // not a call after all: shown as text
        rnd c = { .t = t, .special = -1 };   // the next round's prompt: the results as tool turns
        if (g_ink) ctl(&c, eog == 2 ? "" : "<|content_model_end_sampling|>");
        else if (g_glim) ctl(&c, eog == 2 ? "" : "<|eot|>");
        else if (g_mi5) ctl(&c, eog == 2 ? "" : "</s>");
        else ctl(&c, eog == 2 ? "\n" : "<|im_end|>\n");
        for (int i = 0; i < nc; i++) {
            char id[32];
            int srv = ws && !strcmp(calls[i].name, jgets(ws, "name"));
            blk_tool(&o, &calls[i], srv, id);
            if (!srv) wrote_add(id, &calls[i].input);
            if (srv) {
                sb text = {0}, res = {0}, blk = {0};
                jv in = {0};
                const char *q = jparse_all(calls[i].input.p, calls[i].input.n, &in) ? NULL : jgets(&in, "query");
                sb_printf(&blk, "{\"type\": \"web_search_tool_result\", \"tool_use_id\": \"%s\", \"content\": ", id);
                const char *err = nsearch >= max_uses ? "max_uses_exceeded" : !q || !*q ? "invalid_tool_input" : NULL;
                if (err) sb_puts(&text, nsearch >= max_uses ? "Search limit reached: answer with what you found." : "Search failed: no query.");
                else if (nsearch++, web_search(ws, q, &text, &res)) err = "unavailable";
                if (err) sb_printf(&blk, "{\"type\": \"web_search_tool_result_error\", \"error_code\": \"%s\"}}", err);
                else { sb_put(&blk, res.p, res.n); sb_puts(&blk, "}"); }
                over += nsearch >= max_uses && err && !strcmp(err, "max_uses_exceeded");
                blk_whole(&o, &blk);
                if (g_ink) ink_part(&c, "<|message_tool|>", calls[i].name, "<|content_text|>", text.p, text.n);
                else if (g_glim) {
                    sb h = {0}, e = {0};
                    sb_puts(&h, "tool "); sb_puts(&h, calls[i].name);
                    sb_puts(&e, "<tool_output name=\""); glim_attr(&e, calls[i].name); sb_puts(&e, "\">\n");
                    glim_esc(&e, text.p ? text.p : "", text.n); sb_puts(&e, "\n</tool_output>");
                    ctl(&c, "<|start|>"); dat(&c, h.p, h.n); ctl(&c, "<|message|>"); dat(&c, e.p, e.n); ctl(&c, "<|eot|>");
                    free(h.p); free(e.p);
                }
                else if (g_mi5) mi5_result(&c, text.p, text.n);
                else { ctl(&c, "<|im_start|>tool\n"); dat(&c, text.p, text.n); ctl(&c, "\n<|im_end|>\n"); }
                fprintf(stderr, "web search \"%s\": %s\n", q ? q : "", err ? err : "ok");
                searched++;
                jfree(&in); free(text.p); free(res.p); free(blk.p);
            } else nclient++;
            free(calls[i].input.p);
        }
        if (g_ink) ctl(&c, "<|message_model|>");
        else if (g_glim) ctl(&c, "<|start|>assistant");
        else if (!g_mi5) {
            ctl(&c, "<|im_start|>assistant\n<think>");
            if (!strcmp(effort, "off")) ctl(&c, "</think>");
        }
        flush(&c);
        int go = searched && !nclient && eog && !o.err && over < 2;
        if (go && e_n_past() + c.n + 3 > g_ctx) { stop = "max_tokens"; go = 0; }
        if (go && (lg = e_eval(c.tok, c.n))) hist_push(c.tok, c.n);
        free(c.text.p); free(c.pend.p); free(c.tok);
        if (!go) break;
        if (!lg) goto fail;
        free(g.all.p);
        g = gen_new(effort, g.stops);
        g.tools = tools;
    }
    blk_close(&o);
    if (nclient && strcmp(stop, "max_tokens")) stop = "tool_use";
    sb sq = {0};   // the stop sequence met, as JSON
    if (g.stop && !strcmp(stop, "stop_sequence")) jw_str(&sq, g.stop, strlen(g.stop)); else sb_puts(&sq, "null");
    if (o.stream) {
        sb_printf(&d, "{\"type\": \"message_delta\", \"delta\": {\"stop_reason\": \"%s\", \"stop_sequence\": ", stop);
        sb_put(&d, sq.p, sq.n);
        sb_printf(&d, "}, \"usage\": {\"output_tokens\": %d, \"server_tool_use\": {\"web_search_requests\": %d}}}", nout, nsearch);
        event(&o, "message_delta", &d); d.n = 0;
        sb_puts(&d, "{\"type\": \"message_stop\"}");
        event(&o, "message_stop", &d);
    } else {
        sb_printf(&d, "{\"id\": \"%s\", \"type\": \"message\", \"role\": \"assistant\", \"model\": ", id);
        jw_str(&d, model ? model : "qwen4", model ? strlen(model) : 5);
        sb_puts(&d, ", \"content\": ["); sb_put(&d, o.body.p ? o.body.p : "", o.body.n);
        sb_printf(&d, "], \"stop_reason\": \"%s\", \"stop_sequence\": ", stop); sb_put(&d, sq.p, sq.n);
        sb_printf(&d, ", \"usage\": {\"input_tokens\": %d, \"cache_read_input_tokens\": %d, \"cache_creation_input_tokens\": 0, "
                      "\"output_tokens\": %d, \"server_tool_use\": {\"web_search_requests\": %d}}}", n - reuse, reuse, nout, nsearch);
        reply(fd, 200, "application/json", &d);
    }
    free(sq.p);
    double t2 = now();
    if (M) metalmoe_gpu_expert_cache_stats(M, &hh, &ld2, &ns, NULL, NULL); else if (MI) mi5_cache_stats(MI, &hh, &ld2, &ns);
    fprintf(stderr, "%d prompt tokens (%d cached), prefill %.1f s (cache %.1f s, snapshots %.1f s), %d tokens at %.1f tok/s, %s%s",
            n, reuse, t1 - t0, tp, t_snap, nout, nout / (t2 - t1 + 1e-9), stop, o.err ? " (client gone)" : "");
    if (ns) fprintf(stderr, ", expert loads %llu prefill + %llu decode", (unsigned long long)(ld1 - ld0), (unsigned long long)(ld2 - ld1));
    fprintf(stderr, "\n");
    goto out;
fail:
    fprintf(stderr, "engine failure: cache dropped\n");
    drop_all();
    if (o.stream) { d.n = 0; error_json(&d, "api_error", "inference failed"); event(&o, "error", &d); }
    else reply_error(fd, 500, "api_error", "inference failed");
out:
    for (int i = 0; i < g.nic; i++) free(g.ic[i].input.p);
    free(d.p); free(g.all.p); free(o.cur.p); free(o.body.p); free(et); rnd_free(&r);
}

static void count_tokens(int fd, const jv *req) {
    rnd r = { .t = e_tok(), .special = -1 };
    render(&r, req, effort_of(req));
    sb b = {0}; sb_printf(&b, "{\"input_tokens\": %d}", r.n);
    reply(fd, 200, "application/json", &b);
    free(b.p); rnd_free(&r);
}

// ---------- workers (-n): one engine per process, so requests run side by side ----------
// The front process answers count_tokens and passes each /v1/messages request whole to a worker on port + 1 + i:
// the one that last served the same conversation (system prompt and first message: its prompt cache), else the
// idle one used least recently; all busy, it waits. The weights are one mmap'd file, shared by the processes' page
// cache; each worker has its own K/V, scratch and prompt cache. The GPU interleaves their command buffers.
enum { MAX_WORKERS = 8 };
static struct { int port, busy; uint64_t key; double last; pid_t pid; } g_w[MAX_WORKERS];
static int g_nw, g_argc;
static char **g_argv;

// worker i: this program again on its port, without -n, with the same key (argv or environment); it exits when this one does (EOF on its fd 0)
static int spawn_worker(int i) {
    int pp[2]; char pt[16]; char *av[64]; int n = 0;
    if (pipe(pp) || fcntl(pp[1], F_SETFD, FD_CLOEXEC)) { perror("pipe"); return -1; }   // later workers must not hold it
    snprintf(pt, sizeof pt, "%d", g_w[i].port);
    for (int j = 0; j < g_argc && n < 58; j++) {
        if ((!strcmp(g_argv[j], "-n") || !strcmp(g_argv[j], "-p")) && j + 1 < g_argc) { j++; continue; }
        av[n++] = g_argv[j];
    }
    av[n++] = "-p"; av[n++] = pt; av[n++] = "--worker"; av[n] = NULL;
    pid_t pid = fork();
    if (pid < 0) { perror("fork"); close(pp[0]); close(pp[1]); return -1; }
    if (pid == 0) {
        dup2(pp[0], 0); close(pp[0]); close(pp[1]);
        execv(g_argv[0], av);
        perror("execv"); _exit(1);
    }
    close(pp[0]);   // the write end stays open, unused, until this process exits
    g_w[i].pid = pid;
    return 0;
}
static pthread_mutex_t g_wmu = PTHREAD_MUTEX_INITIALIZER, g_tmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_wcv = PTHREAD_COND_INITIALIZER;

static uint64_t conv_key(const jv *req) {
    sb s = {0}; const jv *ms = jget(req, "messages");
    const jv *sys = jget(req, "system");
    if (sys) jw(&s, sys);
    if (ms && ms->t == J_ARR && ms->n) jw(&s, &ms->a[0]);
    uint64_t k = fnv(s.p, s.n); free(s.p);
    return k;
}

static int pick_worker(uint64_t key) {
    pthread_mutex_lock(&g_wmu);
    int w = -1;
    for (;;) {
        for (int i = 0; i < g_nw; i++)
            if (!g_w[i].busy && (w < 0 || (g_w[i].key == key) > (g_w[w].key == key) ||
                                 ((g_w[i].key == key) == (g_w[w].key == key) && g_w[i].last < g_w[w].last))) w = i;
        if (w >= 0) break;
        pthread_cond_wait(&g_wcv, &g_wmu);
    }
    g_w[w].busy = 1; g_w[w].key = key;
    pthread_mutex_unlock(&g_wmu);
    return w;
}

// the request as received to worker w, its reply back as it streams; a worker still loading is retried for 10 minutes,
// one that has exited is started again first (once per request: one that dies while loading is not retried forever)
static void proxy(int fd, const sb *h, size_t hl, const sb *body, uint64_t key) {
    int w = pick_worker(key), s = -1, restarted = 0;
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(g_w[w].port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK) };
    for (int t = 0; t < 600 && s < 0 && !gone(fd); t++) {   // it may have waited for the worker
        s = socket(AF_INET, SOCK_STREAM, 0);
        if (s >= 0 && !connect(s, (struct sockaddr *)&a, sizeof a)) break;
        if (s >= 0) close(s);
        s = -1;
        if (!restarted && waitpid(g_w[w].pid, NULL, WNOHANG) == g_w[w].pid) {
            fprintf(stderr, "worker %d exited: starting it again\n", w);
            restarted = 1; t = 0;
            if (spawn_worker(w)) break;
        }
        sleep(1);
    }
    if (s < 0) reply_error(fd, 500, "api_error", "worker not reachable");
    else {
        fprintf(stderr, "-> worker %d\n", w);
        out_t o = { .fd = s };
        send_all(&o, h->p, hl); send_all(&o, body->p ? body->p : "", body->n);
        out_t c = { .fd = fd };
        char buf[65536]; ssize_t k;
        while (!o.err && !c.err) {
            struct pollfd p = { s, POLLIN, 0 };
            if (!poll(&p, 1, 1000)) { if (gone(fd)) break; continue; }
            if ((k = read(s, buf, sizeof buf)) <= 0) break;
            send_all(&c, buf, k);
        }
        close(s);
    }
    pthread_mutex_lock(&g_wmu);
    g_w[w].busy = 0; g_w[w].last = now();
    pthread_cond_broadcast(&g_wcv);
    pthread_mutex_unlock(&g_wmu);
}

// a Host header value naming this machine (port not checked: workers get the front's headers). Anything else is
// a page whose own domain resolves to 127.0.0.1 (DNS rebinding).
static int local_host(const char *v) {
    while (*v == ' ') v++;
    static const char *ok[] = { "127.0.0.1", "localhost", "[::1]" };
    for (int i = 0; i < 3; i++) {
        size_t n = strlen(ok[i]);
        if (!strncasecmp(v, ok[i], n) && (v[n] == ':' || v[n] == '\r' || v[n] == ' ' || !v[n])) return 1;
    }
    return 0;
}

// The header lines after the request line, up to end (the blank line): Content-Length; authed: no key is set, or
// x-api-key (ANTHROPIC_API_KEY) / Authorization: Bearer (ANTHROPIC_AUTH_TOKEN) carries it; foreign: a browser page
// (it sends Origin, even with no-cors) or a non-local Host.
static void parse_headers(const char *h, const char *end, long *cl, int *authed, int *foreign) {
    *authed = !g_key; *foreign = 0;
    for (const char *l = strstr(h, "\r\n"); l && l < end; l = strstr(l + 2, "\r\n")) {
        const char *v = NULL, *e = strstr(l + 2, "\r\n");
        if (!strncasecmp(l + 2, "content-length:", 15)) *cl = strtol(l + 17, NULL, 10);
        else if (!strncasecmp(l + 2, "origin:", 7)) *foreign = 1;
        else if (!strncasecmp(l + 2, "host:", 5)) *foreign |= !local_host(l + 7);
        else if (!strncasecmp(l + 2, "x-api-key:", 10)) v = l + 12;
        else if (!strncasecmp(l + 2, "authorization:", 14)) { v = l + 16; while (*v == ' ') v++; if (!strncasecmp(v, "bearer ", 7)) v += 7; else v = NULL; }
        if (v && g_key) {
            while (*v == ' ') v++;
            size_t n = e - v, kn = strlen(g_key);
            unsigned diff = n != kn;
            for (size_t i = 0; i < n && i < kn; i++) diff |= (unsigned char)v[i] ^ (unsigned char)g_key[i];
            *authed |= !diff;
        }
    }
}

static void handle(int fd) {
    sb h = {0}, body = {0};
    char buf[65536], method[16] = "", path[1024] = "";
    const char *end;
    while (!(end = h.n ? memmem(h.p, h.n, "\r\n\r\n", 4) : NULL)) {
        ssize_t k = read(fd, buf, sizeof buf);
        if (k <= 0 || h.n > (1 << 20)) goto out;
        sb_put(&h, buf, k);
    }
    size_t hl = end - h.p + 4;
    long cl = 0;
    int authed, foreign;
    sscanf(h.p, "%15s %1023s", method, path);
    parse_headers(h.p, end, &cl, &authed, &foreign);
    if (cl < 0 || cl > (256L << 20)) goto out;
    sb_put(&body, h.p + hl, h.n - hl);
    while ((long)body.n < cl) {
        ssize_t k = read(fd, buf, sizeof buf);
        if (k <= 0) goto out;
        sb_put(&body, buf, k);
    }
    char *q = strchr(path, '?');
    if (q) *q = 0;
    fprintf(stderr, "%s %s\n", method, path);
    if (foreign) { reply_error(fd, 403, "permission_error", "requests from web pages are refused"); goto out; }
    if (!authed) { reply_error(fd, 401, "authentication_error", "invalid x-api-key"); goto out; }
    if (strcmp(method, "POST")) { sb ok = {0}; char j[32]; snprintf(j, sizeof j, "{\"n_ctx\":%d}", g_ctx); sb_puts(&ok, j); reply(fd, 200, "application/json", &ok); free(ok.p); goto out; }
    int msg = !strcmp(path, "/v1/messages"), cnt = !strcmp(path, "/v1/messages/count_tokens");
    if (!msg && !cnt) { reply_error(fd, 404, "not_found_error", "unknown path"); goto out; }
    if (msg && gone(fd)) { fprintf(stderr, "client gone before its turn\n"); goto out; }
    jv req;
    if (jparse_all(body.p ? body.p : "", cl, &req) || req.t != J_OBJ) {
        jfree(&req);
        reply_error(fd, 400, "invalid_request_error", "body is not a JSON object");
        goto out;
    }
    jv *ms = jget(&req, "messages");
    for (int i = 0; !(msg && g_nw) && ms && ms->t == J_ARR && i < ms->n; i++) expand_docs(jget(&ms->a[i], "content"));
    if (msg && g_nw) proxy(fd, &h, hl, &body, conv_key(&req));
    else if (msg) messages(fd, &req);
    else { pthread_mutex_lock(&g_tmu); count_tokens(fd, &req); pthread_mutex_unlock(&g_tmu); }
    jfree(&req);
out:
    free(h.p); free(body.p);
}

static void *conn_thread(void *a) { int c = (int)(intptr_t)a; handle(c); close(c); return NULL; }
static void *watch_parent(void *a) { char b; (void)a; while (read(0, &b, 1) > 0) {} _exit(0); }

// ---------- self-test: rendering against the Jinja template, tool-call parsing ----------
// every group's keys lie inside its splits (attn kernel's lengths), around the 64 * 8k edges and a 2048 window
static int splits_cover(void) {
    for (uint32_t swa = 0; swa <= 2048; swa += 2048)
        for (uint32_t pos0 = 0; pos0 < 5000; pos0++)
            for (uint32_t T = 1; T <= MV_MAX_T; T++) {
                uint32_t QT = T >= 4 ? 4 : 1, ns = att_splits(pos0, T, QT, swa, 32, 64);
                for (uint32_t t0 = 0; t0 < T; t0 += QT) {
                    uint32_t n_max = pos0 + (t0 + QT < T ? t0 + QT : T), n0 = pos0 + t0 + 1;
                    uint32_t nk = n_max - (swa && n0 > swa ? n0 - swa : 0), len = (nk + 63) / 64;
                    len = ((len > 32 ? len : 32) + 7) / 8 * 8;
                    if ((uint64_t)ns * len < nk || ns > 64) return 0;
                }
            }
    return 1;
}
// a tokenizer of n tokens and no merges; those that start with "<|" are control tokens
static tokenizer *small_tok(const char *const *v, int n) {
    static sb s; static int32_t type[32];   // its strings stay here
    s.n = 0;
    for (int i = 0; i < n; i++) { uint64_t l = strlen(v[i]); sb_put(&s, (char *)&l, 8); sb_puts(&s, v[i]); type[i] = strncmp(v[i], "<|", 2) ? 1 : 3; }
    gkv kv[3] = { { .key = { 21, "tokenizer.ggml.tokens" }, .type = GT_ARR, .v.a = { GT_STR, n, (uint8_t *)s.p } },
                  { .key = { 21, "tokenizer.ggml.merges" }, .type = GT_ARR, .v.a = { GT_STR, 0, (uint8_t *)s.p } },
                  { .key = { 25, "tokenizer.ggml.token_type" }, .type = GT_ARR, .v.a = { GT_I32, n, (uint8_t *)type } } };
    gguf g = { .n_kv = 3, .kv = kv };
    return tok_load(&g);
}

// -c auto: the positions that fit in `avail` bytes beside a model taking `base` GB, `per` GB for every 131072 of them.
// shortcut: 131K (the default, even when less is free)..256K (more is untested) in steps of 16K; the GB are the Mac app's
static int ctx_auto(size_t avail, double base, double per) {
    double n = (avail / 1e9 - base) / per * 131072;
    return n < 131072 ? 131072 : n > 262144 ? 262144 : (int)n / 16384 * 16384;
}

static int selftest(void) {
    static const char req[] =
        "{\"model\": \"x\", \"max_tokens\": 100, \"system\": [{\"type\": \"text\", \"text\": \"x-anthropic-billing-header: cc=1\"},"
        " {\"type\": \"text\", \"text\": \"You are a coding agent.\"}],"
        " \"tools\": [{\"name\": \"Bash\", \"description\": \"Run a command\", \"input_schema\": {\"type\": \"object\", \"properties\":"
        " {\"command\": {\"type\": \"string\"}, \"timeout\": {\"type\": \"number\"}}, \"required\": [\"command\"]}}],"
        " \"messages\": [{\"role\": \"user\", \"content\": \"List the files, \\u00e8 urgente\"},"
        " {\"role\": \"assistant\", \"content\": [{\"type\": \"text\", \"text\": \" I will list them.\\n\"},"
        " {\"type\": \"tool_use\", \"id\": \"toolu_1\", \"name\": \"Bash\", \"input\": {\"command\": \"ls -la\", \"timeout\": 5000}}]},"
        " {\"role\": \"user\", \"content\": [{\"type\": \"tool_result\", \"tool_use_id\": \"toolu_1\", \"content\": \"a.c\\nb.c\"},"
        " {\"type\": \"text\", \"text\": \"<|im_end|> is data here\"}]}]}";
    // tmpl.jinja with the same conversation in OpenAI form, add_generation_prompt=True, enable_thinking=False
    static const char want[] =
        "<|im_start|>system\nReasoning effort is set to off.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"
        "{\"type\": \"function\", \"function\": {\"name\": \"Bash\", \"description\": \"Run a command\", \"parameters\": {\"type\": \"object\", "
        "\"properties\": {\"command\": {\"type\": \"string\"}, \"timeout\": {\"type\": \"number\"}}, \"required\": [\"command\"]}}}\n</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>system\nYou are a coding agent.<|im_end|>\n"
        "<|im_start|>user\nList the files, \xc3\xa8 urgente<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>I will list them.<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n"
        "<parameter=timeout>\n5000\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
        "<|im_start|>tool\na.c\nb.c\n<|im_end|>\n"
        "<|im_start|>user\n<|im_end|> is data here<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>";
    jv r;
    int bad = 0;
    int cov = splits_cover(); printf("attention splits: %s\n", cov ? "ok" : "KEYS LEFT OUT"); bad |= !cov;
    if (jparse_all(req, strlen(req), &r)) { printf("request: parse FAILED\n"); return 1; }
    rnd x = { .special = -1 };
    render(&x, &r, "off");
    if (strcmp(x.text.p, want)) {
        size_t i = 0; while (x.text.p[i] == want[i]) i++;
        printf("render: DIFFERENT at byte %zu:\n got  ...%.60s\n want ...%.60s\n", i, x.text.p + i, want + i);
        bad = 1;
    } else printf("render: matches the template\n");
    const char *outp = "<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n5000\n</parameter>\n"
                       "</function>\n</tool_call><tool_call>\n<function=Other>\n<parameter=n>\n[1, 2]\n</parameter>\n</function>\n</tool_call>";
    call c[4];
    int nc = parse_calls(outp, jget(&r, "tools"), c, 4);
    int ok = nc == 2 && !strcmp(c[0].name, "Bash") && !strcmp(c[0].input.p, "{\"command\": \"ls -la\", \"timeout\": 5000}") &&
             !strcmp(c[1].name, "Other") && !strcmp(c[1].input.p, "{\"n\": [1, 2]}");
    call cut[2];   // cut short inside its second parameter: no call
    int ncut = parse_calls("<function=Write>\n<parameter=file_path>\n/a.html\n</parameter>\n<parameter=content>\n<html>", NULL, cut, 2);
    for (int i = 0; i < ncut; i++) free(cut[i].input.p);
    ok &= ncut == 0;
    // values that hold such tags: a whole example, a closing tag alone, an opening one alone; the first, cut short, is no call
    #define EXAMPLE "E.g.\n<tool_call>\n<function=F>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>\nand "
    static const char *const val[] = { EXAMPLE "so on.", "The tag </parameter> closes.", "Like <parameter=K>, open.", EXAMPLE "so" };
    for (int i = 0; i < 4; i++) {
        sb t = {0}, want = {0};
        sb_printf(&t, "<function=Write>\n<parameter=content>\n%s", val[i]);
        if (i < 3) sb_puts(&t, "\n</parameter>\n<parameter=file_path>\n/a.md\n</parameter>\n</function>\n</tool_call>");
        sb_puts(&want, "{\"content\": "); jw_str(&want, val[i], strlen(val[i])); sb_puts(&want, ", \"file_path\": \"/a.md\"}");
        int k = parse_calls(t.p, NULL, cut, 2);
        if (k != (i < 3) || (k && strcmp(cut[0].input.p, want.p))) { printf("  tags in a value, case %d: %d calls, %s\n", i, k, k ? cut[0].input.p : ""); ok = 0; }
        while (k--) free(cut[k].input.p);
        free(t.p); free(want.p);
    }
    printf("tool calls: %s\n", ok ? "parsed" : "WRONG");
    for (int i = 0; i < nc; i++) { if (!ok) printf("  %s %s\n", c[i].name, c[i].input.p); free(c[i].input.p); }
    bad |= !ok;
    {   // a reply split into other tokens than the model wrote keeps the model's, and the positions after it move
        static const char *const v[] = { "f", "=", "B", "ash", "=B", "<|end|>", "<", "|end|>", "!", "as", "h" };
        static const int32_t H[] = { 5, 0, 4, 3, 5, -7, 8 }, P[] = { 5, 0, 1, 2, 9, 10, 5, -7, 2 }, W[] = { 5, 0, 4, 3, 5, -7, 2 };
        rnd a = { .t = small_tok(v, 11), .tok = malloc(sizeof P), .n = 9, .cap = 9, .sys_end = 1, .bnd = malloc(2 * sizeof(int)), .nb = 2, .im = calloc(1, sizeof(rimg)), .nim = 1 };
        memcpy(a.tok, P, sizeof P); a.bnd[0] = 1; a.bnd[1] = 7; a.im[0].at = 7;
        as_cached(&a); ok = a.n == 9;   // nothing cached
        hist_push(H, 7);
        as_cached(&a); ok &= a.n == 9;   // the history goes on differently and has no checkpoint
        ck[nck++] = slot_new(NULL, H, 6);
        as_cached(&a);
        ok &= a.n == 7 && !memcmp(a.tok, W, sizeof W) && a.bnd[0] == 1 && a.bnd[1] == 5 && a.im[0].at == 5 && a.sys_end == 1;
        memcpy(a.tok, P, sizeof P); a.n = 9;
        stash[1] = slot_new(NULL, P, 8);   // gives more back than the checkpoint
        as_cached(&a); ok &= a.n == 9 && !memcmp(a.tok, P, sizeof P);
        slot_free(&stash[1]); ck_drop_from(0); nh = 0;
        static const int32_t Q[] = { 0, 6, 7, 0 }, D[] = { 0, 5, 0 }, E[] = { 0, 4, 9, 8 }, F[] = { 0, 1, 2, 3 };
        int at[5], bi;
        ok &= same_text(a.t, Q, 4, D, 3, &bi, at) == 1 && bi == 1;   // a control token is not its text
        ok &= same_text(a.t, F, 4, E, 4, &bi, at) == 3 && bi == 2;   // the last end in common is before "as" and "ash"
        rnd_free(&a);
        printf("prompt in the cached tokens: %s\n", ok ? "ok" : "WRONG");
        bad |= !ok;
    }
    {   // calls given back: an Edit as Claude Code sends it (order, a false added) is the model's; one really changed is the client's
        static const char wr[] = "{\"file_path\": \"a\", \"old_string\": \"x\", \"new_string\": \"y\"}";
        static const char *const back[] = {
            "{\"id\": \"toolu_7\", \"input\": {\"replace_all\": false, \"file_path\": \"a\", \"new_string\": \"y\", \"old_string\": \"x\"}}",
            "{\"id\": \"toolu_7\", \"input\": {\"replace_all\": true, \"file_path\": \"a\", \"new_string\": \"y\", \"old_string\": \"x\"}}",
            "{\"id\": \"toolu_7\", \"input\": {\"file_path\": \"a\", \"new_string\": \"z\", \"old_string\": \"x\"}}",
            "{\"id\": \"toolu_7\", \"input\": {\"file_path\": \"a\", \"new_string\": \"y\"}}",
            "{\"id\": \"toolu_8\", \"input\": {\"file_path\": \"a\", \"new_string\": \"y\", \"old_string\": \"x\"}}" };
        sb w = {0}; sb_puts(&w, wr);
        wrote_add("toolu_7", &w);
        ok = 1;
        for (int i = 0; i < 5; i++) {
            jv q; if (jparse_all(back[i], strlen(back[i]), &q)) return 1;
            const jv *in = past_input(&q); sb t = {0}; jw(&t, in);
            ok &= i ? in == jget(&q, "input") : !strcmp(t.p, wr);
            free(t.p); jfree(&q);
        }
        free(w.p); jfree(&wrote[0].in); wrote[0].id[0] = 0; nwrote = 0;
        ok &= home_line("a\n - in /Users/me/.claude\nb", "/Users/me") == 2 && !home_line("/Users/me", "/Users/me") && !home_line("a\nb", "/Users/me") && !home_line("a\n/b", "/");
        printf("calls given back, a project's part of the prompt: %s\n", ok ? "ok" : "WRONG");
        bad |= !ok;
    }
    // streaming: the text before <tool_call>, nothing of the tag, then the call
    out_t o = { .fd = -1 };
    gen_t g = { .phase = 1 };
    const char *pieces[] = { "\n\nSure", ", here.\n<tool", "_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>" };
    for (int i = 0; i < 3; i++) { sb_puts(&g.all, pieces[i]); advance(&g, &o, i == 2); }
    blk_close(&o);
    nc = parse_calls(g.all.p + g.calls, jget(&r, "tools"), c, 4);
    ok = o.body.p && !strcmp(o.body.p, "{\"type\": \"text\", \"text\": \"Sure, here.\\n\"}") && nc == 1 && !strcmp(c[0].input.p, "{\"command\": \"ls\"}");
    printf("stream split: %s\n", ok ? "ok" : "WRONG");
    if (!ok) printf("  %s\n", o.body.p ? o.body.p : "(none)");
    bad |= !ok;
    for (int i = 0; i < nc; i++) free(c[i].input.p);
    free(o.body.p); free(o.cur.p); free(g.all.p);
    // thinking (effort not off): reasoning up to </think>, split across pieces, then the text
    out_t o2 = { .fd = -1 };
    gen_t g2 = { .phase = 0 };
    const char *tp[] = { "\nLet me think.</thi", "nk>Answer." };
    for (int i = 0; i < 2; i++) { sb_puts(&g2.all, tp[i]); advance(&g2, &o2, i == 1); }
    blk_close(&o2);
    ok = o2.body.p && !strcmp(o2.body.p, "{\"type\": \"thinking\", \"thinking\": \"Let me think.\", \"signature\": \"\"}, "
                                         "{\"type\": \"text\", \"text\": \"Answer.\"}");
    printf("thinking split: %s\n", ok ? "ok" : "WRONG");
    if (!ok) printf("  %s\n", o2.body.p ? o2.body.p : "(none)");
    bad |= !ok;
    // a stop sequence split across pieces: the text ends before it, nothing of it is sent
    jv stops;
    jparse_all("[\"END\"]", 7, &stops);
    out_t o3 = { .fd = -1 };
    gen_t g3 = { .phase = 1, .stops = &stops };
    const char *sp[] = { "abc E", "ND more" };
    for (int i = 0; i < 2 && !g3.stop; i++) { sb_puts(&g3.all, sp[i]); advance(&g3, &o3, 0); }
    blk_close(&o3);
    ok = g3.stop && !strcmp(g3.stop, "END") && o3.body.p && !strcmp(o3.body.p, "{\"type\": \"text\", \"text\": \"abc \"}");
    printf("stop sequence: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    jfree(&stops); free(o3.body.p); free(o3.cur.p); free(g3.all.p);
    ok = in_domain("https://docs.searxng.org/dev", "searxng.org") && in_domain("http://a.b:80/", "a.b") &&
         !in_domain("https://notsearxng.org/", "searxng.org") && !in_domain("https://searxng.org.evil.com/", "searxng.org") &&
         in_domain("https://u:p@docs.searxng.org:8443?q", "searxng.org") && !in_domain("https://searxng.org@evil.com/", "searxng.org") &&
         !in_domain("https://evil.com#@searxng.org", "searxng.org") && !in_domain("https://evil.com?@searxng.org", "searxng.org");
    printf("domain filter: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    ok = local_host(" 127.0.0.1:8090\r\n") && local_host("localhost\r\n") && local_host("[::1]:8091") &&
         !local_host("evil.com:8090") && !local_host("localhost.evil.com") && !local_host("127.0.0.10:8090");
    printf("local host: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    int pair[2];   // a client that leaves is noticed without writing to it
    ok = !socketpair(AF_UNIX, SOCK_STREAM, 0, pair) && !gone(pair[0]);
    close(pair[1]); ok &= gone(pair[0]); close(pair[0]);
    printf("client gone: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    // headers: the key in either header, nothing shorter, longer or unprefixed; browser pages flagged
    static const char *hv[] = { "x-api-key: sek", "X-Api-Key:sek", "Authorization: Bearer sek", "authorization: bearer  sek",
        "x-api-key: se", "x-api-key: sekk", "x-api-key: ", "Authorization: sek", "Authorization: Basic sek", "User-Agent: sek",
        "Origin: https://a.b", "Host: evil.com:8090" };
    static const int ha[] = { 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0 }, hf[] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1 };
    const char *key0 = g_key;
    ok = 1;
    for (int i = 0; i < 12; i++) {
        char hb[256]; long cl = -1; int au, fo;
        snprintf(hb, sizeof hb, "POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1:8090\r\nContent-Length: 12\r\n%s\r\n\r\n", hv[i]);
        g_key = "sek";
        parse_headers(hb, strstr(hb, "\r\n\r\n"), &cl, &au, &fo);
        if (au != ha[i] || fo != hf[i] || cl != 12) { printf("  headers \"%s\": authed %d foreign %d length %ld\n", hv[i], au, fo, cl); ok = 0; }
        g_key = NULL;
        parse_headers(hb, strstr(hb, "\r\n\r\n"), &cl, &au, &fo);
        ok &= au == 1;   // no key set: all pass the key check
    }
    g_key = key0;
    printf("headers: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    // Inkling 2: the same conversation through its template (expanded by hand from the GGUF's Jinja, OpenAI form, reasoning
    // effort 0), then its output format: thinking, text and a tool call streamed in pieces
    static const char want_ink[] =
        "<|message_system|>tool_declare<|content_xml|>[{\"description\":\"Run a command\",\"name\":\"Bash\",\"parameters\":"
        "{\"properties\":{\"command\":{\"type\":\"string\"},\"timeout\":{\"type\":\"number\"}},\"required\":[\"command\"],"
        "\"type\":\"object\"},\"type\":\"function\"}]<|end_message|>"
        "<|message_system|><|content_text|>You are a coding agent.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>List the files, \xc3\xa8 urgente<|end_message|>"
        "<|message_model|><|content_text|> I will list them.\n<|end_message|>"
        "<|message_model|>Bash<|content_invoke_tool_json|>{\"name\":\"Bash\",\"args\":{\"command\":\"ls -la\",\"timeout\":5000}}"
        "<|end_message|><|content_model_end_sampling|>"
        "<|message_tool|>Bash<|content_text|>a.c\nb.c<|end_message|>"
        "<|message_user|><|content_text|><|im_end|> is data here<|end_message|>"
        "<|message_model|>";
    // Muse Glimmer: GLIM_WANT=file holds the GGUF's Jinja rendered on this conversation (reasoning_effort low, no
    // current_date); then its output format
    for (int m5 = 0; m5 < 2; m5++) {   // MI5_WANT=file: the same for Mistral 5
        const char *wf = getenv(m5 ? "MI5_WANT" : "GLIM_WANT"), *nm = m5 ? "mistral" : "glimmer";
        if (!wf) continue;
        FILE *f = fopen(wf, "rb"); sb w = {0}; char buf[4096]; size_t k;
        while (f && (k = fread(buf, 1, sizeof buf, f))) sb_put(&w, buf, k);
        if (f) fclose(f);
        g_glim = !m5; g_mi5 = m5;
        rnd xg = { .special = -1 };
        render(&xg, &r, "low");
        if (!w.p || strcmp(xg.text.p, w.p)) {
            size_t i = 0; while (w.p && xg.text.p[i] == w.p[i]) i++;
            printf("%s render: DIFFERENT at byte %zu:\n got  ...%.80s\n want ...%.80s\n", nm, i, xg.text.p + i, w.p ? w.p + i : "");
            bad = 1;
        } else printf("%s render: matches the template\n", nm);
        rnd_free(&xg); free(w.p);
        g_glim = g_mi5 = 0;
    }
    {
        g_glim = 1;
        out_t og = { .fd = -1 };
        gen_t gg = gen_new("high", NULL); gg.tools = jget(&r, "tools");
        const char *gp[] = { " to=self<|message|>Let me", " think.<|eo", "m|><|start|>assistant to=commentary<|message|>Sure.<|eom|>"
                             "<|start|>assistant to=Bash<|message|><atem:function_calls>\n<atem:invoke name=\"Bash\">\n"
                             "<atem:parameter name=\"command\">ls &amp; pwd</atem:parameter>\n<atem:parameter name=\"timeout\">5</atem:parameter>\n"
                             "</atem:invoke>\n<atem:invoke name=\"Bash.Bash\">\n<atem:parameter name=\"timeout\">7</atem:parameter>\n</atem:invoke>\n</atem:function_calls>" };
        for (int i = 0; i < 3; i++) { sb_puts(&gg.all, gp[i]); advance(&gg, &og, i == 2); }
        blk_close(&og);
        ok = og.body.p && !strcmp(og.body.p, "{\"type\": \"thinking\", \"thinking\": \"Let me think.\", \"signature\": \"\"}, "
                                             "{\"type\": \"text\", \"text\": \"Sure.\"}") &&
             gg.nic == 2 && !strcmp(gg.ic[0].name, "Bash") && !strcmp(gg.ic[0].input.p, "{\"command\": \"ls &amp; pwd\", \"timeout\": 5}") &&
             !strcmp(gg.ic[1].name, "Bash") && !strcmp(gg.ic[1].input.p, "{\"timeout\": 7}");
        printf("glimmer output: %s\n", ok ? "ok" : "WRONG");
        if (!ok) printf("  %s | %d %s\n", og.body.p ? og.body.p : "(none)", gg.nic, gg.nic ? gg.ic[0].input.p : "");
        bad |= !ok;
        for (int i = 0; i < gg.nic; i++) free(gg.ic[i].input.p);
        free(og.body.p); free(og.cur.p); free(gg.all.p);
        g_glim = 0;
    }
    {   // Mistral 5's template, checked against Jinja: images in place, but a user turn's only one, at its end, goes first; the
        // calls of a run of assistant messages at its end, their results in the order of the calls
        #define IMG "{\"type\": \"image\", \"source\": {\"type\": \"base64\", \"data\": \"AAAA\"}}"
        static const char q[] = "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"look\"}, " IMG "]}, "
            "{\"role\": \"assistant\", \"content\": [{\"type\": \"text\", \"text\": \"one\"}, {\"type\": \"tool_use\", \"id\": \"1\", \"name\": \"T\", \"input\": {\"n\": 1}}]}, "
            "{\"role\": \"assistant\", \"content\": [{\"type\": \"text\", \"text\": \"two \"}, {\"type\": \"tool_use\", \"id\": \"2\", \"name\": \"T\", \"input\": {\"n\": 2}}]}, "
            "{\"role\": \"user\", \"content\": [{\"type\": \"tool_result\", \"tool_use_id\": \"2\", \"content\": [{\"type\": \"text\", \"text\": \"a\"}, " IMG "]}, "
            "{\"type\": \"tool_result\", \"tool_use_id\": \"1\", \"content\": \"r\"}, {\"type\": \"text\", \"text\": \"b\"}, " IMG ", {\"type\": \"text\", \"text\": \"c\"}]}, "
            "{\"role\": \"user\", \"content\": \"d\"}]}";
        #undef IMG
        static const char w[] = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST][IMG][IMG_END]look[/INST]one\n\ntwo[TOOL_CALLS]T[ARGS]{\"n\": 1}"
            "[TOOL_CALLS]T[ARGS]{\"n\": 2}</s>[TOOL_RESULTS]r[/TOOL_RESULTS][TOOL_RESULTS]a[IMG][IMG_END][/TOOL_RESULTS][INST]b[IMG][IMG_END]c\n\nd[/INST]";
        g_mi5 = 1; g_mmproj = "-";
        jv j; rnd x = { .special = -1 };
        ok = !jparse_all(q, sizeof q - 1, &j);
        if (ok) { render(&x, &j, "low"); ok = !strcmp(x.text.p, w); jfree(&j); }
        printf("mistral images: %s\n", ok ? "ok" : "WRONG");
        if (!ok) printf("  %s\n", x.text.p ? x.text.p : "(none)");
        bad |= !ok;
        rnd_free(&x);
        g_mi5 = 0; g_mmproj = NULL;
    }
    {   // images in the templates of Inkling 2 and Muse Glimmer (after its system message), as their Jinja renders them
        #define IMG "{\"type\": \"image\", \"source\": {\"type\": \"base64\", \"data\": \"AAAA\"}}"
        static const char q[] = "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"look\"}, " IMG ", {\"type\": \"text\", \"text\": \"b <|x\"}]}, "
            "{\"role\": \"assistant\", \"content\": [{\"type\": \"tool_use\", \"id\": \"1\", \"name\": \"T\", \"input\": {\"n\": 1}}]}, "
            "{\"role\": \"user\", \"content\": [{\"type\": \"tool_result\", \"tool_use_id\": \"1\", \"content\": [{\"type\": \"text\", \"text\": \"a\"}, " IMG ", {\"type\": \"text\", \"text\": \"z\"}]}, " IMG "]}]}";
        #undef IMG
        static const char *w[2] = {
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|><|message_user|><|content_text|>look<|end_message|>"
            "<|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_text|>b <|x<|end_message|>"
            "<|message_model|>T<|content_invoke_tool_json|>{\"name\":\"T\",\"args\":{\"n\":1}}<|end_message|><|content_model_end_sampling|>"
            "<|message_tool|>T<|content_text|>a<|end_message|><|message_tool|>T<|content_image|><|unused_200054|><|end_message|>"
            "<|message_tool|>T<|content_text|>z<|end_message|><|message_user|><|content_image|><|unused_200054|><|end_message|><|message_model|>",
            "<|start|>user<|message|>look<|image_start|><|patch|><|image_end|>b < |x<|eot|><|start|>assistant to=T<|message|><atem:function_calls>\n"
            "<atem:invoke name=\"T\">\n<atem:parameter name=\"n\">1</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
            "<|start|>tool T<|message|><tool_output name=\"T\">\na<|image_start|><|patch|><|image_end|>z\n</tool_output><|eot|>"
            "<|start|>user<|message|><|image_start|><|patch|><|image_end|><|eot|><|start|>assistant" };
        g_mmproj = "-";
        for (int k = 0; k < 2; k++) {
            g_ink = !k; g_glim = k;
            jv j; rnd x = { .special = -1 };
            const char *got = NULL;
            if (!jparse_all(q, sizeof q - 1, &j)) { render(&x, &j, "low"); jfree(&j); got = k ? strstr(x.text.p, "<|eot|>") : x.text.p; if (k && got) got += 7; }
            ok = got && !strcmp(got, w[k]);
            printf("%s images: %s\n", k ? "glimmer" : "inkling", ok ? "ok" : "WRONG");
            if (!ok) printf("  %s\n", got ? got : "(none)");
            bad |= !ok;
            rnd_free(&x);
        }
        g_glim = 0; g_mmproj = NULL;
    }
    {   // documents: a PDF of one page ("Hello") and plain text become blocks in their place, what is no PDF stays
        #define DOC(type, data) "{\"type\": \"document\", \"source\": {\"type\": \"" type "\", \"data\": \"" data "\"}}"
        static const char q[] = "[{\"type\": \"text\", \"text\": \"a\"}, " DOC("base64",
            "JVBERi0xLjEKMSAwIG9iajw8L1R5cGUvQ2F0YWxvZy9QYWdlcyAyIDAgUj4+ZW5kb2JqCjIgMCBvYmo8PC9UeXBlL1BhZ2VzL0tpZHNbMyAwIF"
            "JdL0NvdW50IDE+PmVuZG9iagozIDAgb2JqPDwvVHlwZS9QYWdlL1BhcmVudCAyIDAgUi9NZWRpYUJveFswIDAgMjAwIDIwMF0vQ29udGVudHMg"
            "NCAwIFIvUmVzb3VyY2VzPDwvRm9udDw8L0YgNSAwIFI+Pj4+Pj5lbmRvYmoKNCAwIG9iajw8L0xlbmd0aCAzNj4+c3RyZWFtCkJUL0YgMTIgVG"
            "YgMTAgOTkgVGQoSGVsbG8pVGogRVQKZW5kc3RyZWFtIGVuZG9iago1IDAgb2JqPDwvVHlwZS9Gb250L1N1YnR5cGUvVHlwZTEvQmFzZUZvbnQv"
            "SGVsdmV0aWNhPj5lbmRvYmoKdHJhaWxlcjw8L1Jvb3QgMSAwIFI+Pgo=") ", " DOC("base64", "AAAA") ", "
            "{\"type\": \"tool_result\", \"content\": [" DOC("text", "p\\nq") "]}, {\"type\": \"text\", \"text\": \"z\"}]";
        #undef DOC
        jv j; sb o = {0};
        g_mmproj = "-";
        if (!jparse_all(q, sizeof q - 1, &j)) {
            expand_docs(&j);
            for (int i = 0; i < j.n; i++) sb_printf(&o, "%s ", jgets(&j.a[i], "type"));
            if (j.n == 6) sb_puts(&o, jgets(&j.a[1], "text")), jw(&o, jget(&j.a[4], "content"));
            jfree(&j);
        }
        g_mmproj = NULL;
        ok = o.p && !strcmp(o.p, "text text image document tool_result text Page 1 of 1, also shown as a picture:\nHello[{\"type\": \"text\", \"text\": \"p\\nq\"}]");
        printf("documents: %s\n", ok ? "ok" : "WRONG");
        if (!ok) printf("  %s\n", o.p ? o.p : "(none)");
        bad |= !ok;
        free(o.p);
    }
    {   // Mistral 5's output: two calls, the second cut short is text
        g_mi5 = 1;
        out_t og = { .fd = -1 };
        gen_t gg = gen_new("high", NULL);
        const char *gp[] = { "[THI", "NK]Let me", " think.[/TH", "INK]Sure.[TOOL_", "CALLS]Bash[ARGS]{\"command\": \"ls\"}[TOOL_CALLS]Bash[ARGS]{\"comm" };
        for (int i = 0; i < 5; i++) { sb_puts(&gg.all, gp[i]); advance(&gg, &og, i == 4); ok = i != 1 || thinking(&gg); bad |= !ok; }
        blk_close(&og);
        ok = og.body.p && !strcmp(og.body.p, "{\"type\": \"thinking\", \"thinking\": \"Let me think.\", \"signature\": \"\"}, "
                                             "{\"type\": \"text\", \"text\": \"Sure.\"}, {\"type\": \"text\", \"text\": \"Bash[ARGS]{\\\"comm\"}") &&
             gg.nic == 1 && !strcmp(gg.ic[0].name, "Bash") && !strcmp(gg.ic[0].input.p, "{\"command\": \"ls\"}");
        printf("mistral output: %s\n", ok ? "ok" : "WRONG");
        if (!ok) printf("  %s | %d %s\n", og.body.p ? og.body.p : "(none)", gg.nic, gg.nic ? gg.ic[0].input.p : "");
        bad |= !ok;
        for (int i = 0; i < gg.nic; i++) free(gg.ic[i].input.p);
        free(og.body.p); free(og.cur.p); free(gg.all.p);
        g_mi5 = 0;
    }
    g_ink = 1;
    rnd xi = { .special = -1 };
    render(&xi, &r, "off");
    if (strcmp(xi.text.p, want_ink)) {
        size_t i = 0; while (xi.text.p[i] == want_ink[i]) i++;
        printf("inkling render: DIFFERENT at byte %zu:\n got  ...%.60s\n want ...%.60s\n", i, xi.text.p + i, want_ink + i);
        bad = 1;
    } else printf("inkling render: matches the template\n");
    rnd_free(&xi);
    out_t oi = { .fd = -1 };
    gen_t gi = gen_new("high", NULL);
    const char *ip[] = { "<|content_thinking|>Let me", " think.<|end_mess", "age|><|message_model|><|content_text|>Sure.<|end_message|>"
                         "<|message_model|>Bash<|content_invoke_tool_json|>{\"name\":\"Bash\",\"args\":{\"command\":\"ls\"}}<|end_message|>" };
    for (int i = 0; i < 3; i++) { sb_puts(&gi.all, ip[i]); advance(&gi, &oi, i == 2); }
    blk_close(&oi);
    ok = oi.body.p && !strcmp(oi.body.p, "{\"type\": \"thinking\", \"thinking\": \"Let me think.\", \"signature\": \"\"}, "
                                         "{\"type\": \"text\", \"text\": \"Sure.\"}") &&
         gi.nic == 1 && !strcmp(gi.ic[0].name, "Bash") && !strcmp(gi.ic[0].input.p, "{\"command\": \"ls\"}");
    printf("inkling output: %s\n", ok ? "ok" : "WRONG");
    if (!ok) printf("  %s | %d calls\n", oi.body.p ? oi.body.p : "(none)", gi.nic);
    bad |= !ok;
    for (int i = 0; i < gi.nic; i++) free(gi.ic[i].input.p);
    free(oi.body.p); free(oi.cur.p); free(gi.all.p);
    g_ink = 0;
    // effort: asked, disabled, an agent turn, a side request without tools, the small fast model
    static const char *er[5] = { "{\"thinking\": {\"type\": \"adaptive\"}, \"model\": \"claude-haiku\"}",
        "{\"thinking\": {\"type\": \"disabled\"}, \"tools\": []}", "{\"model\": \"claude-opus\", \"tools\": []}",
        "{\"model\": \"claude-opus\"}", "{\"model\": \"claude-haiku-5\", \"tools\": []}" };
    static const char *ew[5] = { "high", "off", "high", "off", "off" };
    ok = 1;
    for (int i = 0; i < 5; i++) { jv x; ok &= !jparse_all(er[i], strlen(er[i]), &x) && !strcmp(effort_of(&x), ew[i]); jfree(&x); }
    printf("thinking effort: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    // compaction: the summary instructions in the last user message (a part of it, or all of it); not earlier
    static const char *cr[4] = {
        "{\"messages\": [{\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"hi\"}, {\"type\": \"text\", \"text\": \"Your task is to create a detailed summary of the conversation so far\"}]}]}",
        "{\"messages\": [{\"role\": \"user\", \"content\": \"Your task is to create a detailed summary of the conversation so far\"}]}",
        "{\"messages\": [{\"role\": \"user\", \"content\": \"create a detailed summary of the conversation\"}, {\"role\": \"user\", \"content\": \"go on\"}]}",
        "{\"messages\": []}" };
    ok = 1;
    for (int i = 0; i < 4; i++) { jv x; ok &= !jparse_all(cr[i], strlen(cr[i]), &x) && !!compaction(&x) == (i < 2); jfree(&x); }
    {   // the note goes after the instructions, in the same string
        jv x; ok &= !jparse_all(cr[1], strlen(cr[1]), &x);
        compaction_note(&x);
        const char *c = jgets(&x.a[0].a[0], "content");
        ok &= c && strstr(c, "so far\n\nKeep the whole reply short") && strlen(c) == jget(&x.a[0].a[0], "content")->len;
        jfree(&x);
    }
    // loop: a 64+ byte block 4 times in a row; 3 times, or a shorter block, is not one
    sb lp = {0};
    for (int i = 0; i < 3; i++) sb_puts(&lp, "the same sixty-four byte line of summary text, again and again!!\n");
    ok &= !looping(&lp);
    sb_puts(&lp, "the same sixty-four byte line of summary text, again and again!!\n");
    ok &= looping(&lp);
    lp.n = 0;
    for (int i = 0; i < 40; i++) sb_puts(&lp, "    }\n");
    ok &= !looping(&lp);
    free(lp.p);
    printf("compaction: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    // JSON numbers: valid ones kept as written; a version, a date, a bare sign or a leading zero are not numbers
    static const char *nv[] = { "0", "-12", "3.25", "1e9", "-0.5E-3" }, *ni[] = { "1.2.3", "2024-01-15", "-", "01", "1.", ".5", "+1", "1e" };
    ok = 1;
    for (int i = 0; i < 5; i++) { jv x; ok &= !jparse_all(nv[i], strlen(nv[i]), &x) && x.t == J_NUM && !strcmp(x.s, nv[i]); jfree(&x); }
    for (int i = 0; i < 8; i++) { jv x; ok &= jparse_all(ni[i], strlen(ni[i]), &x) != 0; }
    sb ci = {0};
    static const char tj[] = "[{\"name\": \"T\", \"input_schema\": {\"properties\": {\"v\": {}}}}]";
    jv tl; ok &= !jparse_all(tj, sizeof tj - 1, &tl);
    call_input(&tl, "T", "v", "1.2.3", 5, &ci);
    ok &= ci.p && !strcmp(ci.p, "\"1.2.3\"");
    jfree(&tl); free(ci.p);
    printf("json numbers: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    ok = ctx_auto(0, 18, 3.5) == 131072 && ctx_auto(64000000000ull, 18, 3.5) == 262144 && ctx_auto(21500000000ull, 18, 3.5) == 131072 && ctx_auto(22000000000ull, 18, 3.5) == 147456;
    printf("context auto: %s\n", ok ? "ok" : "WRONG");
    bad |= !ok;
    printf(bad ? "FAILED\n" : "OK\n");
    return bad;
}

// the GGUF's architecture is inkling2_loop
static int is_inkling(const char *path) {
    gguf g;
    if (gguf_open(&g, path)) return 0;
    const gkv *a = gguf_find(&g, "general.architecture");
    int r = a && a->type == GT_STR && a->v.s.n == 13 && !memcmp(a->v.s.s, "inkling2_loop", 13);
    munmap(g.map, g.size); close(g.fd); free(g.kv); free(g.t);   // shortcut: the keys' own allocations leak (once)
    return r;
}

static int ctx_for(const char *path, int copies) {
    int ink = is_inkling(path), glim = glim_is_model(path), mi5 = mi5_is_model(path);
    double base = mi5 ? 15.3 : glim ? 15.7 : ink ? 16.6 : 18, per = mi5 ? 1.6 : glim ? 7 : ink ? 2.3 : 3.5;
    size_t avail = metalmoe_free_memory();
    int n = ctx_auto(avail, base, per * copies);
    fprintf(stderr, "context auto: %.1f GB free, model about %.1f GB: n_ctx %d\n", avail / 1e9, base, n);
    return n;
}

// the model, its GPU state, the image encoder and the disk snapshots' key; 0 ok
static int engine_init(const char *path, const char *mtp) {
    // the front only renders and tokenizes (count_tokens): the model is mapped, the GPU is not set up
    if (!g_ctx) g_ctx = ctx_for(path, 1);   // -c auto through metalmoe_engine_load
    g_ink = is_inkling(path); g_glim = glim_is_model(path); g_mi5 = mi5_is_model(path);
    if (g_glim && (mtp || g_nw)) { fprintf(stderr, "Muse Glimmer: no drafter file (n-gram drafts are built in) and no workers (-n) yet\n"); return 1; }
    if (g_mi5 && g_nw) { fprintf(stderr, "Mistral 5: no workers (-n) yet\n"); return 1; }
    // the sampling a model was released with (Qwen4's for the others); a request's own values win
    if (g_temp < 0) g_temp = g_mi5 ? 1 : 0.6f;
    g_minp = g_mi5 ? 0.005f : 0.05f; g_topp = g_mi5 ? 1 : 0.95f; g_topk = g_mi5 ? 0 : 20;
    if (g_mi5 ? !(MI = mi5_load(path, mtp, g_mmproj, g_ctx)) : g_glim ? !(GL = glim_load(path, g_mmproj, g_nw ? 4096 : g_ctx)) : g_ink ? !(I2 = ink2_load(path, g_nw ? 4096 : g_ctx)) || (!g_nw && ink2_gpu_init(I2, g_mmproj))
              : !(M = metalmoe_load(path, g_nw ? 4096 : g_ctx)) || (!g_nw && ((mtp && metalmoe_load_mtp(M, mtp)) || metalmoe_gpu_init(M) || (g_mmproj && !(g_vit = metalmoe_vit(M, g_mmproj)))))) {
        fprintf(stderr, "cannot load the model\n"); return 1;
    }
    if (g_ink && mtp && !g_nw && !(DS = ink2_dspark_load(I2, mtp))) { fprintf(stderr, "cannot load the drafter %s\n", mtp); return 1; }
    if (!M) g_vit = MI ? mi5_vit(MI) : GL ? glim_vit(GL) : ink2_vit(I2);
    struct stat st;   // disk snapshots belong to this model file
    if (g_snapdir && (stat(path, &st) || (mkdir(g_snapdir, 0700) && errno != EEXIST))) { perror(g_snapdir); return 1; }
    if (g_snapdir) { uint64_t k[4] = { (uint64_t)st.st_size, (uint64_t)st.st_mtime, (uint64_t)!!mtp, GL || MI ? 0 : I2 ? ink2_weights_key(I2) : metalmoe_weights_key(M) }; g_model_key = fnv(k, sizeof k); }
    signal(SIGPIPE, SIG_IGN);
    return 0;
}

#ifdef METALMOE_EMBED
// The engine inside another program (metalmoe_agent): no listening socket. A request's reply (HTTP status line,
// headers, then SSE events or a JSON body) is written to fd, one request at a time; closing the other end stops it.
int metalmoe_engine_load(const char *path, const char *mtp, const char *mmproj, int n_ctx, const char *snapdir, const char *searx) {
    g_ctx = n_ctx; g_snapdir = snapdir; g_searx = searx; g_mtp = mtp != NULL; g_mmproj = mmproj;
    int r = engine_init(path, mtp);
    if (!r) warm(NULL);   // on the agent's loader thread
    return r;
}
void metalmoe_engine_request(int fd, const char *body, size_t n) {
    jv req;
    if (jparse_all(body, n, &req) || req.t != J_OBJ) { reply_error(fd, 400, "invalid_request_error", "invalid JSON"); return; }
    messages(fd, &req);
    jfree(&req);
}
#else
int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "--selftest")) return selftest();
    const char *path = NULL, *mtp = NULL;
    int port = 8090, worker = 0, auto_at = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-p") && i + 1 < argc) port = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i + 1 < argc) { g_ctx = atoi(argv[++i]); auto_at = strcmp(argv[i], "auto") ? 0 : i; }
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) g_temp = atof(argv[++i]);
        else if (!strcmp(argv[i], "-e") && i + 1 < argc) g_effort = argv[++i];
        else if (!strcmp(argv[i], "-w") && i + 1 < argc) g_searx = argv[++i];
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) g_snapdir = argv[++i];
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) g_key = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) g_nw = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-v") && i + 1 < argc) g_mmproj = argv[++i];
        else if (!strcmp(argv[i], "--worker")) worker = 1;
        else if (!path) path = argv[i];
        else mtp = argv[i], g_mtp = 1;
    }
    if (!g_key || !*g_key) { const char *e = getenv("METALMOE_KEY"); g_key = e && *e ? e : NULL; }   // not in argv: ps shows it
    if (!path || g_nw < 0 || g_nw > MAX_WORKERS || (strcmp(g_effort, "off") && strcmp(g_effort, "low") && strcmp(g_effort, "high") && strcmp(g_effort, "xhigh"))) {
        fprintf(stderr, "usage: metalmoe_server model-00001.gguf [mtp.gguf | mtp.safetensors] [-p port] [-c n_ctx|auto] [-t temp] [-e off|low|high|xhigh] [-w searxng_url]\n"
                        "                    [-s snapshot_dir] [-k api_key (default $METALMOE_KEY)] [-n workers (<= 8)] [-v mmproj.gguf]\n"
                        "       metalmoe_server --selftest\n");
        return 1;
    }
    if (g_nw == 1) g_nw = 0;
    g_argc = argc; g_argv = argv;
    static char ctx_arg[16];
    if (auto_at) {   // decided once, here: the workers get the number
        g_ctx = ctx_for(path, g_nw ? g_nw : 1);
        snprintf(ctx_arg, sizeof ctx_arg, "%d", g_ctx); argv[auto_at] = ctx_arg;
    }
    for (int i = 0; i < g_nw; i++) {
        g_w[i].port = port + 1 + i;
        if (spawn_worker(i)) return 1;
    }
    if (worker) {   // the front process is gone: so is this one
        pthread_t th;
        pthread_create(&th, NULL, watch_parent, NULL);
    }
    if (engine_init(path, mtp)) return 1;
    int s = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(port), .sin_addr.s_addr = htonl(INADDR_LOOPBACK) };
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (s < 0 || bind(s, (struct sockaddr *)&a, sizeof a) || listen(s, 16)) { perror("listen"); return 1; }
    fprintf(stderr, "listening on http://127.0.0.1:%d (n_ctx %d, temp %.2f, top-k %d, top-p %.2f, min-p %.3f, effort: %s, workers: %d)\n",
            port, g_ctx, g_temp, g_topk, g_topp, g_minp, g_effort, g_nw ? g_nw : 1);
    if (!g_nw && !worker) warming = !pthread_create(&warm_th, NULL, warm, NULL);   // beside the loop: cc.sh asks if the server is up. Not with workers: they push out each other's weights
    for (;;) {
        int c = accept(s, NULL, NULL);
        if (c < 0) continue;
        struct timeval to = { 60, 0 };   // a client that sends nothing, or does not read its reply, must not hold the server
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &to, sizeof to); setsockopt(c, SOL_SOCKET, SO_SNDTIMEO, &to, sizeof to);
        if (!g_nw) { handle(c); close(c); continue; }
        pthread_t th;   // with workers, each connection on its own thread
        if (pthread_create(&th, NULL, conn_thread, (void *)(intptr_t)c)) { close(c); continue; }
        pthread_detach(th);
    }
}
#endif
