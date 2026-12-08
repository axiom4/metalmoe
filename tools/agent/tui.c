// Full-screen terminal UI: the alternate screen, a scrollable log (word-wrapped, light markdown), panels for the
// spinner, todos and slash-command completion, a multi-line input editor, a status line and modal choices.
// Single-threaded: while the model or a tool runs, tui_pump() is called from the I/O loops.
#include "agent.h"
#include <locale.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/time.h>
#include <termios.h>
#include <unistd.h>
#include <wchar.h>

int tui_active, tui_mode_changed;
FILE *g_errf;
static struct termios orig_tio;
static int W = 80, H = 24;
static volatile sig_atomic_t winch;

// ---------------------------------------------------------------- styled cells
enum { A_BOLD = 1, A_DIM = 2, A_ITAL = 4, A_UNDER = 8, A_INV = 16 };
#define COL(c) ((c) << 8)
enum { C_RED = 1, C_GREEN, C_YELLOW, C_BLUE, C_MAGENTA, C_CYAN, C_WHITE, C_GRAY, C_ORANGE };
typedef struct { char b[4]; unsigned char n, w; unsigned short a; } cell;
typedef struct { cell *c; int n, cap; } cells;
static void cpush(cells *v, const char *b, int n, int w, int a) {
    if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 256; v->c = realloc(v->c, v->cap * sizeof *v->c); if (!v->c) abort(); }
    cell *c = &v->c[v->n++]; memcpy(c->b, b, n); c->n = n; c->w = w; c->a = a;
}
static int u8len(unsigned char c) { return c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4; }
static unsigned u8dec(const char *s, int n) {
    const unsigned char *p = (const unsigned char *)s;
    if (n == 1) return p[0];
    if (n == 2) return (p[0] & 31) << 6 | (p[1] & 63);
    if (n == 3) return (p[0] & 15) << 12 | (p[1] & 63) << 6 | (p[2] & 63);
    return (p[0] & 7) << 18 | (p[1] & 63) << 12 | (p[2] & 63) << 6 | (p[3] & 63);
}
static int cwidth(const char *s, int n) {
    unsigned cp = u8dec(s, n);
    if (cp < 0x20 || cp == 0x7f) return 0;
    int w = wcwidth((wchar_t)cp);
    return w < 0 ? 1 : w;
}
// text into cells with attribute a; tabs become spaces, control characters vanish, invalid UTF-8 shows as ?
static void cadd(cells *v, const char *s, size_t n, int a) {
    for (size_t i = 0; i < n; ) {
        unsigned char c = s[i];
        if (c == '\t') { for (int k = 0; k < 4; k++) cpush(v, " ", 1, 1, a); i++; continue; }
        if (c == '\n') { cpush(v, "\n", 1, 0, a); i++; continue; }
        if (c < 0x20 || c == 0x7f) { i++; continue; }
        int l = u8len(c);
        if (i + l > n || c >= 0xF8 || (c >= 0x80 && c < 0xC0)) { cpush(v, "?", 1, 1, a); i++; continue; }
        int ok = 1; for (int k = 1; k < l; k++) ok &= (s[i + k] & 0xC0) == 0x80;
        if (!ok) { cpush(v, "?", 1, 1, a); i++; continue; }
        int w = cwidth(s + i, l);
        if (w > 0 || v->n == 0) cpush(v, s + i, l, w, a);
        else { cell *p = &v->c[v->n - 1]; if (p->n + l <= 4) { memcpy(p->b + p->n, s + i, l); p->n += l; } }   // combining mark
        i += l;
    }
}
static void sgr(sb *o, int a) {
    sb_puts(o, "\x1b[0");
    if (a & A_BOLD) sb_puts(o, ";1");
    if (a & A_DIM) sb_puts(o, ";2");
    if (a & A_ITAL) sb_puts(o, ";3");
    if (a & A_UNDER) sb_puts(o, ";4");
    if (a & A_INV) sb_puts(o, ";7");
    int c = a >> 8;
    static const char *cs[] = { "", ";31", ";32", ";33", ";34", ";35", ";36", ";37", ";90", ";38;5;208" };
    if (c > 0 && c < 10) sb_puts(o, cs[c]);
    sb_puts(o, "m");
}
// lines of at most width columns; word wrap where a line has a space; prefix cells first line, cont after
typedef struct { char **l; int n, cap; } lines;
static void lpush(lines *L, char *s) {
    if (L->n == L->cap) { L->cap = L->cap ? 2 * L->cap : 16; L->l = realloc(L->l, L->cap * sizeof *L->l); if (!L->l) abort(); }
    L->l[L->n++] = s;
}
static void lfree(lines *L) { for (int i = 0; i < L->n; i++) free(L->l[i]); free(L->l); memset(L, 0, sizeof *L); }
static char *emit(const cells *pre, const cell *c, int n) {
    sb o = {0}; int a = -1;
    for (int i = 0; i < pre->n + n; i++) {
        const cell *x = i < pre->n ? &pre->c[i] : &c[i - pre->n];
        if (x->b[0] == '\n') continue;
        if (x->a != a) { sgr(&o, x->a); a = x->a; }
        sb_put(&o, x->b, x->n);
    }
    sb_puts(&o, "\x1b[0m");
    return o.p;
}
static int cells_w(const cells *v) { int w = 0; for (int i = 0; i < v->n; i++) w += v->c[i].w; return w; }
static void wrap(lines *L, const cells *t, const cells *pre1, const cells *pre2, int width) {
    int first = 1, i = 0;
    if (!t->n) { lpush(L, emit(pre1, NULL, 0)); return; }
    while (i < t->n) {
        const cells *pre = first ? pre1 : pre2;
        int avail = width - cells_w(pre); if (avail < 8) avail = 8;
        int j = i, w = 0, last_sp = -1;
        while (j < t->n && t->c[j].b[0] != '\n' && w + t->c[j].w <= avail) { if (t->c[j].b[0] == ' ') last_sp = j; w += t->c[j].w; j++; }
        int end = j, next = j;
        if (j < t->n && t->c[j].b[0] == '\n') next = j + 1;
        else if (j < t->n) {
            if (t->c[j].b[0] == ' ') next = j + 1;
            else if (last_sp > i) { end = last_sp; next = last_sp + 1; }
            else if (j == i) end = next = j + 1;   // a character wider than the line
        }
        lpush(L, emit(pre, t->c + i, end - i));
        first = 0; i = next;
        if (i == t->n && t->c[t->n - 1].b[0] == '\n') break;
    }
}

// ---------------------------------------------------------------- markdown (a line at a time)
static void md_inline(cells *v, const char *s, size_t n, int base) {
    for (size_t i = 0; i < n; ) {
        if (s[i] == '`') {
            const char *e = memchr(s + i + 1, '`', n - i - 1);
            if (e) { cadd(v, s + i + 1, e - s - i - 1, base | COL(C_CYAN)); i = e - s + 1; continue; }
        }
        if (s[i] == '*' && i + 1 < n && s[i + 1] == '*') {
            const char *e = NULL;
            for (size_t k = i + 2; k + 1 < n; k++) if (s[k] == '*' && s[k + 1] == '*') { e = s + k; break; }
            if (e && e > s + i + 2) { md_inline(v, s + i + 2, e - s - i - 2, base | A_BOLD); i = e - s + 2; continue; }
        }
        size_t k = i + 1; while (k < n && s[k] != '`' && s[k] != '*') k++;
        cadd(v, s + i, k - i, base); i = k;
    }
}
static void md(cells *v, const char *s, size_t n, int base) {
    int code = 0;
    for (size_t i = 0; i < n; ) {
        const char *nl = memchr(s + i, '\n', n - i); size_t e = nl ? (size_t)(nl - s) : n;
        const char *l = s + i; size_t ln = e - i;
        if (ln >= 3 && !strncmp(l, "```", 3)) { code = !code; cadd(v, l, ln, base | A_DIM); }
        else if (code) cadd(v, l, ln, base | COL(C_ORANGE));
        else if (ln && l[0] == '#') { size_t h = 0; while (h < ln && l[h] == '#') h++; while (h < ln && l[h] == ' ') h++; md_inline(v, l + h, ln - h, base | A_BOLD); }
        else if (ln >= 2 && (l[0] == '-' || l[0] == '*') && l[1] == ' ') { cadd(v, "• ", strlen("• "), base); md_inline(v, l + 2, ln - 2, base); }
        else md_inline(v, l, ln, base);
        if (nl) cadd(v, "\n", 1, base);
        i = e + (nl ? 1 : 0);
    }
}

// ---------------------------------------------------------------- the log
typedef struct { int kind, depth; sb text; int cw, expanded; size_t clen; int cshow; lines cache; } entry;
static entry *E; static int NE;
static int show_all;   // Ctrl-O: results and thinking in full
static int scroll_lines, prev_total;

static void entry_lines(entry *e, int width) {
    if (e->cw == width && e->clen == e->text.n && e->cshow == show_all) return;
    lfree(&e->cache);
    e->cw = width; e->clen = e->text.n; e->cshow = show_all;
    cells t = {0}, p1 = {0}, p2 = {0};
    for (int d = 0; d < e->depth; d++) { cadd(&p1, "    ", 4, 0); cadd(&p2, "    ", 4, 0); }
    const char *s = e->text.p ? e->text.p : ""; size_t n = e->text.n;
    while (n && s[n - 1] == '\n' && e->kind != E_USER) n--;
    switch (e->kind) {
    case E_USER: cadd(&p1, "> ", 2, A_BOLD | COL(C_GRAY)); cadd(&p2, "  ", 2, 0); cadd(&t, s, n, COL(C_GRAY)); break;
    case E_TEXT: cadd(&p1, "● ", strlen("● "), 0); cadd(&p2, "  ", 2, 0); md(&t, s, n, 0); break;
    case E_THINK: cadd(&p1, "✻ ", strlen("✻ "), A_DIM | A_ITAL); cadd(&p2, "  ", 2, 0); cadd(&t, s, n, A_DIM | A_ITAL); break;
    case E_TOOL: {
        cadd(&p1, "● ", strlen("● "), COL(C_GREEN)); cadd(&p2, "  ", 2, 0);
        const char *par = memchr(s, '(', n); size_t k = par ? (size_t)(par - s) : n;
        cadd(&t, s, k, A_BOLD); cadd(&t, s + k, n - k, A_DIM);
        break;
    }
    case E_RESULT: case E_DIFF: case E_ERROR:
        cadd(&p1, "  ⎿  ", strlen("  ⎿  "), A_DIM); cadd(&p2, "     ", 5, 0);
        if (e->kind == E_ERROR) cadd(&t, s, n, COL(C_RED));
        else if (e->kind == E_RESULT) cadd(&t, s, n, A_DIM);
        else for (size_t i = 0; i < n; ) {
            const char *nl = memchr(s + i, '\n', n - i); size_t le = nl ? (size_t)(nl - s) + 1 : n;
            int a = s[i] == '+' ? COL(C_GREEN) : s[i] == '-' ? COL(C_RED) : A_DIM;
            cadd(&t, s + i, le - i, a); i = le;
        }
        break;
    case E_WARN: cadd(&p1, "  ", 2, 0); cadd(&p2, "  ", 2, 0); cadd(&t, s, n, COL(C_YELLOW)); break;
    default: cadd(&p1, "  ", 2, 0); cadd(&p2, "  ", 2, 0); cadd(&t, s, n, A_DIM); break;
    }
    lines all = {0};
    wrap(&all, &t, &p1, &p2, width);
    int keep = all.n;
    if (!show_all && (e->kind == E_RESULT || e->kind == E_DIFF) && all.n > 8) keep = 6;
    if (!show_all && e->kind == E_THINK && all.n > 4) {   // the last lines: the reasoning as it moves on
        for (int i = 0; i < all.n - 4; i++) free(all.l[i]);
        memmove(all.l, all.l + all.n - 4, 4 * sizeof *all.l); all.n = 4;
        keep = 4;
    }
    for (int i = 0; i < keep; i++) lpush(&e->cache, all.l[i]);
    if (keep < all.n) {
        cells m = {0}, q = {0};
        char t2[96]; snprintf(t2, sizeof t2, "… +%d lines (ctrl+o to expand)", all.n - keep);
        cadd(&m, t2, strlen(t2), A_DIM); wrap(&e->cache, &m, &p2, &p2, width);
        for (int i = keep; i < all.n; i++) free(all.l[i]);
        free(m.c); free(q.c);
    }
    free(all.l);
    // a blank line before each top-level block, not between a tool and its result
    if (e->kind != E_RESULT && e->kind != E_DIFF && e->kind != E_ERROR && !(e->depth && e->kind != E_TOOL)) {
        lines b = {0}; lpush(&b, xstrdup(""));
        for (int i = 0; i < e->cache.n; i++) lpush(&b, e->cache.l[i]);
        free(e->cache.l); e->cache = b;
    }
    free(t.c); free(p1.c); free(p2.c);
}
int tui_add(int kind, int depth, const char *s) {
    if (!tui_active) {
        if (kind == E_ERROR || kind == E_WARN) fprintf(g_errf ? g_errf : stderr, "%s\n", s);
        return -1;
    }
    E = realloc(E, (NE + 1) * sizeof *E); if (!E) abort();
    entry *e = &E[NE]; memset(e, 0, sizeof *e);
    e->kind = kind; e->depth = depth; e->cw = -1;
    sb_puts(&e->text, s ? s : "");
    return NE++;
}
void tui_append(int idx, const char *s, size_t n) { if (idx >= 0 && idx < NE) sb_put(&E[idx].text, s, n); }
void tui_set(int idx, const char *s) { if (idx >= 0 && idx < NE) { E[idx].text.n = 0; sb_puts(&E[idx].text, s); } }
void tui_clear(void) {
    for (int i = 0; i < NE; i++) { free(E[i].text.p); lfree(&E[i].cache); }
    free(E); E = NULL; NE = 0; scroll_lines = 0;
}
void tui_notice(const char *fmt, ...) {
    va_list a; va_start(a, fmt); char *s = NULL;
    if (vasprintf(&s, fmt, a) < 0) s = NULL;
    va_end(a);
    if (!tui_active) { if (s) fprintf(g_errf ? g_errf : stderr, "%s\n", s); free(s); return; }
    tui_add(E_INFO, 0, s); free(s); tui_redraw();
}

// ---------------------------------------------------------------- state shown in panels
static char *busy_label; static double busy_t0, last_draw;
static int ctx_used_n, out_tok_n;
static jv todos_v;
static const char **cmd_names, **cmd_descs; static int ncmd;
static double now_s(void) { struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + t.tv_usec * 1e-6; }
void tui_busy(const char *what) {
    free(busy_label); busy_label = what ? xstrdup(what) : NULL;
    if (what) busy_t0 = now_s();
    tui_redraw();
}
void tui_tokens(int ctx_used, int out_tok) { ctx_used_n = ctx_used; out_tok_n = out_tok; }
void tui_todos(const jv *t) { jfree(&todos_v); todos_v = t ? jcopy(t) : jarr(); }
void tui_set_commands(const char **n, const char **d, int k) { cmd_names = n; cmd_descs = d; ncmd = k; }

// ---------------------------------------------------------------- input editor
static sb in; static size_t cur;
static char **hist; static int nhist, hpos;
static char *queued;
static double ctrlc_t;
typedef struct { const char *title, *body; const char **opts; int n, sel; } dialog;
static dialog *dlg;

static void in_insert(const char *s, size_t n) {
    sb_put(&in, "", 0);
    char *p = malloc(in.n + n + 1); if (!p) abort();
    memcpy(p, in.p, cur); memcpy(p + cur, s, n); memcpy(p + cur + n, in.p + cur, in.n - cur + 1);
    free(in.p); in.p = p; in.n += n; in.cap = in.n + 1; cur += n;
}
static size_t prev_cp(size_t i) { if (!i) return 0; i--; while (i && (in.p[i] & 0xC0) == 0x80) i--; return i; }
static size_t next_cp(size_t i) { if (i >= in.n) return in.n; i++; while (i < in.n && (in.p[i] & 0xC0) == 0x80) i++; return i; }
static void in_delete(size_t a, size_t b) {
    if (b <= a || !in.p) return;
    memmove(in.p + a, in.p + b, in.n - b + 1); in.n -= b - a; if (cur > a) cur = cur >= b ? cur - (b - a) : a;
}
static void in_set(const char *s) { in.n = 0; sb_puts(&in, s ? s : ""); cur = in.n; }
static size_t line_start(size_t i) { while (i && in.p[i - 1] != '\n') i--; return i; }
static size_t line_end(size_t i) { while (i < in.n && in.p[i] != '\n') i++; return i; }
static size_t col_of(size_t i) { size_t s = line_start(i), c = 0; while (s < i) { s = next_cp(s); c++; } return c; }
static size_t at_col(size_t ls, size_t col) { size_t i = ls, le = line_end(ls); while (col-- && i < le) i = next_cp(i); return i; }

// ---------------------------------------------------------------- terminal
static void out(const char *s, size_t n) { while (n) { ssize_t k = write(1, s, n); if (k <= 0) return; s += k; n -= k; } }
static void get_size(void) { struct winsize ws; if (!ioctl(1, TIOCGWINSZ, &ws) && ws.ws_col > 0) { W = ws.ws_col; H = ws.ws_row; } }
static void on_winch(int s) { (void)s; winch = 1; }
static void on_term(int s) { tui_stop(); signal(s, SIG_DFL); raise(s); }
int tui_start(void) {
    if (!isatty(0) || !isatty(1)) return -1;
    setlocale(LC_CTYPE, "");
    tcgetattr(0, &orig_tio);
    struct termios t = orig_tio;
    t.c_lflag &= ~(ICANON | ECHO | ISIG | IEXTEN);
    t.c_iflag &= ~(IXON | ICRNL | INLCR | ISTRIP);
    t.c_cc[VMIN] = 0; t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSAFLUSH, &t);
    const char *s = "\x1b[?1049h\x1b[?2004h\x1b[?1000h\x1b[?1006h\x1b[H\x1b[2J";
    out(s, strlen(s));
    signal(SIGWINCH, on_winch); signal(SIGTERM, on_term); signal(SIGHUP, on_term);
    get_size();
    tui_active = 1; todos_v = jarr();
    return 0;
}
void tui_stop(void) {
    if (!tui_active) return;
    tui_active = 0;
    const char *s = "\x1b[?1000l\x1b[?1006l\x1b[?2004l\x1b[?25h\x1b[?1049l";
    out(s, strlen(s));
    tcsetattr(0, TCSAFLUSH, &orig_tio);
}

// ---------------------------------------------------------------- drawing
static void put_row(sb *f, const char *s) { sb_puts(f, s ? s : ""); sb_puts(f, "\x1b[0m\x1b[K"); }
static char *plain_line(const char *s, int a, int width) {   // one row, cut to width
    cells c = {0}, none = {0}; cadd(&c, s, strlen(s), a);
    int w = 0, n = 0; while (n < c.n && w + c.c[n].w <= width) { if (c.c[n].b[0] == '\n') break; w += c.c[n].w; n++; }
    char *r = emit(&none, c.c, n); free(c.c); return r;
}
static int todo_rows(lines *L) {
    if (todos_v.t != J_ARR || !todos_v.n) return 0;
    int open = 0;
    for (int i = 0; i < todos_v.n; i++) { const char *st = jgets(&todos_v.a[i], "status"); open |= !st || strcmp(st, "completed"); }
    if (!open) return 0;
    for (int i = 0; i < todos_v.n && L->n < 9; i++) {
        const jv *t = &todos_v.a[i]; const char *st = jgets(t, "status"), *c = jgets(t, "content");
        int done = st && !strcmp(st, "completed"), prog = st && !strcmp(st, "in_progress");
        char *s = xasprintf("  %s %s", done ? "☒" : prog ? "▶" : "☐", c ? c : "");
        lpush(L, plain_line(s, done ? A_DIM : prog ? A_BOLD : 0, W)); free(s);
    }
    return L->n;
}
static void input_rows(lines *L, int *crow, int *ccol, int maxrows) {
    // char wrap at W - 2 columns, "> " before the first row; offs[i]: the input byte of cell i, to place the cursor
    int width = W - 2 > 4 ? W - 2 : 4;
    *crow = 0; *ccol = 2;
    cells p1 = {0}, p2 = {0}; cadd(&p1, "> ", 2, A_BOLD); cadd(&p2, "  ", 2, 0);
    if (!in.n) {
        cells t = {0}; const char *ph = busy_label ? "Type to queue a message" : "Ask, or / for commands";
        cadd(&t, ph, strlen(ph), A_DIM);
        lpush(L, emit(&p1, t.c, t.n)); free(p1.c); free(p2.c); free(t.c); return;
    }
    cells c = {0}; size_t *offs = NULL; int ocap = 0;
    for (size_t i = 0; i < in.n; ) {
        size_t l = in.p[i] == '\t' || in.p[i] == '\n' ? 1 : (size_t)u8len(in.p[i]);
        if (i + l > in.n) l = in.n - i;
        int before = c.n;
        if (in.p[i] == '\t') cadd(&c, " ", 1, 0); else cadd(&c, in.p + i, l, 0);
        for (int k = before; k < c.n; k++) {
            if (k >= ocap) { ocap = 2 * k + 16; offs = realloc(offs, ocap * sizeof *offs); if (!offs) abort(); }
            offs[k] = i;
        }
        i += l;
    }
    lines all = {0};
    int row = 0, col = 0, rs = 0, found = 0;
    for (int i = 0; ; i++) {
        int nl = i < c.n && c.c[i].b[0] == '\n';
        if (i < c.n && !nl && col + c.c[i].w > width) { lpush(&all, emit(all.n ? &p2 : &p1, c.c + rs, i - rs)); row++; col = 0; rs = i; }
        if (!found && (i == c.n || offs[i] >= cur)) { *crow = row; *ccol = col + 2; found = 1; }
        if (i == c.n) { lpush(&all, emit(all.n ? &p2 : &p1, c.c + rs, i - rs)); break; }
        if (nl) { lpush(&all, emit(all.n ? &p2 : &p1, c.c + rs, i - rs)); row++; col = 0; rs = i + 1; continue; }
        col += c.c[i].w;
    }
    int top = *crow >= maxrows ? *crow - maxrows + 1 : 0;
    for (int k = top; k < all.n && L->n < maxrows; k++) { lpush(L, all.l[k]); all.l[k] = NULL; }
    *crow -= top;
    for (int k = 0; k < all.n; k++) free(all.l[k]);
    free(all.l); free(c.c); free(offs); free(p1.c); free(p2.c);
}
void tui_redraw(void) {
    if (!tui_active) return;
    if (winch) { winch = 0; get_size(); }
    last_draw = now_s();
    sb f = {0};
    sb_puts(&f, "\x1b[?25l\x1b[H");
    // bottom panels, from the bottom up: status, input (or dialog), completion, todos, spinner
    lines bot = {0};
    int crow = 0, ccol = 0, in_top = 0;
    lines dl = {0};
    if (dlg) {
        char *sep = NULL; { sb s = {0}; for (int i = 0; i < W; i++) sb_puts(&s, "─"); sep = s.p; }
        lpush(&dl, plain_line(sep, COL(C_BLUE), W)); free(sep);
        lpush(&dl, plain_line(dlg->title, A_BOLD, W));
        if (dlg->body && *dlg->body) {
            cells t = {0}, p = {0}; cadd(&p, "  ", 2, 0);
            for (const char *s = dlg->body; *s; ) {   // diff colors in the body
                const char *nl = strchr(s, '\n'); size_t n = nl ? (size_t)(nl - s) + 1 : strlen(s);
                cadd(&t, s, n, s[0] == '+' ? COL(C_GREEN) : s[0] == '-' ? COL(C_RED) : 0); s += n;
            }
            lines b = {0}; wrap(&b, &t, &p, &p, W);
            int maxb = H - dlg->n - 6; if (maxb < 3) maxb = 3;
            for (int i = 0; i < b.n; i++) { if (i < maxb) lpush(&dl, b.l[i]); else free(b.l[i]); }
            if (b.n > maxb) { char m[64]; snprintf(m, sizeof m, "  … +%d lines", b.n - maxb); lpush(&dl, plain_line(m, A_DIM, W)); }
            free(b.l); free(t.c); free(p.c);
        }
        for (int i = 0; i < dlg->n; i++) {
            char *s = xasprintf("%s %d. %s", i == dlg->sel ? "❯" : " ", i + 1, dlg->opts[i]);
            lpush(&dl, plain_line(s, i == dlg->sel ? COL(C_BLUE) | A_BOLD : 0, W)); free(s);
        }
        lpush(&dl, plain_line("  Enter to choose · Esc to cancel", A_DIM, W));
    }
    lines inl = {0};
    if (!dlg) input_rows(&inl, &crow, &ccol, H / 3 > 1 ? H / 3 : 1);
    lines comp = {0};
    if (!dlg && in.n && in.p[0] == '/' && !memchr(in.p, ' ', in.n) && !memchr(in.p, '\n', in.n)) {
        for (int i = 0; i < ncmd && comp.n < 8; i++) if (!strncmp(cmd_names[i], in.p + 1, in.n - 1)) {
            char *s = xasprintf("  /%-18s %s", cmd_names[i], cmd_descs[i] ? cmd_descs[i] : "");
            lpush(&comp, plain_line(s, comp.n ? A_DIM : COL(C_BLUE), W)); free(s);
        }
    }
    lines td = {0}; todo_rows(&td);
    char *spin = NULL;
    if (busy_label) {
        static const char *fr[] = { "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
        double t = now_s() - busy_t0;
        char *s = xasprintf("%s %s… (%ds · esc to interrupt%s)", fr[(int)(t * 10) % 10], busy_label, (int)t,
                            queued ? " · 1 message queued" : "");
        spin = plain_line(s, COL(C_ORANGE), W); free(s);
    }
    // the status line
    char right[256], left[256];
    int pct = C.ctx ? (int)(100.0 * ctx_used_n / C.ctx) : 0;
    const char *base = strrchr(C.cwd, '/'); base = base && base[1] ? base + 1 : C.cwd;
    snprintf(right, sizeof right, "%s · ctx %dk/%dk (%d%%) · %s", C.model, ctx_used_n / 1000, C.ctx / 1000, pct, base);
    const char *ml = C.mode == MODE_ACCEPT_EDITS ? "⏵ accept edits, ask for the rest" : C.mode == MODE_PLAN ? "⏸ plan mode on" :
                     C.mode == MODE_DEFAULT ? "? ask before each change" : "⏵⏵ auto";
    snprintf(left, sizeof left, "%s%s%s", ml, " (shift+tab to cycle)",
             scroll_lines ? " · scrolled (pgdn)" : "");
    char *status;
    {
        sb s = {0}; cells l = {0}, r = {0}; cadd(&l, left, strlen(left), C.mode == MODE_BYPASS ? A_DIM : COL(C_MAGENTA)); cadd(&r, right, strlen(right), A_DIM);
        int lw = cells_w(&l), rw = cells_w(&r), none_n = 0; cells none = {0};
        if (lw + rw + 2 > W) { while (l.n && lw + rw + 2 > W) lw -= l.c[--l.n].w; }
        char *a = emit(&none, l.c, l.n), *b = emit(&none, r.c, r.n);
        sb_puts(&s, a); for (int i = lw; i < W - rw; i++) sb_puts(&s, " "); sb_puts(&s, b);
        free(a); free(b); free(l.c); free(r.c); (void)none_n;
        status = s.p;
    }
    // stack: [spinner][todos][completion][separator][input|dialog][status]
    if (spin) lpush(&bot, spin);
    for (int i = 0; i < td.n; i++) lpush(&bot, td.l[i]);
    for (int i = 0; i < comp.n; i++) lpush(&bot, comp.l[i]);
    if (!dlg) { sb s = {0}; for (int i = 0; i < W; i++) sb_puts(&s, "─"); char *x = plain_line(s.p, A_DIM, W); free(s.p); lpush(&bot, x); }
    in_top = bot.n;
    for (int i = 0; i < (dlg ? dl.n : inl.n); i++) lpush(&bot, dlg ? dl.l[i] : inl.l[i]);
    lpush(&bot, status);
    int log_h = H - bot.n; if (log_h < 1) log_h = 1;
    // the log, from the bottom
    int total = 0;
    for (int i = 0; i < NE; i++) { entry_lines(&E[i], W); total += E[i].cache.n; }
    if (scroll_lines) scroll_lines += total - prev_total;   // stay put while text streams in
    prev_total = total;
    if (scroll_lines > total - log_h) scroll_lines = total - log_h > 0 ? total - log_h : 0;
    int first = total - log_h - scroll_lines;   // the log line at screen row 0 (may be < 0: blank rows on top)
    int li = 0, ei = 0, eo = 0;   // walk to line `first`
    for (int row = 0; row < log_h; row++) {
        int want = first + row;
        if (want < 0) { put_row(&f, ""); sb_puts(&f, "\r\n"); continue; }
        while (ei < NE && li + E[ei].cache.n - eo <= want) { li += E[ei].cache.n - eo; ei++; eo = 0; }
        if (ei < NE) put_row(&f, E[ei].cache.l[eo + want - li]); else put_row(&f, "");
        sb_puts(&f, "\r\n");
    }
    for (int i = 0; i < bot.n; i++) { put_row(&f, bot.l[i]); if (i + 1 < bot.n) sb_puts(&f, "\r\n"); }
    if (!dlg) sb_printf(&f, "\x1b[%d;%dH\x1b[?25h", log_h + in_top + crow + 1, ccol + 1);
    out(f.p, f.n);
    free(f.p);
    for (int i = 0; i < bot.n; i++) free(bot.l[i]);
    free(bot.l); free(dl.l); free(inl.l); free(comp.l); free(td.l);
}

// ---------------------------------------------------------------- keys
enum { K_NONE, K_CHAR, K_ENTER, K_NEWLINE, K_BS, K_DEL, K_LEFT, K_RIGHT, K_UP, K_DOWN, K_HOME, K_END, K_PGUP, K_PGDN,
       K_ESC, K_TAB, K_STAB, K_CTRL, K_PASTE, K_WUP, K_WDOWN, K_WLEFT, K_WRIGHT, K_WDEL };
typedef struct { int k; char ch[8]; int chn; int ctrl; sb paste; } key;
static unsigned char kb[4096]; static int kn;
static int fill(int ms) {
    struct pollfd p = { 0, POLLIN, 0 };
    if (poll(&p, 1, ms) <= 0) return 0;
    ssize_t r = read(0, kb + kn, sizeof kb - kn);
    if (r > 0) kn += r;
    return r > 0;
}
static void eat(int n) { memmove(kb, kb + n, kn - n); kn -= n; }
static int read_key(key *k, int ms) {
    memset(k, 0, sizeof *k);
    if (!kn && !fill(ms)) return 0;
    if (!kn) return 0;
    unsigned char c = kb[0];
    if (c == 0x1b) {
        if (kn == 1 && !fill(30)) { eat(1); k->k = K_ESC; return 1; }
        if (kn >= 2 && (kb[1] == '\r' || kb[1] == '\n')) { eat(2); k->k = K_NEWLINE; return 1; }
        if (kn >= 2 && kb[1] == 'b') { eat(2); k->k = K_WLEFT; return 1; }
        if (kn >= 2 && kb[1] == 'f') { eat(2); k->k = K_WRIGHT; return 1; }
        if (kn >= 2 && kb[1] == 0x7f) { eat(2); k->k = K_WDEL; return 1; }
        if (kn >= 2 && (kb[1] == '[' || kb[1] == 'O')) {
            int i = 2;
            while (1) {
                while (i < kn && !(kb[i] >= 0x40 && kb[i] <= 0x7e)) i++;
                if (i < kn) break;
                if (!fill(30)) { eat(kn); return 0; }
            }
            char seq[64]; int sn = i + 1 < 63 ? i + 1 : 63; memcpy(seq, kb, sn); seq[sn] = 0;
            eat(i + 1);
            if (!strcmp(seq, "\x1b[200~")) {   // bracketed paste up to ESC[201~
                k->k = K_PASTE;
                for (;;) {
                    unsigned char *e = NULL;
                    for (int j = 0; j + 5 < kn; j++) if (!memcmp(kb + j, "\x1b[201~", 6)) { e = kb + j; break; }
                    if (e) { sb_put(&k->paste, (char *)kb, e - kb); eat(e - kb + 6); break; }
                    if (kn > 6) { sb_put(&k->paste, (char *)kb, kn - 6); eat(kn - 6); }
                    if (!fill(500)) { sb_put(&k->paste, (char *)kb, kn); eat(kn); break; }
                }
                if (!k->paste.p) sb_put(&k->paste, "", 0);
                return 1;
            }
            if (seq[2] == '<') {   // SGR mouse: wheel only
                int b = atoi(seq + 3);
                k->k = b == 64 ? K_WUP : b == 65 ? K_WDOWN : K_NONE; return 1;
            }
            char f = seq[sn - 1];
            if (f == 'A') k->k = K_UP; else if (f == 'B') k->k = K_DOWN;
            else if (f == 'C') k->k = strstr(seq, ";5") || strstr(seq, ";3") ? K_WRIGHT : K_RIGHT;
            else if (f == 'D') k->k = strstr(seq, ";5") || strstr(seq, ";3") ? K_WLEFT : K_LEFT;
            else if (f == 'H') k->k = K_HOME; else if (f == 'F') k->k = K_END;
            else if (f == 'Z') k->k = K_STAB;
            else if (f == '~') {
                int n = atoi(seq + 2);
                k->k = n == 3 ? K_DEL : n == 5 ? K_PGUP : n == 6 ? K_PGDN : n == 1 || n == 7 ? K_HOME : n == 4 || n == 8 ? K_END : K_NONE;
            }
            return 1;
        }
        eat(1); k->k = K_ESC; return 1;
    }
    if (c == '\r' || c == '\n') { eat(1); k->k = K_ENTER; return 1; }
    if (c == 0x7f || c == 8) { eat(1); k->k = K_BS; return 1; }
    if (c == '\t') { eat(1); k->k = K_TAB; return 1; }
    if (c < 0x20) { eat(1); k->k = K_CTRL; k->ctrl = c + 'a' - 1; return 1; }
    int l = u8len(c);
    while (kn < l && fill(30)) {}
    if (kn < l) { eat(kn); return 0; }
    k->k = K_CHAR; memcpy(k->ch, kb, l); k->chn = l; eat(l);
    return 1;
}

// editing keys shared by the idle input and the busy pump; returns 1 when Enter submitted the line
static int edit_key(key *k) {
    switch (k->k) {
    case K_CHAR: in_insert(k->ch, k->chn); break;
    case K_PASTE: {
        // \r\n and \r become \n
        sb p = {0};
        for (size_t i = 0; i < k->paste.n; i++) {
            char ch = k->paste.p[i];
            if (ch == '\r') { if (i + 1 < k->paste.n && k->paste.p[i + 1] == '\n') continue; ch = '\n'; }
            sb_put(&p, &ch, 1);
        }
        if (p.p) in_insert(p.p, p.n);
        free(p.p); free(k->paste.p); break;
    }
    case K_NEWLINE: in_insert("\n", 1); break;
    case K_ENTER:
        if (cur && in.p[cur - 1] == '\\' && cur == in.n) { in_delete(cur - 1, cur); in_insert("\n", 1); break; }
        return 1;
    case K_BS: in_delete(prev_cp(cur), cur); break;
    case K_DEL: in_delete(cur, next_cp(cur)); break;
    case K_LEFT: cur = prev_cp(cur); break;
    case K_RIGHT: cur = next_cp(cur); break;
    case K_HOME: cur = line_start(cur); break;
    case K_END: cur = line_end(cur); break;
    case K_WLEFT: while (cur && in.p[cur - 1] == ' ') cur--; while (cur && in.p[cur - 1] != ' ' && in.p[cur - 1] != '\n') cur = prev_cp(cur); break;
    case K_WRIGHT: while (cur < in.n && in.p[cur] == ' ') cur++; while (cur < in.n && in.p[cur] != ' ' && in.p[cur] != '\n') cur = next_cp(cur); break;
    case K_WDEL: { size_t e = cur; while (cur && in.p[cur - 1] == ' ') cur--; while (cur && in.p[cur - 1] != ' ' && in.p[cur - 1] != '\n') cur = prev_cp(cur); in_delete(cur, e); break; }
    case K_UP: case K_DOWN: {
        int multi = in.n && memchr(in.p, '\n', in.n);
        if (multi) {
            size_t ls = line_start(cur), col = col_of(cur);
            if (k->k == K_UP && ls) cur = at_col(line_start(ls - 1), col);
            else if (k->k == K_DOWN && line_end(cur) < in.n) cur = at_col(line_end(cur) + 1, col);
            else if (k->k == K_UP) cur = 0; else cur = in.n;
        } else if (nhist) {
            if (k->k == K_UP && hpos > 0) in_set(hist[--hpos]);
            else if (k->k == K_DOWN) { if (hpos < nhist - 1) in_set(hist[++hpos]); else { hpos = nhist; in_set(""); } }
        }
        break;
    }
    case K_PGUP: scroll_lines += H / 2; break;
    case K_PGDN: scroll_lines -= H / 2; if (scroll_lines < 0) scroll_lines = 0; break;
    case K_WUP: scroll_lines += 3; break;
    case K_WDOWN: scroll_lines -= 3; if (scroll_lines < 0) scroll_lines = 0; break;
    case K_STAB: {   // auto -> plan -> ask -> accept edits -> auto
        static const int next[NMODES] = { [MODE_BYPASS] = MODE_PLAN, [MODE_PLAN] = MODE_DEFAULT, [MODE_DEFAULT] = MODE_ACCEPT_EDITS, [MODE_ACCEPT_EDITS] = MODE_BYPASS };
        C.mode = next[C.mode]; tui_mode_changed = 1; break;
    }
    case K_TAB:
        if (in.n && in.p[0] == '/' && !memchr(in.p, ' ', in.n))
            for (int i = 0; i < ncmd; i++) if (!strncmp(cmd_names[i], in.p + 1, in.n - 1)) {
                char *s = xasprintf("/%s ", cmd_names[i]); in_set(s); free(s); break;
            }
        break;
    case K_CTRL:
        switch (k->ctrl) {
        case 'a': cur = line_start(cur); break;
        case 'e': cur = line_end(cur); break;
        case 'b': cur = prev_cp(cur); break;
        case 'f': cur = next_cp(cur); break;
        case 'k': in_delete(cur, line_end(cur) == cur && cur < in.n ? cur + 1 : line_end(cur)); break;
        case 'u': in_delete(line_start(cur), cur); break;
        case 'w': { size_t e = cur; while (cur && in.p[cur - 1] == ' ') cur--; while (cur && in.p[cur - 1] != ' ' && in.p[cur - 1] != '\n') cur = prev_cp(cur); in_delete(cur, e); break; }
        case 'j': in_insert("\n", 1); break;
        case 'o': show_all = !show_all; break;
        case 'l': { const char *s = "\x1b[2J"; out(s, strlen(s)); break; }
        }
        break;
    }
    return 0;
}
static char *take_input(void) {
    char *s = xstrdup(in.p ? in.p : "");
    if (*s) {
        if (!nhist || strcmp(hist[nhist - 1], s)) { hist = realloc(hist, (nhist + 1) * sizeof *hist); hist[nhist++] = xstrdup(s); }
        hpos = nhist;
    }
    in_set(""); scroll_lines = 0;
    return s;
}
void tui_pump(void) {
    if (!tui_active) return;
    key k; int changed = 0;
    while (read_key(&k, 0)) {
        changed = 1;
        if (k.k == K_ESC || (k.k == K_CTRL && k.ctrl == 'c')) { g_interrupt = 1; continue; }
        if (edit_key(&k) && in.n) { free(queued); queued = take_input(); }
    }
    if (changed || winch || now_s() - last_draw > 0.1) tui_redraw();
}
char *tui_input(void) {
    if (queued) { char *q = queued; queued = NULL; return q; }
    for (;;) {
        tui_redraw();
        key k;
        if (!read_key(&k, 500)) continue;
        if (k.k == K_CTRL && k.ctrl == 'd' && !in.n) return NULL;
        if (k.k == K_CTRL && k.ctrl == 'c') {
            if (in.n) { in_set(""); continue; }
            if (now_s() - ctrlc_t < 2) return NULL;
            ctrlc_t = now_s(); tui_add(E_INFO, 0, "Press Ctrl-C again to exit"); continue;
        }
        if (k.k == K_ESC) { if (in.n) in_set(""); continue; }
        if (edit_key(&k)) {
            if (!in.n) continue;
            return take_input();
        }
    }
}
int tui_choose(const char *title, const char *body, const char **opts, int nopts) {
    if (!tui_active) return -1;
    dialog d = { title, body, opts, nopts, 0 };
    dlg = &d;
    int r = -1;
    for (;;) {
        tui_redraw();
        key k;
        if (!read_key(&k, 500)) continue;
        if (k.k == K_UP) d.sel = (d.sel + nopts - 1) % nopts;
        else if (k.k == K_DOWN || k.k == K_TAB) d.sel = (d.sel + 1) % nopts;
        else if (k.k == K_ENTER) { r = d.sel; break; }
        else if (k.k == K_ESC || (k.k == K_CTRL && k.ctrl == 'c')) { r = -1; break; }
        else if (k.k == K_CHAR && k.ch[0] >= '1' && k.ch[0] <= '9' && k.ch[0] - '1' < nopts) { r = k.ch[0] - '1'; break; }
        else if (k.k == K_PGUP || k.k == K_PGDN || k.k == K_WUP || k.k == K_WDOWN) edit_key(&k);
        else if (k.k == K_CTRL && k.ctrl == 'o') show_all = !show_all;
    }
    dlg = NULL;
    tui_redraw();
    return r;
}
