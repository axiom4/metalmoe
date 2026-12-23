// Full-screen terminal UI: the alternate screen, a scrollable log (word-wrapped markdown with tables and highlighted
// code), panels for the spinner, todos, queued messages and completion (slash commands, @files), a multi-line input
// editor with a saved history (Ctrl+R searches it), find in the transcript (Ctrl+F), mouse selection that copies with
// pbcopy, a status line and modal choices. On a wide terminal the latest reasoning streams in a sidebar on the right.
// Single-threaded: while the model or a tool runs, tui_pump() is called from the I/O loops.
#include "agent.h"
#include "../mac.h"
#include <fcntl.h>
#include <limits.h>
#include <locale.h>
#include <poll.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/time.h>
#include <termios.h>
#include <unistd.h>
#include <wchar.h>

int tui_active, tui_mode_changed, tui_rewind;
FILE *g_errf;
static struct termios orig_tio;
static int W = 80, H = 24;
static volatile sig_atomic_t winch;
static double now_s(void) { struct timeval t; gettimeofday(&t, NULL); return t.tv_sec + t.tv_usec * 1e-6; }
// ASCII classes: bytes of multi-byte characters are never letters, so a character is never split
static int is_al(int c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
static int is_dg(int c) { return c >= '0' && c <= '9'; }

// ---------------------------------------------------------------- styled cells
// attribute: bits 0-7 style, 8-15 foreground (an index into fg[] of sgr), 16-23 background (bg[])
enum { A_BOLD = 1, A_DIM = 2, A_ITAL = 4, A_UNDER = 8, A_INV = 16, A_STRIKE = 32 };
#define COL(c) ((unsigned)(c) << 8)
#define BG(c) ((unsigned)(c) << 16)
enum { C_RED = 1, C_GREEN, C_YELLOW, C_BLUE, C_MAGENTA, C_CYAN, C_WHITE, C_GRAY, C_ORANGE,
       C_KW, C_STR, C_NUM, C_COM, C_FN, C_TYPE, C_LINK };
enum { BG_ADD = 1, BG_DEL };
typedef struct { char b[4]; unsigned char n, w; unsigned a; } cell;
typedef struct { cell *c; int n, cap; } cells;
static void cpush(cells *v, const char *b, int n, int w, unsigned a) {
    if (v->n == v->cap) { v->cap = v->cap ? 2 * v->cap : 256; v->c = realloc(v->c, v->cap * sizeof *v->c); if (!v->c) abort(); }
    cell *c = &v->c[v->n++]; memcpy(c->b, b, n); c->n = n; c->w = w; c->a = a;
}
static void ccat(cells *d, const cells *s) { for (int i = 0; i < s->n; i++) cpush(d, s->c[i].b, s->c[i].n, s->c[i].w, s->c[i].a); }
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
static void cadd(cells *v, const char *s, size_t n, unsigned a) {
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
static void cstr(cells *v, const char *s, unsigned a) { cadd(v, s, strlen(s), a); }
static void sgr(sb *o, unsigned a) {
    static const char *fg[] = { "", ";31", ";32", ";33", ";34", ";35", ";36", ";37", ";90", ";38;5;208",
                                ";38;5;176", ";38;5;114", ";38;5;215", ";38;5;245", ";38;5;75", ";38;5;80", ";38;5;111" };
    static const char *bg[] = { "", ";48;5;22", ";48;5;52" };
    sb_puts(o, "\x1b[0");
    if (a & A_BOLD) sb_puts(o, ";1");
    if (a & A_DIM) sb_puts(o, ";2");
    if (a & A_ITAL) sb_puts(o, ";3");
    if (a & A_UNDER) sb_puts(o, ";4");
    if (a & A_INV) sb_puts(o, ";7");
    if (a & A_STRIKE) sb_puts(o, ";9");
    unsigned f = (a >> 8) & 255, b = (a >> 16) & 255;
    if (f && f < sizeof fg / sizeof *fg) sb_puts(o, fg[f]);
    if (b && b < sizeof bg / sizeof *bg) sb_puts(o, bg[b]);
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
    sb o = {0}; long a = -1;
    for (int i = 0; i < pre->n + n; i++) {
        const cell *x = i < pre->n ? &pre->c[i] : &c[i - pre->n];
        if (x->b[0] == '\n') continue;
        if ((long)x->a != a) { sgr(&o, x->a); a = x->a; }
        sb_put(&o, x->b, x->n);
    }
    sb_puts(&o, "\x1b[0m");
    return o.p;
}
static int cells_w(const cells *v) { int w = 0; for (int i = 0; i < v->n; i++) w += v->c[i].w; return w; }
// the row of t that starts at i within avail columns: [i, *end) is shown; returns where the next row starts
static int seg(const cells *t, int i, int avail, int *end) {
    int j = i, w = 0, last_sp = -1;
    while (j < t->n && t->c[j].b[0] != '\n' && w + t->c[j].w <= avail) { if (t->c[j].b[0] == ' ') last_sp = j; w += t->c[j].w; j++; }
    int e = j, next = j;
    if (j < t->n && t->c[j].b[0] == '\n') next = j + 1;
    else if (j < t->n) {
        if (t->c[j].b[0] == ' ') next = j + 1;
        else if (last_sp > i) { e = last_sp; next = last_sp + 1; }
        else if (j == i) e = next = j + 1;   // a character wider than the line
    }
    *end = e; return next;
}
static void wrap(lines *L, const cells *t, const cells *pre1, const cells *pre2, int width) {
    int first = 1, i = 0;
    if (!t->n) { lpush(L, emit(pre1, NULL, 0)); return; }
    while (i < t->n) {
        const cells *pre = first ? pre1 : pre2;
        int avail = width - cells_w(pre); if (avail < 8) avail = 8;
        int end, next = seg(t, i, avail, &end);
        lpush(L, emit(pre, t->c + i, end - i));
        first = 0; i = next;
        if (i == t->n && t->c[t->n - 1].b[0] == '\n') break;
    }
}

// ---------------------------------------------------------------- syntax highlighting (a line at a time)
enum { L_NONE, L_C, L_PY, L_SH, L_JSON, L_DIFF };
static int lang_of(const char *x, size_t n) {   // a code fence's tag or a file extension
    static const struct { const char *k; int l; } T[] = {
        {"c",L_C},{"h",L_C},{"cc",L_C},{"cpp",L_C},{"cxx",L_C},{"hpp",L_C},{"m",L_C},{"mm",L_C},{"metal",L_C},{"objc",L_C},
        {"js",L_C},{"jsx",L_C},{"ts",L_C},{"tsx",L_C},{"mjs",L_C},{"javascript",L_C},{"typescript",L_C},{"java",L_C},
        {"kt",L_C},{"swift",L_C},{"go",L_C},{"rs",L_C},{"rust",L_C},{"cs",L_C},{"zig",L_C},{"css",L_C},{"scss",L_C},
        {"py",L_PY},{"python",L_PY},{"rb",L_PY},{"ruby",L_PY},{"yaml",L_PY},{"yml",L_PY},{"toml",L_PY},{"cmake",L_PY},
        {"sh",L_SH},{"bash",L_SH},{"zsh",L_SH},{"shell",L_SH},{"console",L_SH},{"make",L_SH},{"makefile",L_SH},{"mk",L_SH},
        {"json",L_JSON},{"jsonl",L_JSON},{"diff",L_DIFF},{"patch",L_DIFF},
    };
    char b[16];
    if (!n || n >= sizeof b) return L_NONE;
    for (size_t i = 0; i < n; i++) b[i] = x[i] >= 'A' && x[i] <= 'Z' ? x[i] + 32 : x[i];
    b[n] = 0;
    for (size_t i = 0; i < sizeof T / sizeof *T; i++) if (!strcmp(T[i].k, b)) return T[i].l;
    return L_NONE;
}
static int lang_of_line(const char *s, size_t n) {   // the extension of the first path in a line ("Updated src/x.c (…)")
    for (size_t i = 0; i < n; ) {
        while (i < n && s[i] == ' ') i++;
        size_t j = i; while (j < n && s[j] != ' ') j++;
        size_t dot = 0; for (size_t k = i; k < j; k++) { if (s[k] == '.') dot = k + 1; else if (s[k] == '/') dot = 0; }
        if (dot) { size_t e = dot; while (e < j && (is_al(s[e]) || is_dg(s[e]))) e++; int l = lang_of(s + dot, e - dot); if (l) return l; }
        i = j;
    }
    return L_NONE;
}
static const char *KW_C = " if else for while do switch case default break continue return goto sizeof typedef struct union enum "
    "static const volatile extern inline void char short int long float double signed unsigned bool true false NULL nullptr "
    "auto register class public private protected virtual override template typename namespace using new delete this try "
    "catch throw finally import package export from func var let fn impl pub mut match use mod self Self trait where loop as "
    "in is interface type defer chan map range select nil null undefined function async await yield extends implements "
    "instanceof typeof final abstract include define ifdef ifndef endif pragma elif ";
static const char *KW_PY = " def class return if elif else for while in not and or is None True False import from as with try "
    "except finally raise lambda yield pass break continue global nonlocal async await self del assert end begin module "
    "require then unless do true false null ";
static const char *KW_SH = " if then else elif fi for in do done case esac while until function return local export readonly "
    "echo cd exit set unset source alias test true false ";
static int is_kw(const char *list, const char *w, size_t n) {
    char b[34];
    if (!n || n > 31) return 0;
    b[0] = ' '; memcpy(b + 1, w, n); b[n + 1] = ' '; b[n + 2] = 0;
    return strstr(list, b) != NULL;
}
// one line of code; *blk: inside a /* */ comment, carried to the next line
static void hl(cells *v, const char *s, size_t n, int lang, int *blk, unsigned base) {
    if (lang == L_DIFF) {
        unsigned a = n && s[0] == '+' ? COL(C_GREEN) : n && s[0] == '-' ? COL(C_RED) : n && s[0] == '@' ? COL(C_CYAN) : 0;
        cadd(v, s, n, base | a); return;
    }
    if (lang == L_NONE) { cadd(v, s, n, base | COL(C_ORANGE)); return; }
    const char *kw = lang == L_PY ? KW_PY : lang == L_SH ? KW_SH : KW_C;
    int hash_com = lang == L_PY || lang == L_SH;
    for (size_t i = 0; i < n; ) {
        char c = s[i];
        if (*blk) {
            size_t k = i; while (k + 1 < n && !(s[k] == '*' && s[k + 1] == '/')) k++;
            int closed = k + 1 < n; k = closed ? k + 2 : n;
            cadd(v, s + i, k - i, base | COL(C_COM) | A_ITAL); i = k; if (closed) *blk = 0;
            continue;
        }
        if (lang == L_C && c == '/' && i + 1 < n && s[i + 1] == '*') { *blk = 1; cadd(v, s + i, 2, base | COL(C_COM) | A_ITAL); i += 2; continue; }
        if ((lang == L_C && c == '/' && i + 1 < n && s[i + 1] == '/') || (hash_com && c == '#' && (!i || s[i - 1] == ' ' || s[i - 1] == '\t'))) {
            cadd(v, s + i, n - i, base | COL(C_COM) | A_ITAL); return;
        }
        if (c == '"' || c == '`' || (c == '\'' && (lang != L_C || !i || !is_al(s[i - 1])))) {
            size_t k = i + 1; while (k < n && s[k] != c) k += s[k] == '\\' ? 2 : 1;
            k = k < n ? k + 1 : n;
            size_t j = k; while (j < n && s[j] == ' ') j++;
            cadd(v, s + i, k - i, base | COL(lang == L_JSON && j < n && s[j] == ':' ? C_FN : C_STR)); i = k;
            continue;
        }
        if (is_dg(c) && (!i || !(is_al(s[i - 1]) || is_dg(s[i - 1])))) {
            size_t k = i; while (k < n && (is_al(s[k]) || is_dg(s[k]) || s[k] == '.')) k++;
            cadd(v, s + i, k - i, base | COL(C_NUM)); i = k;
            continue;
        }
        if (is_al(c) || (c == '#' && lang == L_C) || (c == '$' && lang == L_SH)) {
            size_t k = i + 1; while (k < n && (is_al(s[k]) || is_dg(s[k]))) k++;
            const char *w = s + i; size_t wn = k - i;
            if (c == '#' || c == '$') { w++; wn--; }
            unsigned a = 0;
            if (c == '$') a = COL(C_TYPE);
            else if (lang == L_JSON) a = is_kw(" true false null ", w, wn) ? COL(C_KW) : 0;
            else if (is_kw(kw, w, wn)) a = COL(C_KW);
            else {
                size_t j = k; while (j < n && s[j] == ' ') j++;
                if (j < n && s[j] == '(') a = COL(C_FN);
                else if (w[0] >= 'A' && w[0] <= 'Z' && lang != L_SH) a = COL(C_TYPE);
            }
            cadd(v, s + i, k - i, base | a); i = k;
            continue;
        }
        size_t k = i + 1;
        while (k < n && !is_al(s[k]) && !is_dg(s[k]) && !strchr("\"'`#/$", s[k])) k++;
        cadd(v, s + i, k - i, base); i = k;
    }
}

// ---------------------------------------------------------------- markdown
static void md_inline(cells *v, const char *s, size_t n, unsigned base) {
    for (size_t i = 0; i < n; ) {
        char c = s[i];
        if (c == '`') {
            const char *e = memchr(s + i + 1, '`', n - i - 1);
            if (e) { cadd(v, s + i + 1, e - s - i - 1, base | COL(C_CYAN)); i = e - s + 1; continue; }
        }
        if ((c == '*' || c == '_' || c == '~') && i + 1 < n && s[i + 1] == c) {   // **bold** __bold__ ~~strike~~
            size_t k = i + 2; while (k + 1 < n && !(s[k] == c && s[k + 1] == c)) k++;
            if (k + 1 < n && k > i + 2) { md_inline(v, s + i + 2, k - i - 2, base | (c == '~' ? A_STRIKE : A_BOLD)); i = k + 2; continue; }
        }
        if ((c == '*' || c == '_') && i + 1 < n && s[i + 1] != ' ' && s[i + 1] != c && (c == '*' || !i || !is_al(s[i - 1]))) {   // *italic*
            size_t k = i + 1;
            while (k < n && !(s[k] == c && s[k - 1] != ' ' && (k + 1 >= n || s[k + 1] != c) && (c == '*' || k + 1 >= n || !is_al(s[k + 1])))) k++;
            if (k < n) { md_inline(v, s + i + 1, k - i - 1, base | A_ITAL); i = k + 1; continue; }
        }
        if (c == '[') {   // [text](url)
            const char *rb = memchr(s + i, ']', n - i), *rp = NULL;
            if (rb && rb + 1 < s + n && rb[1] == '(') rp = memchr(rb + 2, ')', s + n - rb - 2);
            if (rp) {
                size_t tn = rb - s - i - 1, un = rp - rb - 2;
                md_inline(v, s + i + 1, tn, base | A_UNDER | COL(C_LINK));
                if (un != tn || strncmp(rb + 2, s + i + 1, un)) { cstr(v, " (", base | A_DIM); cadd(v, rb + 2, un, base | A_DIM); cstr(v, ")", base | A_DIM); }
                i = rp - s + 1; continue;
            }
        }
        if (c == 'h' && (!i || !is_al(s[i - 1])) && n - i > 8 && (!strncmp(s + i, "https://", 8) || !strncmp(s + i, "http://", 7))) {
            size_t k = i; while (k < n && s[k] != ' ' && s[k] != ')' && s[k] != '>') k++;
            while (k > i && strchr(".,;:", s[k - 1])) k--;
            cadd(v, s + i, k - i, base | A_UNDER | COL(C_LINK)); i = k; continue;
        }
        size_t k = i + 1; while (k < n && !strchr("`*_~[h", s[k])) k++;
        cadd(v, s + i, k - i, base); i = k;
    }
}
// tables: | a | b | rows, the second one |---|:--:|
#define TMAXC 32
static int tbl_split(const char *l, size_t n, const char **cs, size_t *cn) {
    size_t i = 0;
    while (i < n && l[i] == ' ') i++;
    if (i < n && l[i] == '|') i++;
    while (n > i && (l[n - 1] == ' ' || l[n - 1] == '\r')) n--;
    if (n > i && l[n - 1] == '|' && l[n - 2] != '\\') n--;
    int k = 0; size_t st = i;
    for (size_t j = i; j <= n && k < TMAXC; j++) {
        if (j == n || (l[j] == '|' && l[j - 1] != '\\')) {
            size_t a = st, b = j; while (a < b && l[a] == ' ') a++; while (b > a && l[b - 1] == ' ') b--;
            cs[k] = l + a; cn[k] = b - a; k++; st = j + 1;
        }
    }
    return k;
}
static int tbl_sep(const char *l, size_t n) {
    int dash = 0, bar = 0;
    for (size_t i = 0; i < n; i++) { if (l[i] == '-') dash = 1; else if (l[i] == '|') bar = 1; else if (!strchr(": \t\r", l[i])) return 0; }
    return dash && bar;
}
static int tbl_row(const char *l, size_t n) { size_t i = 0; while (i < n && l[i] == ' ') i++; return i < n && l[i] == '|'; }
static void tbl_border(lines *L, const cells *pre, const int *wd, int nc, const char *a, const char *m, const char *z) {
    cells x = {0};
    cstr(&x, a, A_DIM);
    for (int c = 0; c < nc; c++) { for (int k = 0; k < wd[c] + 2; k++) cstr(&x, "─", A_DIM); cstr(&x, c + 1 < nc ? m : z, A_DIM); }
    lpush(L, emit(pre, x.c, x.n)); free(x.c);
}
// rows[0] the header, rows[1] the separator, then the body; 0 if the width is too small (shown as text then)
static int md_table(lines *L, const char **rows, const size_t *rn, int nr, const cells *pre1, const cells *pre2, int width) {
    const char *cs[TMAXC]; size_t cn[TMAXC]; int align[TMAXC] = {0}, nat[TMAXC] = {0}, wd[TMAXC];
    int nc = tbl_split(rows[1], rn[1], cs, cn);
    for (int c = 0; c < nc; c++) { int l = cn[c] && cs[c][0] == ':', r = cn[c] && cs[c][cn[c] - 1] == ':'; align[c] = l && r ? 2 : r ? 1 : 0; }
    int hc = tbl_split(rows[0], rn[0], cs, cn); if (hc > nc) nc = hc;
    int avail = width - cells_w(pre2) - 3 * nc - 1;
    if (nc < 1 || avail < 3 * nc) return 0;
    int R = nr - 1;
    cells *t = calloc((size_t)R * nc, sizeof *t); if (!t) abort();
    for (int r = 0; r < R; r++) {
        int k = tbl_split(rows[r ? r + 1 : 0], rn[r ? r + 1 : 0], cs, cn);
        for (int c = 0; c < nc && c < k; c++) {
            md_inline(&t[r * nc + c], cs[c], cn[c], r ? 0 : A_BOLD);
            int w = cells_w(&t[r * nc + c]); if (w > nat[c]) nat[c] = w;
        }
    }
    int sum = 0;
    for (int c = 0; c < nc; c++) { wd[c] = nat[c] < 1 ? 1 : nat[c]; sum += wd[c]; }
    while (sum > avail) { int m = 0; for (int c = 1; c < nc; c++) if (wd[c] > wd[m]) m = c; wd[m]--; sum--; }   // the widest gives way
    tbl_border(L, L->n ? pre2 : pre1, wd, nc, "┌", "┬", "┐");
    for (int r = 0; r < R; r++) {
        int h = 1;
        for (int c = 0; c < nc; c++) { int k = 0, e; for (int i = 0; i < t[r * nc + c].n; k++) i = seg(&t[r * nc + c], i, wd[c], &e); if (k > h) h = k; }
        for (int li = 0; li < h; li++) {
            cells x = {0};
            cstr(&x, "│", A_DIM);
            for (int c = 0; c < nc; c++) {
                const cells *cc = &t[r * nc + c];
                int i = 0, e = 0, k = 0, a = 0, b = 0;
                while (i < cc->n) { int nx = seg(cc, i, wd[c], &e); if (k == li) { a = i; b = e; break; } k++; i = nx; }
                int w = 0; for (int j = a; j < b; j++) w += cc->c[j].w;
                int pad = wd[c] - w, lp = align[c] == 1 ? pad : align[c] == 2 ? pad / 2 : 0;
                cstr(&x, " ", 0);
                for (int j = 0; j < lp; j++) cstr(&x, " ", 0);
                for (int j = a; j < b; j++) cpush(&x, cc->c[j].b, cc->c[j].n, cc->c[j].w, cc->c[j].a);
                for (int j = 0; j < pad - lp; j++) cstr(&x, " ", 0);
                cstr(&x, " │", A_DIM);
            }
            lpush(L, emit(pre2, x.c, x.n)); free(x.c);
        }
        if (!r) tbl_border(L, pre2, wd, nc, "├", "┼", "┤");
    }
    tbl_border(L, pre2, wd, nc, "└", "┴", "┘");
    for (int i = 0; i < R * nc; i++) free(t[i].c);
    free(t);
    return 1;
}
// markdown into lines: headings, lists (nested, tasks), quotes, rules, tables, fenced code with highlighting
static void md_render(lines *L, const char *s, size_t n, const cells *p1, const cells *p2, int width) {
    const char **ls = NULL; size_t *ln = NULL; int nl = 0;
    for (size_t i = 0; ; ) {
        const char *e = memchr(s + i, '\n', n - i); size_t k = e ? (size_t)(e - s) : n;
        ls = realloc(ls, (nl + 1) * sizeof *ls); ln = realloc(ln, (nl + 1) * sizeof *ln); if (!ls || !ln) abort();
        ls[nl] = s + i; ln[nl++] = k - i;
        if (!e) break;
        i = k + 1;
    }
    int code = 0, lang = L_NONE, blk = 0;
    for (int li = 0; li < nl; li++) {
        const char *l = ls[li]; size_t m = ln[li], ind = 0;
        const cells *pa = L->n ? p2 : p1;
        while (ind < m && l[ind] == ' ') ind++;
        cells t = {0}, f = {0}, c = {0};   // text, first-row prefix, continuation prefix
        ccat(&f, pa); ccat(&c, p2);
        if (m - ind >= 3 && (!strncmp(l + ind, "```", 3) || !strncmp(l + ind, "~~~", 3))) {
            if (!code) {
                const char *tg = l + ind + 3; size_t tn = m - ind - 3, w = 0;
                while (tn && *tg == ' ') tg++, tn--;
                while (w < tn && tg[w] != ' ' && tg[w] != '{') w++;
                code = 1; blk = 0; lang = lang_of(tg, w);
            } else code = 0;
            free(f.c); free(c.c); continue;
        }
        if (code) {
            cstr(&f, "  ", 0); cstr(&c, "  ", 0);
            hl(&t, l, m, lang, &blk, 0);
        } else if (tbl_row(l, m) && li + 1 < nl && tbl_sep(ls[li + 1], ln[li + 1])) {
            int j = li + 2; while (j < nl && tbl_row(ls[j], ln[j])) j++;
            if (md_table(L, ls + li, ln + li, j - li, pa, p2, width)) { li = j - 1; free(f.c); free(c.c); continue; }
            md_inline(&t, l, m, 0);
        } else if (m > ind && l[ind] == '#') {
            size_t h = ind; while (h < m && l[h] == '#') h++;
            int lev = (int)(h - ind);
            while (h < m && l[h] == ' ') h++;
            md_inline(&t, l + h, m - h, A_BOLD | (lev == 1 ? A_UNDER : 0) | (lev > 2 ? A_ITAL : 0));
        } else if (m - ind >= 3 && strchr("-*_", l[ind]) && ({ size_t q = ind, k = 0; while (q < m && (l[q] == l[ind] || l[q] == ' ')) k += l[q++] == l[ind]; q == m && k >= 3; })) {
            int w = width - cells_w(pa); if (w > 80) w = 80;
            for (int k = 0; k < w; k++) cstr(&t, "─", A_DIM);
        } else if (m > ind && l[ind] == '>') {
            size_t q = ind; while (q < m && (l[q] == '>' || l[q] == ' ')) q++;
            cstr(&f, "▎ ", COL(C_GRAY)); cstr(&c, "▎ ", COL(C_GRAY));
            md_inline(&t, l + q, m - q, A_ITAL | COL(C_GRAY));
        } else {
            size_t q = ind; const char *mark = NULL; char num[24];
            if (q + 1 < m && strchr("-*+", l[q]) && l[q + 1] == ' ') { mark = (ind / 2) % 2 ? "◦ " : "• "; q += 2; }
            else { size_t d = q; while (d < m && is_dg(l[d])) d++; if (d > q && d - q < 10 && d + 1 < m && (l[d] == '.' || l[d] == ')') && l[d + 1] == ' ') { snprintf(num, sizeof num, "%.*s ", (int)(d - q + 1), l + q); mark = num; q = d + 2; } }
            if (mark && q + 3 < m && l[q] == '[' && strchr(" xX", l[q + 1]) && l[q + 2] == ']' && l[q + 3] == ' ') { mark = l[q + 1] == ' ' ? "☐ " : "☒ "; q += 4; }
            for (size_t k = 0; k < ind; k++) { cstr(&f, " ", 0); cstr(&c, " ", 0); }
            if (mark) {
                cells mk = {0}; cstr(&mk, mark, mark == num ? 0 : COL(C_GRAY));
                ccat(&f, &mk); for (int k = 0; k < cells_w(&mk); k++) cstr(&c, " ", 0);
                free(mk.c);
            }
            md_inline(&t, l + q, m - q, 0);
        }
        wrap(L, &t, &f, &c, width);
        free(t.c); free(f.c); free(c.c);
    }
    free(ls); free(ln);
}

// ---------------------------------------------------------------- the log
typedef struct { int kind, depth; sb text; int cw, expanded; size_t clen; int cshow, cside; lines cache;
                 int sw; size_t slen; lines side; } entry;   // side: E_THINK wrapped for the sidebar, at width sw
static entry *E; static int NE;
static int show_all;   // Ctrl-O: tool results in full
// Ctrl-T hides the reasoning sidebar; side_now: it is drawn (thinking folds to a line in the log); side_scroll: lines
// up from its end (the wheel over it); side_x: its first screen column (1-based), 0 when not drawn
static int side_off, side_now, side_scroll, side_prev, side_x;
static int scroll_lines, prev_total;

// Edit and Write results: "+   12 code" lines on a green or red background, the code highlighted
static void diff_cells(cells *t, const char *s, size_t n) {
    size_t e0 = strcspn(s, "\n"); if (e0 > n) e0 = n;
    int lang = lang_of_line(s, e0), blk = 0; char prev = 0;
    for (size_t i = 0; i < n; ) {
        const char *nl = memchr(s + i, '\n', n - i); size_t le = nl ? (size_t)(nl - s) : n;
        const char *l = s + i; size_t m = le - i;
        if (m && (l[0] == '+' || l[0] == '-')) {
            unsigned bg = BG(l[0] == '+' ? BG_ADD : BG_DEL);
            if (l[0] != prev) blk = 0;
            prev = l[0];
            cadd(t, l, 1, bg | COL(l[0] == '+' ? C_GREEN : C_RED));
            size_t k = 1;
            if (m >= 7 && l[6] == ' ' && is_dg(l[5])) { cadd(t, l + 1, 6, bg | A_DIM); k = 7; }
            hl(t, l + k, m - k, lang, &blk, bg);
        } else cadd(t, l, m, A_DIM);
        if (nl) cadd(t, "\n", 1, 0);
        i = le + (nl ? 1 : 0);
    }
}
static void entry_lines(entry *e, int width) {
    if (e->cw == width && e->clen == e->text.n && e->cshow == show_all && e->cside == side_now) return;
    lfree(&e->cache);
    e->cw = width; e->clen = e->text.n; e->cshow = show_all; e->cside = side_now;
    cells t = {0}, p1 = {0}, p2 = {0};
    for (int d = 0; d < e->depth; d++) { cadd(&p1, "    ", 4, 0); cadd(&p2, "    ", 4, 0); }
    const char *s = e->text.p ? e->text.p : ""; size_t n = e->text.n;
    while (n && s[n - 1] == '\n' && e->kind != E_USER) n--;
    lines all = {0};
    switch (e->kind) {
    case E_USER: cadd(&p1, "> ", 2, A_BOLD | COL(C_GRAY)); cadd(&p2, "  ", 2, 0); cadd(&t, s, n, COL(C_GRAY)); break;
    case E_TEXT: cstr(&p1, "● ", 0); cadd(&p2, "  ", 2, 0); md_render(&all, s, n, &p1, &p2, width); break;
    case E_THINK:
        cstr(&p1, "✻ ", A_DIM | A_ITAL); cadd(&p2, "  ", 2, 0);
        if (side_now) cstr(&t, "Reasoning in the sidebar", A_DIM | A_ITAL);
        else cadd(&t, s, n, A_DIM | A_ITAL);
        break;
    case E_TOOL: {
        cstr(&p1, "● ", COL(C_GREEN)); cadd(&p2, "  ", 2, 0);
        const char *par = memchr(s, '(', n); size_t k = par ? (size_t)(par - s) : n;
        cadd(&t, s, k, A_BOLD); cadd(&t, s + k, n - k, A_DIM);
        break;
    }
    case E_RESULT: case E_DIFF: case E_ERROR: case E_TODO:
        cstr(&p1, "  ⎿  ", A_DIM); cadd(&p2, "     ", 5, 0);
        if (e->kind == E_ERROR) cadd(&t, s, n, COL(C_RED));
        else if (e->kind == E_TODO)   // "k/n done", then a task a line: done struck through, the current one bold
            for (size_t i = 0; i < n; ) {
                const char *nl = memchr(s + i, '\n', n - i); size_t le = nl ? (size_t)(nl - s) : n;
                unsigned a = !strncmp(s + i, "☒", 3) ? A_DIM | A_STRIKE : !strncmp(s + i, "▶", 3) ? A_BOLD : i ? 0 : A_DIM;
                cadd(&t, s + i, le - i + (nl ? 1 : 0), a);
                i = le + (nl ? 1 : 0);
            }
        else if (e->kind == E_RESULT) cadd(&t, s, n, A_DIM);
        else diff_cells(&t, s, n);
        break;
    case E_WARN: cadd(&p1, "  ", 2, 0); cadd(&p2, "  ", 2, 0); cadd(&t, s, n, COL(C_YELLOW)); break;
    default: cadd(&p1, "  ", 2, 0); cadd(&p2, "  ", 2, 0); cadd(&t, s, n, A_DIM); break;
    }
    if (e->kind != E_TEXT) wrap(&all, &t, &p1, &p2, width);
    int keep = all.n;
    if (!show_all && e->kind == E_RESULT && all.n > 8) keep = 6;
    if (!show_all && e->kind == E_DIFF && all.n > 30) keep = 24;
    if (e->kind == E_THINK && all.n > 4) {   // the last lines: the reasoning as it moves on (narrow terminal)
        for (int i = 0; i < all.n - 4; i++) free(all.l[i]);
        memmove(all.l, all.l + all.n - 4, 4 * sizeof *all.l); all.n = 4;
        keep = 4;
    }
    for (int i = 0; i < keep; i++) lpush(&e->cache, all.l[i]);
    if (keep < all.n) {
        cells m = {0};
        char t2[96]; snprintf(t2, sizeof t2, "… +%d lines (ctrl+o to expand)", all.n - keep);
        cstr(&m, t2, A_DIM); wrap(&e->cache, &m, &p2, &p2, width);
        for (int i = keep; i < all.n; i++) free(all.l[i]);
        free(m.c);
    }
    free(all.l);
    // a blank line before each top-level block, not between a tool and its result
    if (e->kind != E_RESULT && e->kind != E_DIFF && e->kind != E_ERROR && e->kind != E_TODO && !(e->depth && e->kind != E_TOOL)) {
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
    if (C.json) return json_add(kind, depth, s);
    E = realloc(E, (NE + 1) * sizeof *E); if (!E) abort();
    entry *e = &E[NE]; memset(e, 0, sizeof *e);
    e->kind = kind; e->depth = depth; e->cw = -1;
    sb_puts(&e->text, s ? s : "");
    return NE++;
}
void tui_append(int idx, const char *s, size_t n) { if (C.json) json_append(idx, s, n); else if (idx >= 0 && idx < NE) sb_put(&E[idx].text, s, n); }
void tui_set(int idx, const char *s) { if (C.json) json_set(idx, s); else if (idx >= 0 && idx < NE) { E[idx].text.n = 0; sb_puts(&E[idx].text, s); } }
void tui_tool(int idx, const char *name, const jv *input) { if (C.json && idx >= 0) json_tool(idx, name, input); }
static int sel_on;
void tui_clear(void) {
    if (C.json) { json_clear(); return; }
    for (int i = 0; i < NE; i++) { free(E[i].text.p); lfree(&E[i].cache); lfree(&E[i].side); }
    free(E); E = NULL; NE = 0; scroll_lines = 0; sel_on = 0; side_scroll = 0;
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
static int ctx_used_n, out_tok_n, stream_n;
static double st_tps, st_turn; static char *st_branch;
static char hint[160]; static double hint_until;   // a short message in the status line
static jv todos_v;
static const char **cmd_names, **cmd_descs; static int ncmd;
void tui_busy(const char *what) {
    if (C.json) { if (tui_active) json_busy(what); return; }
    free(busy_label); busy_label = what ? xstrdup(what) : NULL;
    if (what) { busy_t0 = now_s(); stream_n = 0; }
    tui_redraw();
}
void tui_tokens(int ctx_used, int out_tok) { if (C.json) json_tokens(ctx_used, out_tok); ctx_used_n = ctx_used; out_tok_n = out_tok; }
void tui_stats(double tps, double turn, const char *br) {
    if (C.json) json_stats(tps, turn, br);
    if (tps >= 0) st_tps = tps;
    if (turn >= 0) st_turn = turn;
    if (br) { free(st_branch); st_branch = *br ? xstrdup(br) : NULL; }
}
void tui_stream_tick(void) { stream_n++; }
void tui_todos(const jv *t) { if (C.json) json_todos(t); jfree(&todos_v); todos_v = t ? jcopy(t) : jarr(); }
void tui_set_commands(const char **n, const char **d, int k) { if (C.json) json_set_commands(n, d, k); cmd_names = n; cmd_descs = d; ncmd = k; }
static void set_hint(const char *s) { snprintf(hint, sizeof hint, "%s", s); hint_until = now_s() + 2.5; }

// ---------------------------------------------------------------- input editor
static sb in; static size_t cur;
static char **hist; static int nhist, hpos;
static char **qd; static int nq;   // messages typed while the model works
static double ctrlc_t, esc_t;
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
void tui_set_input(const char *s) { if (C.json) json_set_input(s); else in_set(s); }
static size_t line_start(size_t i) { while (i && in.p[i - 1] != '\n') i--; return i; }
static size_t line_end(size_t i) { while (i < in.n && in.p[i] != '\n') i++; return i; }
static size_t col_of(size_t i) { size_t s = line_start(i), c = 0; while (s < i) { s = next_cp(s); c++; } return c; }
static size_t at_col(size_t ls, size_t col) { size_t i = ls, le = line_end(ls); while (col-- && i < le) i = next_cp(i); return i; }

// the prompt history, kept in ~/.metalmoe/history.jsonl ({"cwd", "text"} a line); this directory's entries are loaded
// shortcut: the file only grows; trim it when it gets large enough to slow the start
static void hist_push(const char *s) {
    if (nhist && !strcmp(hist[nhist - 1], s)) return;
    hist = realloc(hist, (nhist + 1) * sizeof *hist); if (!hist) abort();
    hist[nhist++] = xstrdup(s);
}
static void hist_load(void) {
    char *f = xasprintf("%s/history.jsonl", C.home_dir), *t = read_file(f, NULL);
    free(f);
    for (char *l = t; l && *l; ) {
        char *e = strchr(l, '\n'); if (e) *e = 0;
        jv *v = jparse_str(l);
        if (v) { const char *cw = jgets(v, "cwd"), *x = jgets(v, "text"); if (cw && x && !strcmp(cw, C.cwd)) hist_push(x); jfree_p(v); }
        if (!e) break;
        l = e + 1;
    }
    free(t);
    hpos = nhist;
}
static void hist_save(const char *s) {
    jv v = jobj(); jset(&v, "cwd", jstrv(C.cwd)); jset(&v, "text", jstrv(s));
    char *d = jdump(&v), *f = xasprintf("%s/history.jsonl", C.home_dir); jfree(&v);
    mkdirs(C.home_dir);
    int fd = open(f, O_WRONLY | O_CREAT | O_APPEND, 0600);
    if (fd >= 0) { sb l = {0}; sb_puts(&l, d); sb_puts(&l, "\n"); if (write(fd, l.p, l.n) < 0) {} close(fd); free(l.p); }
    free(d); free(f);
}

// Ctrl+R: search the history
static int rs_on, rs_idx; static sb rs_q; static char *rs_saved;
static void rs_search(int from) {
    for (int i = from; i >= 0; i--)
        if (!rs_q.n || strcasestr(hist[i], rs_q.p)) { rs_idx = i; in_set(hist[i]); return; }
}
static void rs_end(void) { rs_on = 0; free(rs_saved); rs_saved = NULL; hpos = nhist; }

// Ctrl+F: find in the transcript
typedef struct { int line, c0, c1; } hit;
static int fs_on, fs_cur = -1, fs_move, fs_jump; static sb fs_q;
static hit *hits; static int nhits;

// completion: /commands, and @files at the cursor
#define NCOMP 8
static char *comp_item[NCOMP]; static const char *comp_desc[NCOMP];
static int comp_n, comp_at, comp_sel; static size_t comp_s, comp_e;   // [comp_s, comp_e): the text a choice replaces
static char **pf; static int npf; static double pf_t;
static int in_keys;   // keys are being handled: a pump from inside (proc_run) must not read keys
static void comp_update(void) {
    for (int i = 0; i < comp_n; i++) free(comp_item[i]);
    comp_n = 0; comp_at = 0;
    if (dlg || !in.n) return;
    if (in.p[0] == '/' && !memchr(in.p, ' ', in.n) && !memchr(in.p, '\n', in.n)) {
        for (int i = 0; i < ncmd && comp_n < NCOMP; i++) if (!strncmp(cmd_names[i], in.p + 1, in.n - 1)) {
            comp_item[comp_n] = xasprintf("/%s", cmd_names[i]); comp_desc[comp_n++] = cmd_descs[i];
        }
        comp_s = 0; comp_e = in.n;
    } else {
        size_t s = cur; while (s && !strchr(" \t\n", in.p[s - 1])) s--;
        if (s >= in.n || in.p[s] != '@') return;
        size_t e = cur; while (e < in.n && !strchr(" \t\n", in.p[e])) e++;
        if (now_s() - pf_t > 15) {   // rg runs in proc_run, which pumps the UI: no key handling meanwhile
            int k = in_keys; in_keys = 1;
            for (int i = 0; i < npf; i++) free(pf[i]);
            free(pf); pf = NULL; npf = project_files(&pf);
            pf_t = now_s(); in_keys = k;
        }
        char *q = strndup(in.p + s + 1, cur - s - 1); size_t qn = strlen(q);
        int sc[NCOMP];
        for (int i = 0; i < npf; i++) {
            const char *f = pf[i], *b = strrchr(f, '/'); b = b ? b + 1 : f;
            int v = !qn ? 1 : !strncasecmp(b, q, qn) ? 4 : !strncasecmp(f, q, qn) ? 3 : strcasestr(b, q) ? 2 : strcasestr(f, q) ? 1 : 0;
            if (!v) continue;
            int at = comp_n;   // keep the best: higher score, then the shorter path
            while (at > 0 && (sc[at - 1] < v || (sc[at - 1] == v && strlen(comp_item[at - 1]) > strlen(f) + 1))) at--;
            if (at >= NCOMP) continue;
            if (comp_n == NCOMP) free(comp_item[--comp_n]);
            memmove(comp_item + at + 1, comp_item + at, (comp_n - at) * sizeof *comp_item);
            memmove(sc + at + 1, sc + at, (comp_n - at) * sizeof *sc);
            comp_item[at] = xasprintf("@%s", f); sc[at] = v; comp_n++;
        }
        for (int i = 0; i < comp_n; i++) comp_desc[i] = NULL;
        free(q);
        comp_at = 1; comp_s = s; comp_e = e;
    }
    if (comp_sel >= comp_n) comp_sel = 0;
}
static void in_word(const char *s, int path) {   // s and a blank at the cursor; path: \ before what would end it (see attach_files)
    sb c = {0};
    for (; *s; s++) { if (path && strchr(" \t,;)\"'`\\", *s)) sb_puts(&c, "\\"); sb_put(&c, s, 1); }
    sb_puts(&c, " ");
    in_insert(c.p, c.n); free(c.p);
}
static void comp_accept(void) {
    in_delete(comp_s, comp_e); cur = comp_s;
    in_word(comp_item[comp_sel], comp_at);
    comp_sel = 0;
}
// the picture in the clipboard (saved to a file), or the files copied in Finder, as @paths at the cursor
static void paste_files(void) {
    char *dir = xasprintf("%s/paste", C.home_dir); mkdirs(dir);
    char *fs = clipboard_files(dir, NULL); free(dir);
    if (!fs) { set_hint("No picture in the clipboard"); return; }
    if (cur && !strchr(" \t\n(", in.p[cur - 1])) in_insert(" ", 1);
    const char *home = getenv("HOME"); size_t h = strlen(home);
    for (char *p = strtok(fs, "\n"); p; p = strtok(NULL, "\n")) {
        char *at = !strncmp(p, home, h) && p[h] == '/' ? xasprintf("@~%s", p + h) : xasprintf("@%s", p);
        in_word(at, 1); free(at);
    }
    free(fs);
}

// ---------------------------------------------------------------- terminal
static void out(const char *s, size_t n) { while (n) { ssize_t k = write(1, s, n); if (k <= 0) return; s += k; n -= k; } }
static void get_size(void) { struct winsize ws; if (!ioctl(1, TIOCGWINSZ, &ws) && ws.ws_col > 0) { W = ws.ws_col; H = ws.ws_row; } }
static void on_winch(int s) { (void)s; winch = 1; }
int tui_start(void) {
    if (C.json) { json_start(); return 0; }
    if (!isatty(0) || !isatty(1)) return -1;
    setlocale(LC_CTYPE, "");
    tcgetattr(0, &orig_tio);
    struct termios t = orig_tio;
    t.c_lflag &= ~(ICANON | ECHO | ISIG | IEXTEN);
    t.c_iflag &= ~(IXON | ICRNL | INLCR | ISTRIP);
    t.c_cc[VMIN] = 0; t.c_cc[VTIME] = 0;
    tcsetattr(0, TCSAFLUSH, &t);
    // alternate screen, bracketed paste, mouse: buttons and drags (1002), SGR coordinates (1006)
    const char *s = "\x1b[?1049h\x1b[?2004h\x1b[?1000h\x1b[?1002h\x1b[?1006h\x1b[H\x1b[2J";
    out(s, strlen(s));
    signal(SIGWINCH, on_winch);
    get_size();
    tui_active = 1; todos_v = jarr();
    hist_load();
    return 0;
}
void tui_stop(void) {
    if (!tui_active) return;
    tui_active = 0;
    if (C.json) return;
    const char *s = "\x1b[?1000l\x1b[?1002l\x1b[?1006l\x1b[?2004l\x1b[?25h\x1b[?1049l";
    out(s, strlen(s));
    tcsetattr(0, TCSAFLUSH, &orig_tio);
}

// ---------------------------------------------------------------- drawn rows: plain text, marks, selection
// a row without escape sequences; (*col)[i]: the screen column where plain byte i starts, (*col)[n] the end
static char *plain_row(const char *raw, int **col) {
    sb o = {0}; int c = 0, *cs = NULL, cap = 0;
    for (const char *p = raw; *p; ) {
        if (*p == 0x1b && p[1] == '[') { p += 2; while (*p && !(*p >= 0x40 && *p <= 0x7e)) p++; if (*p) p++; continue; }
        int l = u8len(*p); for (int k = 1; k < l; k++) if (!p[k]) { l = k; break; }
        if (o.n + l + 1 > (size_t)cap) { cap = 2 * (o.n + l + 1) + 64; cs = realloc(cs, cap * sizeof *cs); if (!cs) abort(); }
        for (int k = 0; k < l; k++) cs[o.n + k] = c;
        sb_put(&o, p, l); c += cwidth(p, l); p += l;
    }
    if (!cs) { cs = malloc(sizeof *cs); if (!cs) abort(); }
    cs[o.n] = c;
    *col = cs;
    return o.p ? o.p : xstrdup("");
}
// raw with the screen columns [c0, c1) drawn with SGR parameters `on` added
static char *mark_row(const char *raw, int c0, int c1, const char *on) {
    sb o = {0}; int col = 0, inside = 0; const char *last = NULL; size_t lastn = 0;
    for (const char *p = raw; *p; ) {
        if (*p == 0x1b && p[1] == '[') {
            const char *q = p + 2; while (*q && !(*q >= 0x40 && *q <= 0x7e)) q++;
            if (*q) q++;
            sb_put(&o, p, q - p);
            if (q[-1] == 'm') { last = p; lastn = q - p; }
            if (inside) sb_printf(&o, "\x1b[%sm", on);
            p = q; continue;
        }
        int l = u8len(*p); for (int k = 1; k < l; k++) if (!p[k]) { l = k; break; }
        if (inside && col >= c1) { sb_puts(&o, "\x1b[0m"); if (last) sb_put(&o, last, lastn); inside = 0; }
        if (!inside && col >= c0 && col < c1) { sb_printf(&o, "\x1b[%sm", on); inside = 1; }
        sb_put(&o, p, l); col += cwidth(p, l); p += l;
    }
    if (inside) sb_puts(&o, "\x1b[0m");
    return o.p ? o.p : xstrdup("");
}
static int last_first, last_log_h;   // the log line at screen row 0 and the log's height, at the last redraw
typedef struct { int line, col; } pos;
static pos sel_a, sel_b; static int sel_drag;
static const char *log_line(int gi) {
    for (int i = 0; i < NE && gi >= 0; i++) { if (gi < E[i].cache.n) return E[i].cache.l[gi]; gi -= E[i].cache.n; }
    return NULL;
}
static void sel_norm(pos *a, pos *b) {
    *a = sel_a; *b = sel_b;
    if (a->line > b->line || (a->line == b->line && a->col > b->col)) { pos t = *a; *a = *b; *b = t; }
}
static void sel_copy(void) {
    pos a, b; sel_norm(&a, &b);
    sb o = {0};
    for (int gi = a.line < 0 ? 0 : a.line; gi <= b.line; gi++) {
        const char *raw = log_line(gi);
        if (!raw) continue;
        int *col; char *p = plain_row(raw, &col); size_t n = strlen(p), i0 = 0, i1;
        int c0 = gi == a.line ? a.col : 0, c1 = gi == b.line ? b.col + 1 : INT_MAX;
        while (i0 < n && col[i0] < c0) i0++;
        i1 = i0; while (i1 < n && col[i1] < c1) i1++;
        while (i1 > i0 && p[i1 - 1] == ' ') i1--;
        sb_put(&o, p + i0, i1 - i0);
        if (gi < b.line) sb_puts(&o, "\n");
        free(p); free(col);
    }
    FILE *f = popen("pbcopy", "w");
    int ok = f && o.p && fwrite(o.p, 1, o.n, f) == o.n;
    if (f) ok &= pclose(f) == 0;
    char m[96]; snprintf(m, sizeof m, ok ? "Copied %zu characters" : "Copy failed (pbcopy)", o.n);
    set_hint(m);
    free(o.p);
}
// every match of the find query in the log, top to bottom
// shortcut: scans the whole transcript at each redraw while find is open; index the lines if long sessions lag
static void find_hits(void) {
    nhits = 0;
    if (!fs_q.n) return;
    int cap = 0, gi = 0;
    for (int i = 0; i < NE; i++) for (int k = 0; k < E[i].cache.n; k++, gi++) {
        int *col; char *p = plain_row(E[i].cache.l[k], &col); size_t n = strlen(p);
        for (size_t j = 0; j + fs_q.n <= n && nhits < 20000; j++) {
            if (strncasecmp(p + j, fs_q.p, fs_q.n)) continue;
            if (nhits == cap) { cap = cap ? 2 * cap : 64; hits = realloc(hits, cap * sizeof *hits); if (!hits) abort(); }
            hits[nhits++] = (hit){ gi, col[j], col[j + fs_q.n] };
            j += fs_q.n - 1;
        }
        free(p); free(col);
    }
}

// ---------------------------------------------------------------- drawing
static void put_row(sb *f, const char *s) { sb_puts(f, s ? s : ""); sb_puts(f, "\x1b[0m\x1b[K"); }
static char *plain_line(const char *s, unsigned a, int width) {   // one row, cut to width
    cells c = {0}, none = {0}; cadd(&c, s, strlen(s), a);
    int w = 0, n = 0; while (n < c.n && w + c.c[n].w <= width) { if (c.c[n].b[0] == '\n') break; w += c.c[n].w; n++; }
    char *r = emit(&none, c.c, n); free(c.c); return r;
}
static int todo_rows(lines *L) {
    if (todos_v.t != J_ARR || !todos_v.n) return 0;
    int done = 0, cur = -1, first_open = -1;   // cur: the task in progress, else the first open one
    for (int i = 0; i < todos_v.n; i++) {
        const char *st = jgets(&todos_v.a[i], "status");
        if (st && !strcmp(st, "completed")) done++;
        else if (st && !strcmp(st, "in_progress")) { if (cur < 0) cur = i; }
        else if (first_open < 0) first_open = i;
    }
    if (cur < 0) cur = first_open;
    if (done == todos_v.n) return 0;
    char *hd = xasprintf("  Todos %d/%d done", done, todos_v.n);
    lpush(L, plain_line(hd, A_DIM, W)); free(hd);
    int first = todos_v.n > 8 && cur > 2 ? cur - 2 : 0;   // 8 rows at most, following the current task
    if (first > todos_v.n - 8 && todos_v.n > 8) first = todos_v.n - 8;
    for (int i = first; i < todos_v.n && L->n < 9; i++) {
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
        cells t = {0}; const char *ph = busy_label ? "Type to queue a message" : "Ask, / for commands, @ for files";
        cstr(&t, ph, A_DIM);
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
static char *status_row(void) {
    cells l = {0}, r = {0};
    if (now_s() < hint_until) cstr(&l, hint, COL(C_YELLOW));
    else {
        const char *ml = C.mode == MODE_ACCEPT_EDITS ? "⏵ accept edits, ask for the rest" : C.mode == MODE_PLAN ? "⏸ plan mode on" :
                         C.mode == MODE_DEFAULT ? "? ask before each change" : "⏵⏵ auto";
        cstr(&l, ml, C.mode == MODE_BYPASS ? A_DIM : COL(C_MAGENTA));
        cstr(&l, " (shift+tab to cycle)", A_DIM);
        if (scroll_lines) cstr(&l, " · scrolled (pgdn)", A_DIM);
    }
    char b[160];
    cstr(&r, C.model, A_DIM);
    if (st_branch) { snprintf(b, sizeof b, " · ⎇ %s", st_branch); cstr(&r, b, A_DIM); }
    int pct = C.ctx ? (int)(100.0 * ctx_used_n / C.ctx) : 0;
    snprintf(b, sizeof b, " · ctx %dk/%dk ", ctx_used_n / 1000, C.ctx / 1000); cstr(&r, b, A_DIM);
    snprintf(b, sizeof b, "%d%%", pct); cstr(&r, b, pct >= 90 ? COL(C_RED) : pct >= 70 ? COL(C_YELLOW) : A_DIM);
    if (st_tps > 0) { snprintf(b, sizeof b, " · %.1f tok/s", st_tps); cstr(&r, b, A_DIM); }
    if (st_turn > 0) { snprintf(b, sizeof b, " · last turn %.1fs", st_turn); cstr(&r, b, A_DIM); }
    int lw = cells_w(&l), rw = cells_w(&r);
    while (r.n && rw > W - 2) rw -= r.c[--r.n].w;
    while (l.n && lw + rw + 2 > W) lw -= l.c[--l.n].w;
    for (int i = lw; i < W - rw; i++) cstr(&l, " ", 0);
    ccat(&l, &r);
    cells none = {0};
    char *s = emit(&none, l.c, l.n); free(l.c); free(r.c);
    return s;
}
// an E_THINK entry wrapped for the sidebar, cached while width and text stay
static const lines *side_lines(entry *e, int sw) {
    if (e->sw == sw && e->slen == e->text.n) return &e->side;
    lfree(&e->side); e->sw = sw; e->slen = e->text.n;
    const char *s = e->text.p ? e->text.p : ""; size_t n = e->text.n;
    while (n && (s[n - 1] == '\n' || s[n - 1] == ' ')) n--;
    cells t = {0}, p = {0}; cadd(&p, " ", 1, 0); cadd(&t, s, n, A_ITAL);
    wrap(&e->side, &t, &p, &p, sw);
    free(t.c); free(p.c);
    return &e->side;
}
// the sidebar's row past the log's: the separator at column lw + 1, then its line
static void side_row(sb *f, const lines *side, int row, int lw, int sw) {
    if (!sw) return;
    sb_printf(f, "\x1b[%dG\x1b[0;2m│\x1b[0m", lw + 1);
    if (row < side->n) sb_puts(f, side->l[row]);
    sb_puts(f, "\x1b[0m");
}
void tui_redraw(void) {
    if (!tui_active || C.json) return;
    if (winch) { winch = 0; get_size(); }
    last_draw = now_s();
    sb f = {0};
    sb_puts(&f, "\x1b[?25l\x1b[H");
    // bottom panels, from the bottom up: status, input (or dialog), completion, queue, todos, spinner
    lines bot = {0};
    int crow = 0, ccol = 0, in_top = 0;
    lines dl = {0};
    if (dlg) {
        char *sep = NULL; { sb s = {0}; for (int i = 0; i < W; i++) sb_puts(&s, "─"); sep = s.p; }
        lpush(&dl, plain_line(sep, COL(C_BLUE), W)); free(sep);
        { cells t = {0}, none = {0}; cstr(&t, dlg->title, A_BOLD); wrap(&dl, &t, &none, &none, W); free(t.c); }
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
    if (!dlg && !rs_on && !fs_on) {
        comp_update();
        for (int i = 0; i < comp_n; i++) {
            char *s = comp_desc[i] ? xasprintf("  %-20s %s", comp_item[i], comp_desc[i]) : xasprintf("  %s", comp_item[i]);
            lpush(&comp, plain_line(s, i == comp_sel ? COL(C_BLUE) | A_BOLD : A_DIM, W)); free(s);
        }
    }
    lines td = {0}; todo_rows(&td);
    lines ql = {0};
    for (int i = 0; i < nq && i < 3; i++) {
        size_t k = strcspn(qd[i], "\n");
        char *s = xasprintf("  ↳ %.*s%s", (int)k, qd[i], qd[i][k] ? " …" : "");
        lpush(&ql, plain_line(s, A_DIM, W)); free(s);
    }
    if (nq > 3) { char m[64]; snprintf(m, sizeof m, "  … +%d more queued", nq - 3); lpush(&ql, plain_line(m, A_DIM, W)); }
    if (nq) lpush(&ql, plain_line("  queued: sent when the model finishes · ↑ on an empty input edits the last", A_DIM, W));
    char *spin = NULL;
    if (busy_label) {
        static const char *fr[] = { "⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏" };
        double t = now_s() - busy_t0;
        char tok[48] = ""; if (stream_n) snprintf(tok, sizeof tok, " · ↓ %d tokens", stream_n);
        char *s = xasprintf("%s %s… (%ds%s · esc to interrupt)", fr[(int)(t * 10) % 10], busy_label, (int)t, tok);
        spin = plain_line(s, COL(C_ORANGE), W); free(s);
    }
    char *bar = NULL;   // the search bars
    if (rs_on) {
        char *s = xasprintf("  search history: %s%s   (ctrl+r older · enter keep · esc cancel)", rs_q.p ? rs_q.p : "", rs_idx >= nhist ? "" : "");
        bar = plain_line(s, COL(C_CYAN), W); free(s);
    } else if (fs_on) {
        char cnt[48] = "";
        if (fs_q.n) snprintf(cnt, sizeof cnt, nhits ? "  %d/%d" : "  no match", fs_cur + 1, nhits);
        char *s = xasprintf("  find: %s%s   (enter/↑ older · ↓ newer · esc close)", fs_q.p ? fs_q.p : "", cnt);
        bar = plain_line(s, COL(C_CYAN), W); free(s);
    }
    // stack: [spinner][todos][queue][completion][search bar][separator][input|dialog][status]
    if (spin) lpush(&bot, spin);
    for (int i = 0; i < td.n; i++) lpush(&bot, td.l[i]);
    for (int i = 0; i < ql.n; i++) lpush(&bot, ql.l[i]);
    for (int i = 0; i < comp.n; i++) lpush(&bot, comp.l[i]);
    if (bar) lpush(&bot, bar);
    if (!dlg) { sb s = {0}; for (int i = 0; i < W; i++) sb_puts(&s, "─"); char *x = plain_line(s.p, A_DIM, W); free(s.p); lpush(&bot, x); }
    in_top = bot.n;
    for (int i = 0; i < (dlg ? dl.n : inl.n); i++) lpush(&bot, dlg ? dl.l[i] : inl.l[i]);
    lpush(&bot, status_row());
    int log_h = H - bot.n; if (log_h < 1) log_h = 1;
    // the reasoning sidebar, right of the log (W >= 100, a third of the width): every thinking block of the session,
    // a rule between them, its end in view unless scrolled with the wheel over it
    int think = 0, sw = 0;
    for (int i = 0; i < NE; i++) think += E[i].kind == E_THINK;
    if (!side_off && think && W >= 100) { sw = W / 3; if (sw > 70) sw = 70; }
    side_now = sw > 0;
    int lw = W - (sw ? sw + 1 : 0);
    side_x = sw ? lw + 2 : 0;
    lines side = {0};   // rows to draw; the lines are borrowed from the entries' caches, the header and rules owned
    char *owned[64]; int nown = 0;
    if (sw) {
        const char **sl = NULL; int st = 0, cap = 0;
        char *rule = NULL; { cells r = {0}, none = {0}; cstr(&r, " ", 0); for (int k = 0; k < sw - 2; k++) cstr(&r, "─", A_DIM); rule = emit(&none, r.c, r.n); free(r.c); }
        for (int i = 0; i < NE; i++) {
            if (E[i].kind != E_THINK) continue;
            const lines *L = side_lines(&E[i], sw);
            if (st + L->n + 1 > cap) { cap = 2 * (st + L->n + 1); sl = realloc(sl, cap * sizeof *sl); if (!sl) abort(); }
            if (st) sl[st++] = rule;
            for (int k = 0; k < L->n; k++) sl[st++] = L->l[k];
        }
        int view = log_h - 1;
        if (side_scroll) side_scroll += st - side_prev;   // stay put while the reasoning streams in
        side_prev = st;
        if (side_scroll > st - view) side_scroll = st - view;
        if (side_scroll < 0) side_scroll = 0;
        cells h = {0}, none = {0};
        cstr(&h, " ✻ Reasoning", A_BOLD | COL(C_GRAY));
        cstr(&h, side_scroll ? " · scrolled (wheel down)" : " (wheel scrolls · ctrl+t hides)", A_DIM);
        owned[nown++] = emit(&none, h.c, h.n); free(h.c);
        lpush(&side, owned[0]);
        for (int k = st - view - side_scroll > 0 ? st - view - side_scroll : 0; k < st && side.n < log_h; k++) lpush(&side, (char *)sl[k]);
        owned[nown++] = rule;
        free(sl);
    }
    // the log, from the bottom
    int total = 0;
    for (int i = 0; i < NE; i++) { entry_lines(&E[i], lw); total += E[i].cache.n; }
    if (scroll_lines) scroll_lines += total - prev_total;   // stay put while text streams in
    prev_total = total;
    if (fs_on) {
        find_hits();
        if (nhits) {
            if (fs_cur < 0 || fs_cur >= nhits) fs_cur = nhits - 1;
            else fs_cur = (fs_cur + fs_move + nhits) % nhits;
            if (fs_jump) scroll_lines = total - log_h - (hits[fs_cur].line - log_h / 2);
        } else fs_cur = -1;
        fs_move = fs_jump = 0;
    }
    if (scroll_lines > total - log_h) scroll_lines = total - log_h;
    if (scroll_lines < 0) scroll_lines = 0;
    int first = total - log_h - scroll_lines;   // the log line at screen row 0 (may be < 0: blank rows on top)
    last_first = first; last_log_h = log_h;
    pos sa, sz; sel_norm(&sa, &sz);
    int li = 0, ei = 0, eo = 0, hp = 0;   // walk to line `first`
    for (int row = 0; row < log_h; row++) {
        int want = first + row;
        if (want < 0) {
            put_row(&f, "");
            side_row(&f, &side, row, lw, sw);
            sb_puts(&f, "\r\n"); continue;
        }
        while (ei < NE && li + E[ei].cache.n - eo <= want) { li += E[ei].cache.n - eo; ei++; eo = 0; }
        char *own = NULL; const char *raw = ei < NE ? E[ei].cache.l[eo + want - li] : "";
        if (fs_on) {
            while (hp < nhits && hits[hp].line < want) hp++;
            for (int h = hp; h < nhits && hits[h].line == want; h++) {
                char *m = mark_row(raw, hits[h].c0, hits[h].c1, h == fs_cur ? "30;48;5;214" : "7");
                free(own); own = m; raw = own;
            }
        }
        if (sel_on && want >= sa.line && want <= sz.line) {
            char *m = mark_row(raw, want == sa.line ? sa.col : 0, want == sz.line ? sz.col + 1 : INT_MAX, "7");
            free(own); own = m; raw = own;
        }
        put_row(&f, raw); free(own);
        side_row(&f, &side, row, lw, sw);
        sb_puts(&f, "\r\n");
    }
    free(side.l);
    for (int i = 0; i < nown; i++) free(owned[i]);
    for (int i = 0; i < bot.n; i++) { put_row(&f, bot.l[i]); if (i + 1 < bot.n) sb_puts(&f, "\r\n"); }
    if (!dlg) sb_printf(&f, "\x1b[%d;%dH\x1b[?25h", log_h + in_top + crow + 1, ccol + 1);
    out(f.p, f.n);
    free(f.p);
    for (int i = 0; i < bot.n; i++) free(bot.l[i]);
    free(bot.l); free(dl.l); free(inl.l); free(comp.l); free(td.l); free(ql.l);
}

// ---------------------------------------------------------------- keys
enum { K_NONE, K_CHAR, K_ENTER, K_NEWLINE, K_BS, K_DEL, K_LEFT, K_RIGHT, K_UP, K_DOWN, K_HOME, K_END, K_PGUP, K_PGDN,
       K_ESC, K_TAB, K_STAB, K_CTRL, K_PASTE, K_WUP, K_WDOWN, K_WLEFT, K_WRIGHT, K_WDEL, K_MOUSE };
typedef struct { int k; char ch[8]; int chn; int ctrl; sb paste; int mb, mx, my, mrel; } key;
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
            if (seq[2] == '<') {   // SGR mouse: ESC[<b;x;yM (press, drag) or m (release)
                if (sscanf(seq + 3, "%d;%d;%d", &k->mb, &k->mx, &k->my) != 3) return 1;
                k->k = k->mb == 64 ? K_WUP : k->mb == 65 ? K_WDOWN : K_MOUSE;
                k->mrel = seq[sn - 1] == 'm';
                return 1;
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
static void paste_norm(key *k, sb *p) {   // \r\n and \r become \n
    for (size_t i = 0; i < k->paste.n; i++) {
        char ch = k->paste.p[i];
        if (ch == '\r') { if (i + 1 < k->paste.n && k->paste.p[i + 1] == '\n') continue; ch = '\n'; }
        sb_put(p, &ch, 1);
    }
    free(k->paste.p); k->paste.p = NULL;
}

// left button: press starts a selection in the log, drag extends it (scrolling at the edges), release copies it
static void mouse(key *k) {
    int row = k->my - 1, col = k->mx - 1;
    if (!k->mrel && k->mb == 0) {
        sel_on = sel_drag = row < last_log_h;
        sel_a = sel_b = (pos){ last_first + row, col };
    } else if (k->mb == 32 && sel_drag) {
        if (row <= 0) scroll_lines++;
        else if (row >= last_log_h - 1 && scroll_lines > 0) scroll_lines--;
        if (row >= last_log_h) row = last_log_h - 1;
        if (row < 0) row = 0;
        sel_b = (pos){ last_first + row, col };
    } else if (k->mrel && sel_drag) {
        sel_drag = 0;
        if (sel_a.line == sel_b.line && sel_a.col == sel_b.col) sel_on = 0;
        else sel_copy();
    }
}
// keys of the modes over the editor (mouse, history search, find, completion); 1: the key was used
static int mode_key(key *k) {
    if (k->k == K_MOUSE) { mouse(k); return 1; }
    if (k->k == K_WUP || k->k == K_WDOWN) return 0;
    if (sel_on && !sel_drag) sel_on = 0;
    if (rs_on) {
        if (k->k == K_CHAR || k->k == K_PASTE) {
            if (k->k == K_PASTE) { sb p = {0}; paste_norm(k, &p); if (p.p) sb_put(&rs_q, p.p, p.n); free(p.p); }
            else sb_put(&rs_q, k->ch, k->chn);
            rs_search(nhist - 1); return 1;
        }
        if (k->k == K_BS) { while (rs_q.n && (rs_q.p[rs_q.n - 1] & 0xC0) == 0x80) rs_q.n--; if (rs_q.n) rs_q.p[--rs_q.n] = 0; rs_search(nhist - 1); return 1; }
        if (k->k == K_CTRL && k->ctrl == 'r') { rs_search(rs_idx - 1); return 1; }
        if (k->k == K_ESC || (k->k == K_CTRL && (k->ctrl == 'g' || k->ctrl == 'c'))) { in_set(rs_saved); rs_end(); return 1; }
        if (k->k == K_ENTER) { rs_end(); return 1; }
        rs_end(); return 0;   // any other key keeps the match and does its usual job
    }
    if (fs_on) {
        if (k->k == K_CHAR || k->k == K_PASTE) {
            if (k->k == K_PASTE) { sb p = {0}; paste_norm(k, &p); if (p.p) sb_put(&fs_q, p.p, p.n); free(p.p); }
            else sb_put(&fs_q, k->ch, k->chn);
            fs_cur = -1; fs_jump = 1; return 1;
        }
        if (k->k == K_BS) { while (fs_q.n && (fs_q.p[fs_q.n - 1] & 0xC0) == 0x80) fs_q.n--; if (fs_q.n) fs_q.p[--fs_q.n] = 0; fs_cur = -1; fs_jump = 1; return 1; }
        if (k->k == K_ENTER || k->k == K_UP || (k->k == K_CTRL && k->ctrl == 'f')) { fs_move = -1; fs_jump = 1; return 1; }
        if (k->k == K_DOWN) { fs_move = 1; fs_jump = 1; return 1; }
        if (k->k == K_ESC || (k->k == K_CTRL && (k->ctrl == 'g' || k->ctrl == 'c'))) { fs_on = 0; return 1; }
        return k->k != K_PGUP && k->k != K_PGDN;
    }
    if (k->k == K_CTRL && k->ctrl == 'r') {
        if (!nhist) { set_hint("No history yet"); return 1; }
        rs_on = 1; rs_q.n = 0; if (rs_q.p) rs_q.p[0] = 0;
        free(rs_saved); rs_saved = xstrdup(in.p ? in.p : ""); rs_idx = nhist;
        rs_search(nhist - 1);
        return 1;
    }
    if (k->k == K_CTRL && k->ctrl == 'f') { fs_on = 1; fs_q.n = 0; if (fs_q.p) fs_q.p[0] = 0; fs_cur = -1; return 1; }
    if (k->k == K_UP || k->k == K_DOWN || k->k == K_TAB || k->k == K_ENTER) {
        comp_update();
        if (comp_n) {
            if (k->k == K_UP) { comp_sel = (comp_sel + comp_n - 1) % comp_n; return 1; }
            if (k->k == K_DOWN) { comp_sel = (comp_sel + 1) % comp_n; return 1; }
            if (k->k == K_TAB || comp_at) { comp_accept(); return 1; }
            int exact = 0;   // Enter on /comm: the chosen command runs
            for (int i = 0; i < ncmd; i++) exact |= in.n - 1 == strlen(cmd_names[i]) && !strncmp(cmd_names[i], in.p + 1, in.n - 1);
            if (!exact) comp_accept();
            return 0;
        }
    }
    comp_sel = 0;
    return 0;
}
// editing keys shared by the idle input and the busy pump; returns 1 when Enter submitted the line
static int edit_key(key *k) {
    switch (k->k) {
    case K_CHAR: in_insert(k->ch, k->chn); break;
    case K_PASTE: { sb p = {0}; paste_norm(k, &p); if (p.p) in_insert(p.p, p.n); else paste_files(); free(p.p); break; }   // empty: no text there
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
    case K_WUP: if (side_x && k->mx >= side_x) side_scroll += 3; else scroll_lines += 3; break;
    case K_WDOWN:
        if (side_x && k->mx >= side_x) { side_scroll -= 3; if (side_scroll < 0) side_scroll = 0; }
        else { scroll_lines -= 3; if (scroll_lines < 0) scroll_lines = 0; }
        break;
    case K_STAB: {   // auto -> plan -> ask -> accept edits -> auto
        static const int next[NMODES] = { [MODE_BYPASS] = MODE_PLAN, [MODE_PLAN] = MODE_DEFAULT, [MODE_DEFAULT] = MODE_ACCEPT_EDITS, [MODE_ACCEPT_EDITS] = MODE_BYPASS };
        C.mode = next[C.mode]; tui_mode_changed = 1; break;
    }
    case K_CTRL:
        switch (k->ctrl) {
        case 'a': cur = line_start(cur); break;
        case 'e': cur = line_end(cur); break;
        case 'b': cur = prev_cp(cur); break;
        case 'k': in_delete(cur, line_end(cur) == cur && cur < in.n ? cur + 1 : line_end(cur)); break;
        case 'u': in_delete(line_start(cur), cur); break;
        case 'w': { size_t e = cur; while (cur && in.p[cur - 1] == ' ') cur--; while (cur && in.p[cur - 1] != ' ' && in.p[cur - 1] != '\n') cur = prev_cp(cur); in_delete(cur, e); break; }
        case 'j': in_insert("\n", 1); break;
        case 'v': paste_files(); break;
        case 'o': show_all = !show_all; break;
        case 't': side_off = !side_off; break;
        case 'l': { const char *s = "\x1b[2J"; out(s, strlen(s)); break; }
        }
        break;
    }
    return 0;
}
static char *take_input(void) {
    char *s = xstrdup(in.p ? in.p : "");
    if (*s) { hist_push(s); hist_save(s); }
    hpos = nhist;
    in_set(""); scroll_lines = 0;
    return s;
}
void tui_pump(void) {
    if (!tui_active || in_keys) return;
    if (C.json) { json_pump(); return; }
    key k; int changed = 0;
    in_keys = 1;
    while (read_key(&k, 0)) {
        changed = 1;
        if (mode_key(&k)) continue;
        if (k.k == K_ESC || (k.k == K_CTRL && k.ctrl == 'c')) { g_interrupt = 1; continue; }
        if (k.k == K_UP && !in.n && nq) { in_set(qd[--nq]); free(qd[nq]); continue; }
        if (edit_key(&k) && in.n) {
            qd = realloc(qd, (nq + 1) * sizeof *qd); if (!qd) abort();
            qd[nq++] = take_input();
        }
    }
    in_keys = 0;
    if (changed || winch || now_s() - last_draw > 0.1) tui_redraw();
}
char *tui_take_queued(void) {   // the queued messages joined, NULL if none
    if (C.json) return json_take_queued();
    if (!nq) return NULL;
    sb s = {0};
    for (int i = 0; i < nq; i++) { if (i) sb_puts(&s, "\n\n"); sb_puts(&s, qd[i]); free(qd[i]); }
    nq = 0;
    return s.p;
}
char *tui_input(void) {
    if (C.json) return json_input();
    if (nq) return tui_take_queued();   // the queued messages go together
    for (;;) {
        tui_redraw();
        key k;
        if (!read_key(&k, 500)) continue;
        in_keys = 1; int used = mode_key(&k); in_keys = 0;
        if (used) continue;
        if (k.k == K_CTRL && k.ctrl == 'd' && !in.n) return NULL;
        if (k.k == K_CTRL && k.ctrl == 'c') {
            if (in.n) { in_set(""); continue; }
            if (now_s() - ctrlc_t < 2) return NULL;
            ctrlc_t = now_s(); set_hint("Press Ctrl-C again to exit"); continue;
        }
        if (k.k == K_ESC) {
            if (in.n) { in_set(""); continue; }
            if (now_s() - esc_t < 1) { esc_t = 0; tui_rewind = 1; return xstrdup(""); }
            esc_t = now_s(); set_hint("Esc again to rewind the conversation"); continue;
        }
        if (edit_key(&k)) {
            if (!in.n) continue;
            return take_input();
        }
    }
}
int tui_choose(const char *title, const char *body, const char **opts, int nopts, int asked) {
    if (!tui_active) return -1;
    if (C.json) return json_choose(title, body, opts, nopts, asked);
    dialog d = { title, body, opts, nopts, 0 };
    dlg = &d;
    int r = -1;
    tui_redraw();
    // what is typed before the question can be read is no answer to it: it goes to the input line, until the keyboard rests
    for (double t = now_s(); asked && now_s() - t < 0.5 && !g_interrupt; ) if (kn || fill(50)) { tui_pump(); t = now_s(); }
    while (!g_interrupt) {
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
        else if (k.k == K_PASTE) free(k.paste.p);
    }
    dlg = NULL; g_interrupt = 0;
    tui_redraw();
    return r;
}
