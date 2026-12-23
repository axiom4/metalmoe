#include "tokenizer.h"
#include "unicode_tab.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *s; int n; int v; } hent;
typedef struct { hent *e; uint32_t mask; } htab;

struct tokenizer {
    int n_vocab;
    const char **str; int *len; int32_t *type;   // token strings point into the GGUF mmap
    htab vocab, merges;
    int32_t *special; int n_special;              // control + user-defined ids, longest first
    int32_t eos, im_end, endoftext;
    int gpt4o;                                    // tokenizer.ggml.pre "inkling2": GPT-4o pre-tokenizer, whole pre-tokens first
    int tekken;                                   // "tekken-num3" (Mistral 5): the same with gpt4o set, but for the differences below
    uint32_t byte2cp[256];
    int16_t cp2byte[512];                         // mapped codepoints are all < 512
};

// ---------- utf8 ----------
static int utf8_dec(const unsigned char *s, int n, uint32_t *cp) {
    unsigned c = s[0];
    int l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
    if (l > n) l = 1;
    if (l == 1) { *cp = c; return 1; }
    uint32_t v = c & (0x7F >> l);
    for (int i = 1; i < l; i++) {
        if ((s[i] & 0xC0) != 0x80) { *cp = c; return 1; }   // invalid: treat lead byte alone
        v = (v << 6) | (s[i] & 0x3F);
    }
    *cp = v; return l;
}
static int utf8_enc(uint32_t cp, char *o) {
    if (cp < 0x80) { o[0] = cp; return 1; }
    if (cp < 0x800) { o[0] = 0xC0 | cp >> 6; o[1] = 0x80 | (cp & 63); return 2; }
    if (cp < 0x10000) { o[0] = 0xE0 | cp >> 12; o[1] = 0x80 | (cp >> 6 & 63); o[2] = 0x80 | (cp & 63); return 3; }
    o[0] = 0xF0 | cp >> 18; o[1] = 0x80 | (cp >> 12 & 63); o[2] = 0x80 | (cp >> 6 & 63); o[3] = 0x80 | (cp & 63); return 4;
}

// ---------- unicode classes ----------
static int in_tab(const uint32_t (*t)[2], int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int m = (lo + hi) / 2;
        if (cp < t[m][0]) hi = m - 1; else if (cp > t[m][1]) lo = m + 1; else return 1;
    }
    return 0;
}
#define NT(x) ((int)(sizeof(x) / sizeof(x[0])))
static int is_L(uint32_t c) { return c < 128 ? ((c | 32) - 'a' < 26) : in_tab(UNI_L, NT(UNI_L), c); }
static int is_M(uint32_t c) { return c >= 0x300 && in_tab(UNI_M, NT(UNI_M), c); }
static int is_N(uint32_t c) { return c < 128 ? (c - '0' < 10) : in_tab(UNI_N, NT(UNI_N), c); }
static int is_WS(uint32_t c) {  // PCRE/llama.cpp \s set
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static int is_LM(uint32_t c) { return is_L(c) || is_M(c); }
static int is_other(uint32_t c) { return !is_WS(c) && !is_L(c) && !is_M(c) && !is_N(c); }
static int is_nl(uint32_t c) { return c == '\r' || c == '\n'; }

// ---------- hash ----------
static uint32_t fnv(const char *s, int n) { uint32_t h = 2166136261u; for (int i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 16777619u; return h; }
static void ht_init(htab *h, int n) { uint32_t c = 1; while (c < (uint32_t)n * 2) c <<= 1; h->e = calloc(c, sizeof(hent)); h->mask = c - 1; }
static void ht_put(htab *h, const char *s, int n, int v) {
    uint32_t i = fnv(s, n) & h->mask;
    while (h->e[i].s) { if (h->e[i].n == n && !memcmp(h->e[i].s, s, n)) return; i = (i + 1) & h->mask; } // keep first
    h->e[i] = (hent){ s, n, v };
}
static int ht_get(const htab *h, const char *s, int n) {
    uint32_t i = fnv(s, n) & h->mask;
    while (h->e[i].s) { if (h->e[i].n == n && !memcmp(h->e[i].s, s, n)) return h->e[i].v; i = (i + 1) & h->mask; }
    return -1;
}

static int cmp_len_desc(void *t, const void *a, const void *b) {  // BSD qsort_r order
    const tokenizer *k = t; return k->len[*(const int32_t *)b] - k->len[*(const int32_t *)a];
}

tokenizer *tok_load(const gguf *g) {
    const gkv *kt = gguf_find(g, "tokenizer.ggml.tokens"), *km = gguf_find(g, "tokenizer.ggml.merges"),
              *ky = gguf_find(g, "tokenizer.ggml.token_type"), *ke = gguf_find(g, "tokenizer.ggml.eos_token_id");
    if (!kt || !km || !ky || kt->type != GT_ARR || km->type != GT_ARR || ky->type != GT_ARR || kt->v.a.et != GT_STR ||
        km->v.a.et != GT_STR || ky->v.a.et != GT_I32 || ky->v.a.n != kt->v.a.n || kt->v.a.n == 0 || kt->v.a.n > INT32_MAX ||
        km->v.a.n > INT32_MAX) return NULL;   // arrays already bounds-checked by gguf_open

    tokenizer *t = calloc(1, sizeof *t);
    int n = t->n_vocab = (int)kt->v.a.n;
    t->str = malloc(n * sizeof *t->str); t->len = malloc(n * sizeof(int)); t->type = malloc(n * sizeof(int32_t));
    ht_init(&t->vocab, n);
    const uint8_t *p = kt->v.a.p;
    for (int i = 0; i < n; i++) {
        uint64_t l; memcpy(&l, p, 8); p += 8;
        t->str[i] = (const char *)p; t->len[i] = (int)l; p += l;
        ht_put(&t->vocab, t->str[i], t->len[i], i);
    }
    memcpy(t->type, ky->v.a.p, n * sizeof(int32_t));
    int nm = (int)km->v.a.n;
    ht_init(&t->merges, nm);
    p = km->v.a.p;
    for (int i = 0; i < nm; i++) {
        uint64_t l; memcpy(&l, p, 8); p += 8;
        ht_put(&t->merges, (const char *)p, (int)l, i);
        p += l;
    }
    t->special = malloc(n * sizeof(int32_t));
    for (int i = 0; i < n; i++) if (t->type[i] == 3 || t->type[i] == 4) t->special[t->n_special++] = i;
    qsort_r(t->special, t->n_special, sizeof(int32_t), t, cmp_len_desc);
    t->eos = ke ? (int32_t)ke->v.u : -1;
    const gkv *kp = gguf_find(g, "tokenizer.ggml.pre");
    t->gpt4o = kp && kp->type == GT_STR && kp->v.s.n == 8 && !memcmp(kp->v.s.s, "inkling2", 8);
    t->tekken = kp && kp->type == GT_STR && kp->v.s.n == 11 && !memcmp(kp->v.s.s, "tekken-num3", 11);
    t->gpt4o |= t->tekken;
    t->im_end = tok_find(t, "<|im_end|>");
    if (t->im_end < 0) t->im_end = tok_find(t, "<|eot|>");   // Muse Glimmer's end of turn (its eos is <|end_of_text|>)
    t->endoftext = tok_find(t, "<|endoftext|>");
    // GPT-2 bytes_to_unicode
    int k = 0;
    for (int b = 0; b < 256; b++) {
        int keep = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174);
        t->byte2cp[b] = keep ? b : 256 + k++;
        t->cp2byte[t->byte2cp[b]] = b;
    }
    return t;
}

int32_t tok_find(const tokenizer *t, const char *s) { return ht_get(&t->vocab, s, (int)strlen(s)); }
int tok_n_vocab(const tokenizer *t) { return t->n_vocab; }
int tok_is_eog(const tokenizer *t, int32_t id) { return id == t->eos || id == t->im_end || id == t->endoftext; }
int tok_is_control(const tokenizer *t, int32_t id) { return id >= 0 && id < t->n_vocab && t->type[id] == 3; }

// ---------- BPE on one pre-token ----------
static int bpe_word(const tokenizer *t, const unsigned char *w, int wn, int32_t *out, int cap, int n) {
    char m[1024 * 2]; int ml = 0;          // mapped form, each byte -> 1..2 utf8 bytes
    int so[1024], sl[1024], ns = 0;        // symbols: offset/len into m
    if (wn > 1000) {                        // shortcut: very long runs are split into 1000-byte pieces, rare (long digit/space runs never get here)
        int k = bpe_word(t, w, 1000, out, cap, n);
        return bpe_word(t, w + 1000, wn - 1000, out, cap, k);
    }
    for (int i = 0; i < wn; i++) { so[ns] = ml; sl[ns] = utf8_enc(t->byte2cp[w[i]], m + ml); ml += sl[ns++]; }
    if (t->gpt4o) {                         // ignore_merges: a pre-token in the vocabulary is one token
        int id = ht_get(&t->vocab, m, ml);
        if (id >= 0) { if (n < cap) out[n] = id; return n + 1; }
    }
    char key[512];
    for (;;) {
        int best = -1, br = 1 << 30;
        for (int i = 0; i + 1 < ns; i++) {
            if (sl[i] + sl[i + 1] + 1 > (int)sizeof key) continue;
            memcpy(key, m + so[i], sl[i]); key[sl[i]] = ' '; memcpy(key + sl[i] + 1, m + so[i + 1], sl[i + 1]);
            int r = ht_get(&t->merges, key, sl[i] + sl[i + 1] + 1);
            if (r >= 0 && r < br) { br = r; best = i; }
        }
        if (best < 0) break;
        sl[best] += sl[best + 1];          // symbols are contiguous in m
        memmove(so + best + 1, so + best + 2, (ns - best - 2) * sizeof(int));
        memmove(sl + best + 1, sl + best + 2, (ns - best - 2) * sizeof(int));
        ns--;
    }
    for (int i = 0; i < ns; i++) {
        int id = ht_get(&t->vocab, m + so[i], sl[i]);
        if (id >= 0) { if (n < cap) out[n] = id; n++; continue; }
        // fallback: one token per mapped char (always in a byte-level vocab)
        for (int j = 0; j < sl[i];) {
            uint32_t cp; int l = utf8_dec((const unsigned char *)m + so[i] + j, sl[i] - j, &cp);
            id = ht_get(&t->vocab, m + so[i] + j, l);
            if (n < cap) out[n] = id; n++; j += l;
        }
    }
    return n;
}

// ---------- pre-tokenizer: Qwen35 regex, leftmost-first alternation ----------
// (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
// | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
static int pre_match(const uint32_t *c, int n, int i) {
    #define LC(k) (i + (k) < n ? (c[i + (k)] | 32) : 0)
    if (c[i] == '\'' && i + 1 < n) {
        uint32_t a = LC(1), b = LC(2);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
    }
    #undef LC
    if (!is_nl(c[i]) && !is_L(c[i]) && !is_N(c[i]) && i + 1 < n && is_LM(c[i + 1])) {
        int j = i + 1; while (j < n && is_LM(c[j])) j++; return j;
    }
    if (is_LM(c[i])) { int j = i; while (j < n && is_LM(c[j])) j++; return j; }
    if (is_N(c[i])) return i + 1;
    {
        int s = c[i] == ' ' && i + 1 < n && is_other(c[i + 1]) ? i + 1 : i;
        if (is_other(c[s])) {
            int j = s; while (j < n && is_other(c[j])) j++;
            while (j < n && is_nl(c[j])) j++;
            return j;
        }
    }
    int e = i; while (e < n && is_WS(c[e])) e++;        // whitespace run [i, e)
    int last_nl = -1; for (int j = i; j < e; j++) if (is_nl(c[j])) last_nl = j;
    if (last_nl >= 0) return last_nl + 1;
    if (e == n) return e;
    if (e - i >= 2) return e - 1;
    return e;
}

// GPT-4o regex as llama.cpp runs it ("upper" = a letter or mark other than a-z, "lower" = other than A-Z):
// [^\r\n\p{L}\p{N}]?U*W+C?|[^\r\n\p{L}\p{N}]?U+W*C?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
// with C = (?i:'s|'t|'re|'ve|'m|'ll|'d)
static int is_U(uint32_t c) { return is_LM(c) && !(c >= 'a' && c <= 'z'); }
static int is_W(uint32_t c) { return is_LM(c) && !(c >= 'A' && c <= 'Z'); }
static int contraction(const uint32_t *c, int n, int j) {
    if (j + 1 >= n || c[j] != '\'') return j;
    uint32_t a = c[j + 1] | 32, b = j + 2 < n ? c[j + 2] | 32 : 0;
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return j + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return j + 3;
    return j;
}
// Tekken: the exact classes (U = letters and marks but Ll, W = but Lu and Lt), no contractions, digits in groups of 3
// from the right
static int is_TU(uint32_t c) { return c < 128 ? c >= 'A' && c <= 'Z' : is_LM(c) && !in_tab(UNI_LL, NT(UNI_LL), c); }
static int is_TW(uint32_t c) { return c < 128 ? c >= 'a' && c <= 'z' : is_LM(c) && !in_tab(UNI_LUT, NT(UNI_LUT), c); }
static int letters_tekken(const uint32_t *c, int n, int s, int alt) {
    int a = s; while (a < n && is_TU(c[a])) a++;
    int k = a;
    if (alt == 2) { if (a == s) return -1; }
    else { while (k >= s && !(k < n && is_TW(c[k]))) k--; if (k < s) return -1; }
    while (k < n && is_TW(c[k])) k++;
    return k;
}
static int letters(const uint32_t *c, int n, int s, int alt) {   // one of the two letter alternatives at s, or -1
    int a = s; while (a < n && is_U(c[a])) a++;                   // U run [s, a)
    if (alt == 2) { if (a == s) return -1; while (a < n && is_W(c[a])) a++; return contraction(c, n, a); }
    for (int k = a; k >= s; k--) {                                // U* backs off until W+ matches
        if (k < n && is_W(c[k])) { int j = k; while (j < n && is_W(c[j])) j++; return contraction(c, n, j); }
    }
    return -1;
}
static int pre_match_gpt4o(const uint32_t *c, int n, int i, int tekken) {
    int (*word)(const uint32_t *, int, int, int) = tekken ? letters_tekken : letters;
    int pre = !is_nl(c[i]) && !is_L(c[i]) && !is_N(c[i]) && i + 1 < n;
    for (int alt = 1; alt <= 2; alt++) {
        int j = pre ? word(c, n, i + 1, alt) : -1;
        if (j < 0) j = word(c, n, i, alt);
        if (j > i) return j;
    }
    if (is_N(c[i]) && tekken) { int j = i; while (j < n && is_N(c[j])) j++; return i + ((j - i) % 3 ? (j - i) % 3 : 3); }
    if (is_N(c[i])) { int j = i; while (j < n && j < i + 3 && is_N(c[j])) j++; return j; }
    {
        int s = c[i] == ' ' && i + 1 < n && !is_WS(c[i + 1]) && !is_L(c[i + 1]) && !is_N(c[i + 1]) ? i + 1 : i;
        if (!is_WS(c[s]) && !is_L(c[s]) && !is_N(c[s])) {
            int j = s; while (j < n && !is_WS(c[j]) && !is_L(c[j]) && !is_N(c[j])) j++;
            while (j < n && (is_nl(c[j]) || c[j] == '/')) j++;
            return j;
        }
    }
    int e = i; while (e < n && is_WS(c[e])) e++;
    int last_nl = -1; for (int j = i; j < e; j++) if (is_nl(c[j])) last_nl = j;
    if (last_nl >= 0) return last_nl + 1;
    if (e == n) return e;
    if (e - i >= 2) return e - 1;
    return e;
}

static int encode_text(const tokenizer *t, const unsigned char *s, int len, int32_t *out, int cap, int n) {
    if (len <= 0) return n;
    uint32_t *cp = malloc((len + 1) * sizeof *cp);
    int *off = malloc((len + 1) * sizeof *off), nc = 0;
    for (int i = 0; i < len;) { off[nc] = i; i += utf8_dec(s + i, len - i, &cp[nc]); nc++; }
    off[nc] = len;
    for (int i = 0; i < nc;) {
        int j = t->gpt4o ? pre_match_gpt4o(cp, nc, i, t->tekken) : pre_match(cp, nc, i);
        n = bpe_word(t, s + off[i], off[j] - off[i], out, cap, n);
        i = j;
    }
    free(cp); free(off);
    return n;
}

int tok_encode(const tokenizer *t, const char *text, int len, int32_t *out, int cap, int parse_special) {
    const unsigned char *s = (const unsigned char *)text;
    int n = 0, start = 0;
    for (int i = 0; i < len; i++) {
        if (s[i] != '<' && s[i] != '[') continue;   // shortcut: all Qwen special tokens start with '<' or '['; scan others if a vocab differs
        for (int k = 0; k < t->n_special; k++) {
            int32_t id = t->special[k];
            if (t->type[id] == 3 && !parse_special) continue;
            int l = t->len[id];
            if (l <= len - i && !memcmp(s + i, t->str[id], l)) {
                n = encode_text(t, s + start, i - start, out, cap, n);
                if (n < cap) out[n] = id; n++;
                i += l - 1; start = i + 1;
                break;
            }
        }
    }
    n = encode_text(t, s + start, len - start, out, cap, n);
    return n <= cap ? n : -n;
}

int tok_piece(const tokenizer *t, int32_t id, char *buf, int cap) {
    if (id < 0 || id >= t->n_vocab) return 0;
    const unsigned char *s = (const unsigned char *)t->str[id];
    int l = t->len[id], o = 0;
    if (t->type[id] == 3 || t->type[id] == 4) { if (l > cap) l = cap; memcpy(buf, s, l); return l; }
    for (int i = 0; i < l && o < cap;) {
        uint32_t cp; i += utf8_dec(s + i, l - i, &cp);
        buf[o++] = cp < 512 ? (char)t->cp2byte[cp] : '?';
    }
    return o;
}
