// Growable buffer and a small JSON reader/writer, shared by metalmoe_server and metalmoe_agent.
#pragma once
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------- growable buffer ----------
typedef struct { char *p; size_t n, cap; } sb;
static inline void sb_put(sb *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; if (!(b->p = realloc(b->p, b->cap))) abort(); }
    memcpy(b->p + b->n, s, n); b->n += n; b->p[b->n] = 0;
}
static inline void sb_puts(sb *b, const char *s) { sb_put(b, s, strlen(s)); }
static inline void sb_printf(sb *b, const char *f, ...) {
    va_list a; va_start(a, f); int n = vsnprintf(NULL, 0, f, a); va_end(a);
    if (n < 0) return;
    if (b->n + n + 1 > b->cap) { b->cap = (b->n + n + 1) * 2; if (!(b->p = realloc(b->p, b->cap))) abort(); }
    va_start(a, f); vsnprintf(b->p + b->n, n + 1, f, a); va_end(a); b->n += n;
}

// ---------- JSON ----------
enum { J_NULL, J_FALSE, J_TRUE, J_NUM, J_STR, J_ARR, J_OBJ };
// s: a string's bytes (NUL-terminated, len) or a number's text. a[n]: items or values, k[n]: object keys, in order.
typedef struct jv { int t, n, cap; char *s; size_t len; struct jv *a; char **k; } jv;
typedef struct { const char *p, *e; } jp;

static inline void jfree(jv *v) {
    for (int i = 0; i < v->n; i++) { jfree(&v->a[i]); if (v->k) free(v->k[i]); }
    free(v->a); free(v->k); free(v->s); memset(v, 0, sizeof *v);
}
static inline void ws(jp *j) { while (j->p < j->e && (*j->p == ' ' || *j->p == '\t' || *j->p == '\n' || *j->p == '\r')) j->p++; }
static inline int hex4(const char *p) {
    int v = 0;
    for (int i = 0; i < 4; i++) {
        int c = p[i] | 32, d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
        if (d < 0) return -1;
        v = v * 16 + d;
    }
    return v;
}
static inline void utf8(sb *b, unsigned c) {
    char o[4]; int n;
    if (c < 0x80) o[0] = c, n = 1;
    else if (c < 0x800) o[0] = 0xC0 | c >> 6, o[1] = 0x80 | (c & 63), n = 2;
    else if (c < 0x10000) o[0] = 0xE0 | c >> 12, o[1] = 0x80 | (c >> 6 & 63), o[2] = 0x80 | (c & 63), n = 3;
    else o[0] = 0xF0 | c >> 18, o[1] = 0x80 | (c >> 12 & 63), o[2] = 0x80 | (c >> 6 & 63), o[3] = 0x80 | (c & 63), n = 4;
    sb_put(b, o, n);
}
static inline int jstr(jp *j, sb *b) {   // at the opening quote
    j->p++;
    while (j->p < j->e && *j->p != '"') {
        const char *r = j->p;
        while (j->p < j->e && *j->p != '"' && *j->p != '\\') j->p++;
        sb_put(b, r, j->p - r);
        if (j->p >= j->e || *j->p == '"') break;
        if (++j->p >= j->e) return -1;
        char c = *j->p++, o = c;
        if (c == 'u') {
            if (j->e - j->p < 4) return -1;
            int u = hex4(j->p), l;
            if (u < 0) return -1;
            j->p += 4;
            if (u >= 0xD800 && u < 0xDC00 && j->e - j->p >= 6 && j->p[0] == '\\' && j->p[1] == 'u' &&
                (l = hex4(j->p + 2)) >= 0xDC00 && l < 0xE000) u = 0x10000 + ((u - 0xD800) << 10) + (l - 0xDC00), j->p += 6;
            utf8(b, u); continue;
        }
        switch (c) {
        case 'n': o = '\n'; break; case 't': o = '\t'; break; case 'r': o = '\r'; break;
        case 'b': o = '\b'; break; case 'f': o = '\f'; break;
        case '"': case '\\': case '/': break;
        default: return -1;
        }
        sb_put(b, &o, 1);
    }
    if (j->p >= j->e) return -1;
    j->p++;
    if (!b->p) sb_put(b, "", 0);
    return 0;
}
// the end of the JSON number at p (-?(0|[1-9]d*)(.d+)?([eE][+-]?d+)?), NULL if there is none: "1.2.3" or a date
// is then not a whole value, and a tool parameter stays a string instead of going out as invalid JSON
static inline const char *jnum(const char *p, const char *e) {
#define DIG(p) ((p) < e && *(p) >= '0' && *(p) <= '9')
    if (p < e && *p == '-') p++;
    if (!DIG(p)) return NULL;
    if (*p == '0') p++; else while (DIG(p)) p++;
    if (p < e && *p == '.') { if (!DIG(p + 1)) return NULL; p++; while (DIG(p)) p++; }
    if (p < e && (*p == 'e' || *p == 'E')) {
        p++;
        if (p < e && (*p == '+' || *p == '-')) p++;
        if (!DIG(p)) return NULL;
        while (DIG(p)) p++;
    }
    return p;
#undef DIG
}
static inline jv *jpush(jv *v) {
    if (v->n == v->cap) {
        v->cap = v->cap ? 2 * v->cap : 4;
        if (!(v->a = realloc(v->a, v->cap * sizeof *v->a))) abort();
        if (v->t == J_OBJ && !(v->k = realloc(v->k, v->cap * sizeof *v->k))) abort();
    }
    memset(&v->a[v->n], 0, sizeof *v->a);
    if (v->k) v->k[v->n] = NULL;
    return &v->a[v->n++];
}
static inline int jparse(jp *j, jv *v, int depth) {
    ws(j);
    if (j->p >= j->e || depth > 256) return -1;
    char c = *j->p;
    if (c == '{' || c == '[') {
        int obj = c == '{'; char close = obj ? '}' : ']';
        v->t = obj ? J_OBJ : J_ARR; j->p++; ws(j);
        if (j->p < j->e && *j->p == close) { j->p++; return 0; }
        for (;;) {
            ws(j);
            sb key = {0};
            if (obj && (j->p >= j->e || *j->p != '"' || jstr(j, &key))) { free(key.p); return -1; }
            jv *x = jpush(v);
            if (obj) {
                v->k[v->n - 1] = key.p; ws(j);
                if (j->p >= j->e || *j->p++ != ':') return -1;
            }
            if (jparse(j, x, depth + 1)) return -1;
            ws(j);
            if (j->p < j->e && *j->p == ',') { j->p++; continue; }
            if (j->p < j->e && *j->p == close) { j->p++; return 0; }
            return -1;
        }
    }
    if (c == '"') { sb s = {0}; v->t = J_STR; if (jstr(j, &s)) { free(s.p); return -1; } v->s = s.p; v->len = s.n; return 0; }
    static const char *lit[] = { "null", "false", "true" };
    for (int i = 0; i < 3; i++) {
        size_t n = strlen(lit[i]);
        if ((size_t)(j->e - j->p) >= n && !memcmp(j->p, lit[i], n)) { v->t = i; j->p += n; return 0; }
    }
    const char *s = j->p;
    if (!(j->p = jnum(s, j->e))) return -1;
    v->t = J_NUM; v->s = strndup(s, j->p - s); v->len = j->p - s;
    return 0;
}
// the whole text is one JSON value
static inline int jparse_all(const char *s, size_t n, jv *v) {
    jp j = { s, s + n };
    memset(v, 0, sizeof *v);
    if (jparse(&j, v, 0)) { jfree(v); return -1; }
    ws(&j);
    if (j.p != j.e) { jfree(v); return -1; }
    return 0;
}
static inline jv *jget(const jv *o, const char *key) {
    if (!o || o->t != J_OBJ) return NULL;
    for (int i = 0; i < o->n; i++) if (!strcmp(o->k[i], key)) return &o->a[i];
    return NULL;
}
static inline const char *jgets(const jv *o, const char *key) { jv *v = jget(o, key); return v && v->t == J_STR ? v->s : NULL; }

// written as Python's json.dumps writes it (the template's tojson): ", " and ": ", non-ASCII kept
static inline void jw_str(sb *b, const char *s, size_t n) {
    sb_put(b, "\"", 1);
    size_t r = 0;
    for (size_t i = 0; i < n; i++) {
        unsigned char c = s[i]; const char *e = NULL; char u[8];
        switch (c) {
        case '"': e = "\\\""; break; case '\\': e = "\\\\"; break; case '\n': e = "\\n"; break;
        case '\r': e = "\\r"; break; case '\t': e = "\\t"; break; case '\b': e = "\\b"; break; case '\f': e = "\\f"; break;
        default: if (c < 0x20) snprintf(u, sizeof u, "\\u%04x", c), e = u;
        }
        if (!e) continue;
        sb_put(b, s + r, i - r); sb_puts(b, e); r = i + 1;
    }
    sb_put(b, s + r, n - r);
    sb_put(b, "\"", 1);
}
static inline void jw(sb *b, const jv *v) {
    switch (v->t) {
    case J_NULL: sb_puts(b, "null"); break;
    case J_FALSE: sb_puts(b, "false"); break;
    case J_TRUE: sb_puts(b, "true"); break;
    case J_NUM: sb_puts(b, v->s); break;
    case J_STR: jw_str(b, v->s, v->len); break;
    default:
        sb_puts(b, v->t == J_OBJ ? "{" : "[");
        for (int i = 0; i < v->n; i++) {
            if (i) sb_puts(b, ", ");
            if (v->t == J_OBJ) { jw_str(b, v->k[i], strlen(v->k[i])); sb_puts(b, ": "); }
            jw(b, &v->a[i]);
        }
        sb_puts(b, v->t == J_OBJ ? "}" : "]");
    }
}

// compact (",", ":"), keys sorted by code point when sorted (recursively): Inkling's tojson(sort_keys=true)
static inline void jw_c(sb *b, const jv *v, int sorted) {
    if (v->t != J_OBJ && v->t != J_ARR) { jw(b, v); return; }
    int *ix = malloc((v->n + 1) * sizeof *ix);
    if (!ix) abort();
    for (int i = 0; i < v->n; i++) ix[i] = i;
    for (int i = 1; sorted && v->t == J_OBJ && i < v->n; i++)   // insertion sort: few keys
        for (int j = i; j > 0 && strcmp(v->k[ix[j - 1]], v->k[ix[j]]) > 0; j--) { int x = ix[j]; ix[j] = ix[j - 1]; ix[j - 1] = x; }
    sb_puts(b, v->t == J_OBJ ? "{" : "[");
    for (int i = 0; i < v->n; i++) {
        if (i) sb_puts(b, ",");
        if (v->t == J_OBJ) { jw_str(b, v->k[ix[i]], strlen(v->k[ix[i]])); sb_puts(b, ":"); }
        jw_c(b, &v->a[ix[i]], sorted);
    }
    sb_puts(b, v->t == J_OBJ ? "}" : "]");
    free(ix);
}
