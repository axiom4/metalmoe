// Compares our tokenizer with llama.cpp's on built-in strings and on files given as arguments.
// usage: tok_test model-00001.gguf [file ...]
#include "gguf.h"
#include "tokenizer.h"
#include "llama.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *CASES[] = {
    "Hello world", "  leading spaces", "trailing spaces   ", "tabs\tand\nnewlines\n\n\n  x",
    "I'm don't we'll they've she'd it's YOU'RE", "Perché però così è già città",
    "numbers 1234567 3.14159 -42 1e10", "emoji 😀🎉👍🏽 mix", "中文测试，日本語のテキスト、한국어",
    "def f(x):\n    return x**2  # comment\n", "<|im_start|>user\nciao<|im_end|>\n<|im_start|>assistant\n",
    "<think>\nragiono\n</think>\n\nrisposta", "<tool_call>\n{\"name\": \"bash\", \"arguments\": {\"cmd\": \"ls -la\"}}\n</tool_call>",
    "a\r\nb\r\n\r\n", "   \n   ", "x  \n", "!!!???...,,,", " (foo) [bar] {baz}", "naïve café résumé ñ",
    "Ελληνικά Русский العربية עברית हिन्दी", "\xe2\x80\x8b zero width", "", " ", "\n",
};

static int check(const tokenizer *t, const struct llama_vocab *v, const char *s, int len, const char *label) {
    int cap = len * 2 + 16;
    int32_t *a = malloc(cap * 4), *b = malloc(cap * 4);
    int na = tok_encode(t, s, len, a, cap, 1);
    int nb = llama_tokenize(v, s, len, b, cap, false, true);
    int ok = na == nb && !memcmp(a, b, na * 4);
    if (!ok) {
        int i = 0; while (i < na && i < nb && a[i] == b[i]) i++;
        printf("FAIL %s: ours %d llama %d, first diff at %d\n", label, na, nb, i);
        for (int k = i; k < i + 6 && (k < na || k < nb); k++) {
            char p1[64] = "", p2[64] = "";
            if (k < na) p1[tok_piece(t, a[k], p1, 63)] = 0;
            if (k < nb) p2[tok_piece(t, b[k], p2, 63)] = 0;
            printf("   [%d] ours %d '%s' | llama %d '%s'\n", k, k < na ? a[k] : -1, p1, k < nb ? b[k] : -1, p2);
        }
    }
    // round trip
    if (ok) {
        char *buf = malloc(len * 4 + 64); int o = 0;
        for (int i = 0; i < na; i++) o += tok_piece(t, a[i], buf + o, len * 4 + 64 - o);
        if (o != len || memcmp(buf, s, len)) { printf("FAIL roundtrip %s\n", label); ok = 0; }
        free(buf);
    }
    free(a); free(b);
    return ok;
}

int main(int argc, char **argv) {
    gguf g;
    if (gguf_open(&g, argv[1])) { fprintf(stderr, "gguf open failed\n"); return 1; }
    tokenizer *t = tok_load(&g);
    if (!t) { fprintf(stderr, "tok_load failed\n"); return 1; }

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    struct llama_model *m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "llama load failed\n"); return 1; }
    const struct llama_vocab *v = llama_model_get_vocab(m);

    int pass = 0, total = 0;
    for (size_t i = 0; i < sizeof CASES / sizeof *CASES; i++) {
        char label[32]; snprintf(label, sizeof label, "case %zu", i);
        pass += check(t, v, CASES[i], (int)strlen(CASES[i]), label); total++;
    }
    for (int f = 2; f < argc; f++) {
        FILE *fp = fopen(argv[f], "rb"); if (!fp) continue;
        fseek(fp, 0, SEEK_END); long n = ftell(fp); fseek(fp, 0, SEEK_SET);
        char *s = malloc(n); fread(s, 1, n, fp); fclose(fp);
        pass += check(t, v, s, (int)n, argv[f]); total++;
        free(s);
    }
    printf("%d/%d passed\n", pass, total);
    return pass != total;
}
