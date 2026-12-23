// Built-in tools, their schemas, and the path of every tool call: PreToolUse hooks, permission rules and dialog,
// the run, PostToolUse hooks, the transcript.
#include "agent.h"
#include "../mac.h"
#include "vision.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <resolv.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

jv g_todos;
enum { MAX_RESULT = 30000, MAX_READ = 100000 };

// ---------------------------------------------------------------- schemas
static const char *SCHEMAS = "["
"{\"name\": \"Read\", \"description\": \"Read a file from the local file system. Returns lines prefixed with their line numbers (cat -n format). By default reads up to 2000 lines from the start; give offset (1-based line) and limit for long files. Lines longer than 2000 characters are cut. A PDF file gives the text of its pages, at most 10 at a time: choose them with pages. Read a file before editing or overwriting it.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"file_path\": {\"type\": \"string\", \"description\": \"Absolute path, or relative to the working directory\"}, \"offset\": {\"type\": \"integer\", \"description\": \"First line to read, from 1\"}, \"limit\": {\"type\": \"integer\", \"description\": \"Number of lines to read\"}, \"pages\": {\"type\": \"string\", \"description\": \"Pages of a PDF file, such as \\\"3\\\" or \\\"1-5\\\"; default the first 10\"}}, \"required\": [\"file_path\"]}},"
"{\"name\": \"Write\", \"description\": \"Write a file, replacing it if it exists (read it first in that case). Creates parent directories. Prefer Edit for changes to an existing file.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"file_path\": {\"type\": \"string\"}, \"content\": {\"type\": \"string\"}}, \"required\": [\"file_path\", \"content\"]}},"
"{\"name\": \"Edit\", \"description\": \"Replace exact text in a file (read it first). old_string must match the file exactly, including indentation, and occur exactly once unless replace_all is true: include enough surrounding lines to make it unique. Do not include the line-number prefix from Read. An empty old_string creates a new file with new_string.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"file_path\": {\"type\": \"string\"}, \"old_string\": {\"type\": \"string\"}, \"new_string\": {\"type\": \"string\"}, \"replace_all\": {\"type\": \"boolean\", \"description\": \"Replace every occurrence\"}}, \"required\": [\"file_path\", \"old_string\", \"new_string\"]}},"
"{\"name\": \"Bash\", \"description\": \"Run a bash command in the working directory and return its output (stdout and stderr) and exit code. The directory persists between calls (cd works); other shell state does not. Default timeout 120000 ms, max 600000. Set run_in_background for servers and long jobs, then read them with BashOutput. Use Read, Edit, Glob and Grep instead of cat, sed, find and grep.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}, \"description\": {\"type\": \"string\", \"description\": \"What the command does, in 5-10 words\"}, \"timeout\": {\"type\": \"integer\", \"description\": \"Milliseconds\"}, \"run_in_background\": {\"type\": \"boolean\"}}, \"required\": [\"command\"]}},"
"{\"name\": \"BashOutput\", \"description\": \"Get the new output of a background command started with Bash run_in_background, and whether it is still running.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"bash_id\": {\"type\": \"string\"}}, \"required\": [\"bash_id\"]}},"
"{\"name\": \"KillShell\", \"description\": \"Stop a background command started with Bash run_in_background.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"shell_id\": {\"type\": \"string\"}}, \"required\": [\"shell_id\"]}},"
"{\"name\": \"Glob\", \"description\": \"Find files by glob pattern (\\\"**/*.c\\\", \\\"src/**/*.ts\\\"), newest first, skipping files ignored by git. Returns absolute paths, at most 100.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\"}, \"path\": {\"type\": \"string\", \"description\": \"Directory to search, default the working directory\"}}, \"required\": [\"pattern\"]}},"
"{\"name\": \"Grep\", \"description\": \"Search file contents with ripgrep (Rust regex syntax). output_mode: files_with_matches (default, file paths), content (matching lines, with -n line numbers and -A/-B/-C context), count. Filter files with glob (\\\"*.js\\\") or type (\\\"py\\\").\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"pattern\": {\"type\": \"string\"}, \"path\": {\"type\": \"string\"}, \"glob\": {\"type\": \"string\"}, \"type\": {\"type\": \"string\"}, \"output_mode\": {\"type\": \"string\", \"enum\": [\"content\", \"files_with_matches\", \"count\"]}, \"-i\": {\"type\": \"boolean\"}, \"-n\": {\"type\": \"boolean\"}, \"-A\": {\"type\": \"integer\"}, \"-B\": {\"type\": \"integer\"}, \"-C\": {\"type\": \"integer\"}, \"multiline\": {\"type\": \"boolean\"}, \"head_limit\": {\"type\": \"integer\", \"description\": \"Only the first N lines of output\"}}, \"required\": [\"pattern\"]}},"
"{\"name\": \"WebFetch\", \"description\": \"Fetch a URL (HTML becomes text) and answer prompt from its content. http is upgraded to https.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"url\": {\"type\": \"string\"}, \"prompt\": {\"type\": \"string\", \"description\": \"What to extract from the page\"}}, \"required\": [\"url\", \"prompt\"]}},"
"{\"name\": \"TodoWrite\", \"description\": \"Create or update the task list for the current work: the whole list each time. Use it for tasks with 3 or more steps. Keep exactly one task in_progress while working, mark each completed as soon as it is done.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"todos\": {\"type\": \"array\", \"items\": {\"type\": \"object\", \"properties\": {\"content\": {\"type\": \"string\"}, \"status\": {\"type\": \"string\", \"enum\": [\"pending\", \"in_progress\", \"completed\"]}, \"activeForm\": {\"type\": \"string\"}}, \"required\": [\"content\", \"status\"]}}}, \"required\": [\"todos\"]}},"
"{\"name\": \"Task\", \"description\": \"Start a subagent with its own context for a self-contained task (a broad search, a research question, an independent change). It sees only prompt, so give it everything it needs; it returns one final report. subagent_type: general-purpose or a custom agent listed in the system prompt.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"description\": {\"type\": \"string\", \"description\": \"3-5 words\"}, \"prompt\": {\"type\": \"string\"}, \"subagent_type\": {\"type\": \"string\"}}, \"required\": [\"description\", \"prompt\"]}},"
"{\"name\": \"AskUserQuestion\", \"description\": \"Ask the user a question with a few answer options when a decision is theirs to make. The user can also type another answer.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"question\": {\"type\": \"string\"}, \"options\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}}}, \"required\": [\"question\", \"options\"]}},"
"{\"name\": \"ExitPlanMode\", \"description\": \"In plan mode: present the finished plan (markdown) for the user's approval before changing anything.\", "
 "\"input_schema\": {\"type\": \"object\", \"properties\": {\"plan\": {\"type\": \"string\"}}, \"required\": [\"plan\"]}}"
"]";
static jv builtin;
void tools_init(void) {
    jv *s = jparse_str(SCHEMAS);
    if (!s) { fprintf(stderr, "internal: tool schemas\n"); exit(1); }
    builtin = *s; free(s);
    g_todos = jarr();
}
static int in_list(const char *list, const char *name) {
    if (!list) return 1;
    char *l = xstrdup(list); int found = 0;
    for (char *t = strtok(l, ", "); t; t = strtok(NULL, ", ")) found |= !strcmp(t, name);
    free(l); return found;
}
jv tools_schema(int subagent, const char *only) {
    jv t = jarr();
    for (int i = 0; i < builtin.n; i++) {
        const char *n = jgets(&builtin.a[i], "name");
        if (subagent && (!strcmp(n, "Task") || !strcmp(n, "ExitPlanMode") || !strcmp(n, "AskUserQuestion"))) continue;
        if (!in_list(only, n)) continue;
        jappend(&t, jcopy(&builtin.a[i]));
        if (!strcmp(n, "Read") && !C.no_images) {
            char *d = xasprintf("%s An image file (PNG, JPEG, GIF, WebP, HEIC...) is shown to you as a picture, and so are the pages of a PDF if you read at most 5.", jgets(&builtin.a[i], "description"));
            jset(&t.a[t.n - 1], "description", jstrv(d)); free(d);
        }
    }
    jv m = jarr(); mcp_tools(&m);
    for (int i = 0; i < m.n; i++) if (in_list(only, jgets(&m.a[i], "name"))) jappend(&t, jcopy(&m.a[i]));
    jfree(&m);
    if (!only || in_list(only, "WebSearch")) {   // the server's tool: SearXNG on metalmoe_server -w
        jv w = jobj(); jset(&w, "type", jstrv("web_search_20250305")); jset(&w, "name", jstrv("web_search")); jset(&w, "max_uses", jnumv(5));
        jappend(&t, w);
    }
    return t;
}

// ---------------------------------------------------------------- display
static const char *rel(const char *p) {   // inside the working directory: relative
    size_t n = strlen(C.cwd);
    return p && !strncmp(p, C.cwd, n) && p[n] == '/' ? p + n + 1 : p;
}
void tool_display(const char *name, const jv *in, sb *o) {
    const char *arg = NULL; char *own = NULL;
    if (!strcmp(name, "Bash")) arg = jgets(in, "command");
    else if (!strcmp(name, "Read") || !strcmp(name, "Write") || !strcmp(name, "Edit")) { const char *p = jgets(in, "file_path"); if (p) { own = abs_path(p); arg = rel(own); } }
    else if (!strcmp(name, "Glob")) arg = jgets(in, "pattern");
    else if (!strcmp(name, "Grep")) { const char *p = jgets(in, "pattern"), *d = jgets(in, "path"); own = xasprintf("\"%s\"%s%s", p ? p : "", d ? " in " : "", d ? d : ""); arg = own; }
    else if (!strcmp(name, "WebFetch")) arg = jgets(in, "url");
    else if (!strcmp(name, "Task")) arg = jgets(in, "description");
    else if (!strcmp(name, "BashOutput")) arg = jgets(in, "bash_id");
    else if (!strcmp(name, "KillShell")) arg = jgets(in, "shell_id");
    else if (!strcmp(name, "web_search")) arg = jgets(in, "query");
    else if (!strncmp(name, "mcp__", 5)) { own = jdump(in); arg = own; }
    const char *shown = !strcmp(name, "TodoWrite") ? "Update Todos" : !strcmp(name, "web_search") ? "Web Search" : name;
    sb_puts(o, shown);
    if (arg) {
        sb_puts(o, "(");
        size_t n = strcspn(arg, "\n"); int cut = n > 160 || arg[n];
        sb_put(o, arg, n > 160 ? 160 : n);
        if (cut) sb_puts(o, "…");
        sb_puts(o, ")");
    }
    free(own);
}

// ---------------------------------------------------------------- file state: Edit and Write need a Read first
typedef struct { char *path; struct timespec mt; } seen;
static seen *S; static int NS;
static seen *seen_get(const char *p) { for (int i = 0; i < NS; i++) if (!strcmp(S[i].path, p)) return &S[i]; return NULL; }
static void seen_set(const char *p) {
    struct stat st; if (stat(p, &st)) return;
    seen *s = seen_get(p);
    if (!s) { S = realloc(S, (NS + 1) * sizeof *S); s = &S[NS++]; s->path = xstrdup(p); }
    s->mt = st.st_mtimespec;
}
static const char *stale(const char *p) {   // NULL: fine to change
    struct stat st;
    if (stat(p, &st)) return NULL;   // a new file
    seen *s = seen_get(p);
    if (!s) return "File has not been read yet. Read it first before writing to it.";
    if (s->mt.tv_sec != st.st_mtimespec.tv_sec || s->mt.tv_nsec != st.st_mtimespec.tv_nsec)
        return "File has been modified since it was read (by the user or a tool). Read it again before writing to it.";
    return NULL;
}
static tool_result ok(char *t) { tool_result r = { t, 0, 0 }; return r; }
static tool_result fail(const char *f, ...) {
    va_list a; va_start(a, f); char *s = NULL; if (vasprintf(&s, f, a) < 0) s = xstrdup("error"); va_end(a);
    tool_result r = { s, 1, 0 }; return r;
}

// ---------------------------------------------------------------- pictures
jv image_block(const char *media_type, const char *b64) {
    jv s = jobj(), b = jobj();
    jset(&s, "type", jstrv("base64")); jset(&s, "media_type", jstrv(media_type)); jset(&s, "data", jstrv(b64));
    jset(&b, "type", jstrv("image")); jset(&b, "source", s);
    return b;
}
// the bytes of a file that is not text: a picture (whatever ImageIO decodes) goes to the model as it is, the engine scales it
// shortcut: every request carries the pictures of the whole conversation (0.2 s each for a 9 MB one, 10 ms for a screenshot of a
// user interface); shrink them here if long sessions with many photos get slow
static tool_result read_image(const char *name, const char *t, size_t n, sb *disp) {
    int w, h, big = n > 50000000; uint8_t *rgb = big ? NULL : vision_decode(t, n, &w, &h);
    if (!rgb) return fail("%s is a binary file%s", name, big ? ", too large to be shown as a picture" : "");
    free(rgb);
    if (C.no_images) { tool_result r = fail("%s is a picture, and the model cannot see it: %s", name, C.no_images); sb_puts(disp, r.text); return r; }
    size_t cap = (n + 2) / 3 * 4 + 1; char *b = malloc(cap);
    if (!b || b64_ntop((const u_char *)t, n, b, cap) < 0) abort();
    const char *mt = *t == '\x89' ? "image/png" : *t == '\xff' ? "image/jpeg" : *t == 'G' ? "image/gif" : *t == 'R' ? "image/webp" : "application/octet-stream";
    tool_result r = ok(xasprintf("Picture, %d x %d pixels:", w, h));
    r.images = jarr(); jappend(&r.images, image_block(mt, b)); free(b);
    sb_printf(disp, "Read picture (%d x %d)", w, h);
    return r;
}

// a PDF: the text of its pages, and pictures of them (see pdf_blocks)
static tool_result read_pdf(const char *name, const char *t, size_t n, const char *pages, sb *disp) {
    int from = 1, to = 10, k = pages && *pages ? sscanf(pages, "%d-%d", &from, &to) : 2;
    if (k == 1) to = from;
    if (k < 1 || from < 1 || to < from) return fail("pages must be like \"3\" or \"1-5\", not \"%s\"", pages);
    if (to - from > 9) to = from + 9;
    sb js = {0}, o = {0};
    int N = pdf_blocks(t, n, from, to, !C.no_images, &js);
    jv *b = N >= from ? jparse_str(js.p) : NULL;
    free(js.p);
    if (!b) {
        tool_result r = N < 0 ? fail("%s is protected by a password", name) : N ? fail("%s has only %d pages", name, N) : fail("%s is a PDF file that cannot be read", name);
        sb_puts(disp, r.text); return r;
    }
    if (to > N) to = N;
    tool_result r = { .images = jarr() };
    for (int i = 0; i < b->n; i++) {
        const char *s = jgets(&b->a[i], "text");
        if (s) sb_puts(&o, s), sb_puts(&o, "\n"); else jappend(&r.images, jcopy(&b->a[i]));
    }
    jfree_p(b);
    truncate_middle(&o, 3 * MAX_RESULT);
    if (to - from + 1 < N) sb_printf(&o, "\n(These are pages %d-%d of %d. Read others with pages, at most 10 at a time.)", from, to, N);
    r.text = o.p;
    sb_printf(disp, "Read PDF (page%s %d-%d of %d%s)", to > from ? "s" : "", from, to, N, r.images.n ? ", with pictures" : "");
    return r;
}

// ---------------------------------------------------------------- Read, Write, Edit
static tool_result t_read(const jv *in, sb *disp) {
    const char *fp = jgets(in, "file_path");
    if (!fp) return fail("file_path is required");
    char *p = abs_path(fp);
    struct stat st;
    if (stat(p, &st)) { tool_result r = fail("File does not exist: %s", p); free(p); return r; }
    if (S_ISDIR(st.st_mode)) { tool_result r = fail("%s is a directory; use Bash ls or Glob to list it", p); free(p); return r; }
    if (!S_ISREG(st.st_mode)) { tool_result r = fail("%s is not a regular file", p); free(p); return r; }   // reading a pipe would wait for ever
    const char *x = strrchr(p, '.');
    if (st.st_size > 50000000 && (!x || strcasecmp(x, ".pdf"))) {
        tool_result r = fail("%s is too large (%lld MB). Look at parts of it with Bash: head, tail, sed -n, grep", p, (long long)st.st_size / 1000000); free(p); return r;
    }
    size_t n; char *t = read_file(p, &n);
    if (!t) { tool_result r = fail("Cannot read %s", p); free(p); return r; }
    if (n > 4 && !memcmp(t, "%PDF-", 5)) { tool_result r = read_pdf(p, t, n, jgets(in, "pages"), disp); free(t); free(p); return r; }
    if (memchr(t, 0, n < 8192 ? n : 8192)) { tool_result r = read_image(p, t, n, disp); free(t); free(p); return r; }
    int off = jgeti(in, "offset", 1), lim = jgeti(in, "limit", 2000);
    if (off < 1) off = 1;
    if (lim < 1) lim = 2000;
    sb o = {0}; int line = 1, shown = 0; char *s = t;
    for (; *s && shown < lim && o.n < MAX_READ; line++) {
        char *e = strchr(s, '\n'); size_t ln = e ? (size_t)(e - s) : strlen(s);
        if (line >= off) {
            sb_printf(&o, "%6d\t", line);
            if (ln > 2000) { sb_put(&o, s, 2000); sb_puts(&o, "… [line truncated]"); } else sb_put(&o, s, ln);
            sb_puts(&o, "\n"); shown++;
        }
        s = e ? e + 1 : s + ln;
    }
    if (o.n >= MAX_READ && *s) sb_printf(&o, "(Cut here: the text is long. Go on with offset %d.)\n", line);
    else if (!*s && s < t + n) sb_puts(&o, "(A zero byte follows: the rest of this file is not text and is not shown.)\n");
    if (!n) sb_puts(&o, "(the file is empty)");
    else if (!shown) sb_printf(&o, "(the file has fewer than %d lines)", off);
    sb_printf(disp, "Read %d lines", shown);
    seen_set(p);
    free(t); free(p);
    if (!o.p) sb_puts(&o, "");
    return ok(o.p);
}
// line: the file line of the first one (shown as "+   12 code"), 0 for none
static void preview(sb *disp, char sign, const char *s, int max_lines, int line) {
    int k = 0;
    for (; *s && k < max_lines; k++) {
        size_t n = strcspn(s, "\n");
        sb_put(disp, &sign, 1); if (line) sb_printf(disp, "%5d ", line + k); sb_put(disp, s, n); sb_puts(disp, "\n");
        s += n; if (*s) s++;
    }
}
static tool_result t_write(const jv *in, sb *disp) {
    const char *fp = jgets(in, "file_path"), *c = jgets(in, "content");
    if (!fp || !c) return fail("file_path and content are required");
    char *p = abs_path(fp);
    const char *why = stale(p);
    if (why) { free(p); return fail("%s", why); }
    struct stat st; int existed = !stat(p, &st);
    if (write_file(p, c, jget(in, "content")->len)) { tool_result r = fail("Cannot write %s: %s", p, strerror(errno)); free(p); return r; }
    seen_set(p);
    int lines = 0; for (const char *s = c; *s; s++) lines += *s == '\n';
    if (*c && c[strlen(c) - 1] != '\n') lines++;
    sb_printf(disp, "Wrote %d lines to %s\n", lines, rel(p));
    preview(disp, '+', c, 400, 1);
    tool_result r = ok(existed ? xasprintf("The file %s has been updated.", p) : xasprintf("File created successfully at: %s", p));
    free(p); return r;
}
static size_t count_occ(const char *h, const char *n) {
    size_t c = 0, l = strlen(n);
    for (const char *s = h; (s = strstr(s, n)); s += l) c++;
    return c;
}
static tool_result t_edit(const jv *in, sb *disp) {
    const char *fp = jgets(in, "file_path"), *os = jgets(in, "old_string"), *ns = jgets(in, "new_string");
    if (!fp || !os || !ns) return fail("file_path, old_string and new_string are required");
    char *p = abs_path(fp);
    struct stat st;
    if (!*os) {   // a new file
        if (!stat(p, &st)) { tool_result r = fail("Cannot create %s: it already exists; read it and give old_string", p); free(p); return r; }
        jv w = jobj(); jset(&w, "file_path", jstrv(p)); jset(&w, "content", jstrv(ns));
        tool_result r = t_write(&w, disp); jfree(&w); free(p); return r;
    }
    if (!strcmp(os, ns)) { free(p); return fail("old_string and new_string are the same: nothing to change"); }
    const char *why = stale(p);
    if (why) { free(p); return fail("%s", why); }
    size_t n; char *t = read_file(p, &n);
    if (!t) { tool_result r = fail("File does not exist: %s", p); free(p); return r; }
    if (memchr(t, 0, n)) { tool_result r = fail("%s has zero bytes in it: it is not a text file, and Edit would lose what follows them", p); free(t); free(p); return r; }
    size_t occ = count_occ(t, os);
    if (!occ) { free(t); free(p); return fail("String to replace not found in file. It must match exactly, including whitespace and indentation."); }
    int all = jgetb(in, "replace_all", 0);
    if (occ > 1 && !all) { free(t); free(p); return fail("Found %zu matches of the string to replace. Give more surrounding context to make it unique, or set replace_all to true.", occ); }
    sb o = {0}; size_t ol = strlen(os); const char *s = t, *first = strstr(t, os);
    size_t first_off = first - t;
    for (const char *m; (m = strstr(s, os)); s = m + ol) { sb_put(&o, s, m - s); sb_puts(&o, ns); if (!all) { s = m + ol; break; } }
    sb_puts(&o, s);
    if (write_file(p, o.p, o.n)) { free(o.p); free(t); tool_result r = fail("Cannot write %s: %s", p, strerror(errno)); free(p); return r; }
    seen_set(p);
    // the result: the edited region with line numbers
    int line = 1; for (size_t i = 0; i < first_off; i++) line += t[i] == '\n';
    sb_printf(disp, "Updated %s (%s%zu replacement%s)\n", rel(p), all ? "" : "", all ? occ : (size_t)1, (all ? occ : 1) > 1 ? "s" : "");
    preview(disp, '-', os, 200, line); preview(disp, '+', ns, 200, line);
    sb r = {0}; sb_printf(&r, "The file %s has been updated. Here is the edited part:\n", p);
    int from = line - 4 < 1 ? 1 : line - 4, nl_new = 0; for (const char *q = ns; *q; q++) nl_new += *q == '\n';
    int to = line + nl_new + 4, ln = 1;
    for (const char *q = o.p; *q && ln <= to; ln++) {
        size_t k = strcspn(q, "\n");
        if (ln >= from) { sb_printf(&r, "%6d\t", ln); sb_put(&r, q, k); sb_puts(&r, "\n"); }
        q += k; if (*q) q++;
    }
    free(o.p); free(t); free(p);
    return ok(r.p);
}

// (Edit then needs no Read.) The working directory confines the model, not the user, who may show a screenshot or a PDF from the
// desktop; text from outside stays out, as for Read
tool_result read_for_prompt(const char *path, sb *disp) {
    char *p = abs_path(path); const char *x = strrchr(p, '.');
    jv in = jobj(); jset(&in, "file_path", jstrv(p));
    tool_result r = t_read(&in, disp); jfree(&in);
    if (!r.is_error && !path_inside_workdirs(p)) {
        if (r.images.n || (x && !strcasecmp(x, ".pdf"))) path_show(p);
        else { free(r.text); disp->n = 0; r = fail("%s is outside the working directory", p); }
    }
    free(p); return r;
}
// the files under the working directory (rg: .gitignore applies), sorted; for @ completion
static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }
int project_files(char ***out) {
    *out = NULL;
    char *argv[] = { "rg", "--files", "--hidden", "--glob", "!.git", NULL };
    proc_res r; int n = 0, cap = 0;
    if (proc_run(argv, C.cwd, NULL, 5000, 0, 0, &r)) return 0;
    for (char *s = r.out.p; s && *s && n < 50000; ) {
        char *e = strchr(s, '\n'); size_t k = e ? (size_t)(e - s) : strlen(s);
        if (k) { if (n == cap) { cap = cap ? 2 * cap : 1024; *out = realloc(*out, cap * sizeof **out); } (*out)[n++] = strndup(s, k); }
        if (!e) break;
        s = e + 1;
    }
    proc_res_free(&r);
    if (n) qsort(*out, n, sizeof **out, cmp_str);
    return n;
}

// ---------------------------------------------------------------- Bash
static char *bash_cwd;
typedef struct { char id[16]; pid_t pid; char *file, *cmd; off_t off; int done, status; } bg_t;
static bg_t *BG; static int NBG;
static void bg_reap(bg_t *b) {
    int st;
    if (!b->done && waitpid(b->pid, &st, WNOHANG) == b->pid) { b->done = 1; b->status = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st); }
}
static tool_result t_bash(const jv *in, sb *disp) {
    const char *cmd = jgets(in, "command");
    if (!cmd || !*cmd) return fail("command is required");
    if (!bash_cwd) bash_cwd = xstrdup(C.cwd);
    if (jgetb(in, "run_in_background", 0)) {
        bg_t b = {0};
        snprintf(b.id, sizeof b.id, "bash_%d", NBG + 1);
        const char *tmp = getenv("TMPDIR"); if (!tmp) tmp = "/tmp";
        b.file = xasprintf("%s/metalmoe-agent-%d-%s.log", tmp, (int)getpid(), b.id);
        b.cmd = xstrdup(cmd);
        int fd = open(b.file, O_WRONLY | O_CREAT | O_TRUNC, 0600), nul = open("/dev/null", O_RDONLY);
        char *av[] = { "/usr/bin/sandbox-exec", "-p", sandbox_profile(), "/bin/bash", "-c", (char *)cmd, NULL };
        int e = fd < 0 || nul < 0 ? errno : proc_spawn(&b.pid, av, bash_cwd, NULL, nul, fd, fd, -1);
        close(fd); close(nul);
        if (e) { free(b.file); free(b.cmd); return fail("cannot start the command: %s", strerror(e)); }
        BG = realloc(BG, (NBG + 1) * sizeof *BG); BG[NBG++] = b;
        sb_printf(disp, "Running in the background (%s)", b.id);
        return ok(xasprintf("Command running in background with ID: %s. Read its output with BashOutput.", b.id));
    }
    int to = jgeti(in, "timeout", 120000);
    if (to <= 0) to = 120000;
    if (to > 600000) to = 600000;
    char *script = xasprintf("%s\n__mm_s=$?; pwd -P >&3; exit $__mm_s", cmd);
    char *argv[] = { "/usr/bin/sandbox-exec", "-p", sandbox_profile(), "/bin/bash", "-c", script, NULL };
    proc_res r;
    if (proc_run(argv, bash_cwd, NULL, to, 1, 1, &r)) { free(script); return fail("cannot start bash"); }
    free(script);
    if (r.status == 71 && r.out.p && strstr(r.out.p, "sandbox")) {   // fails closed: no sandbox, no command
        tool_result t = fail("The sandbox could not start, so the command did not run: %s", r.out.p); proc_res_free(&r); return t;
    }
    truncate_middle(&r.out, MAX_RESULT);
    sb o = {0};
    sb_put(&o, r.out.p, r.out.n);
    while (o.n && o.p[o.n - 1] == '\n') o.p[--o.n] = 0;
    tool_result res = {0};
    if (r.interrupted) { sb_puts(&o, o.n ? "\n" : ""); sb_puts(&o, "[Command interrupted by the user]"); res.stop = 1; res.is_error = 1; }
    else if (r.timed_out) { sb_printf(&o, "%sCommand timed out after %d ms", o.n ? "\n" : "", to); res.is_error = 1; }
    else if (r.status) { sb_printf(&o, "%sExit code %d", o.n ? "\n" : "", r.status); res.is_error = 1; }
    // the directory the command ended in, if still inside the project
    char *d = r.fd3.p; size_t dn = strcspn(d ? d : "", "\n");
    if (d && dn) {
        d[dn] = 0;
        if (path_inside_workdirs(d)) { free(bash_cwd); bash_cwd = xstrdup(d); }
        else { sb_printf(&o, "\nShell cwd was reset to %s", C.cwd); free(bash_cwd); bash_cwd = xstrdup(C.cwd); }
    }
    if (!o.n) sb_puts(&o, "(no output)");
    sb_put(disp, o.p, o.n);
    proc_res_free(&r);
    res.text = o.p;
    return res;
}
static bg_t *bg_find(const char *id) { for (int i = 0; id && i < NBG; i++) if (!strcmp(BG[i].id, id)) return &BG[i]; return NULL; }
static tool_result t_bash_output(const jv *in, sb *disp) {
    bg_t *b = bg_find(jgets(in, "bash_id"));
    if (!b) return fail("No background shell with that ID");
    bg_reap(b);
    FILE *f = fopen(b->file, "rb"); sb o = {0};
    if (f) {
        struct stat st; long long skip = fstat(fileno(f), &st) ? 0 : (long long)(st.st_size - b->off - (1 << 20));   // a chatty server: the last MB
        if (skip > 0) { sb_printf(&o, "[%lld bytes skipped]\n", skip); b->off += skip; }
        fseeko(f, b->off, SEEK_SET); char t[65536]; size_t k; while ((k = fread(t, 1, sizeof t, f)) > 0) sb_put(&o, t, k); b->off = ftello(f); fclose(f);
    }
    truncate_middle(&o, MAX_RESULT);
    char *r = b->done ? xasprintf("<status>completed, exit code %d</status>\n<output>\n%s</output>", b->status, o.p ? o.p : "")
                      : xasprintf("<status>running</status>\n<output>\n%s</output>", o.p ? o.p : "");
    sb_printf(disp, "%s · %zu new bytes", b->done ? "completed" : "running", o.n);
    free(o.p);
    return ok(r);
}
static tool_result t_kill(const jv *in, sb *disp) {
    bg_t *b = bg_find(jgets(in, "shell_id"));
    if (!b) return fail("No background shell with that ID");
    bg_reap(b);
    if (!b->done) { kill(-b->pid, SIGTERM); usleep(200000); bg_reap(b); if (!b->done) kill(-b->pid, SIGKILL); }
    sb_printf(disp, "Stopped %s", b->id);
    return ok(xasprintf("Shell %s stopped.", b->id));
}
void tools_cleanup(void) {   // also from a signal handler
    proc_kill_all();
    for (int i = 0; i < NBG; i++) { bg_reap(&BG[i]); if (!BG[i].done) kill(-BG[i].pid, SIGTERM); unlink(BG[i].file); }
}

// ---------------------------------------------------------------- Glob, Grep (ripgrep)
static tool_result run_rg(char **argv, sb *disp, int head, const char *what) {
    proc_res r;
    if (proc_run(argv, C.cwd, NULL, 60000, 0, 0, &r)) return fail("cannot run rg (install ripgrep)");
    if (r.status == 127) { proc_res_free(&r); return fail("rg not found: install ripgrep (brew install ripgrep)"); }
    if (r.status == 1 && !r.out.n) { proc_res_free(&r); sb_printf(disp, "No %s", what); return ok(xasprintf("No %s found", what)); }
    if (r.status > 1) { tool_result t = fail("%s", r.err.p); proc_res_free(&r); return t; }
    int lines = 0, cut = 0; size_t end = r.out.n;
    for (size_t i = 0; i < r.out.n; i++) if (r.out.p[i] == '\n' && ++lines == head) { end = i + 1; cut = i + 1 < r.out.n; break; }
    if (!cut) lines = 0; else lines = head;
    if (!cut) for (size_t i = 0; i < r.out.n; i++) lines += r.out.p[i] == '\n';
    sb o = {0}; sb_put(&o, r.out.p, end);
    truncate_middle(&o, MAX_RESULT);
    if (cut) sb_printf(&o, "(Results are truncated to the first %d lines. Use a more specific pattern or path.)\n", head);
    sb_printf(disp, "Found %d %s%s", lines, lines == 1 ? "line" : "lines", cut ? " (truncated)" : "");
    proc_res_free(&r);
    return ok(o.p);
}
static tool_result t_glob(const jv *in, sb *disp) {
    const char *pat = jgets(in, "pattern"), *path = jgets(in, "path");
    if (!pat) return fail("pattern is required");
    char *dir = abs_path(path ? path : ".");
    char *argv[] = { "rg", "--files", "--glob", (char *)pat, "--sortr=modified", dir, NULL };
    tool_result r = run_rg(argv, disp, 100, "files");
    if (!r.is_error) {
        int n = 0; for (const char *s = r.text; *s; s++) n += *s == '\n';
        disp->n = 0; sb_printf(disp, "Found %d file%s", n, n == 1 ? "" : "s");
    }
    free(dir); return r;
}
static tool_result t_grep(const jv *in, sb *disp) {
    const char *pat = jgets(in, "pattern"), *path = jgets(in, "path"), *glob = jgets(in, "glob"), *type = jgets(in, "type");
    const char *mode = jgets(in, "output_mode"); if (!mode) mode = "files_with_matches";
    if (!pat) return fail("pattern is required");
    char *dir = abs_path(path ? path : ".");
    char *argv[32]; int a = 0; char ctx[3][24];
    argv[a++] = "rg"; argv[a++] = "--color=never";
    if (!strcmp(mode, "files_with_matches")) { argv[a++] = "-l"; argv[a++] = "--sortr=modified"; }
    else if (!strcmp(mode, "count")) argv[a++] = "-c";
    else {
        if (jgetb(in, "-n", 1)) argv[a++] = "-n";
        const char *k[] = { "-A", "-B", "-C" };
        for (int i = 0; i < 3; i++) { int v = jgeti(in, k[i], -1); if (v >= 0) { snprintf(ctx[i], sizeof ctx[i], "%s%d", k[i], v); argv[a++] = ctx[i]; } }
    }
    if (jgetb(in, "-i", 0)) argv[a++] = "-i";
    if (jgetb(in, "multiline", 0)) { argv[a++] = "-U"; argv[a++] = "--multiline-dotall"; }
    if (glob) { argv[a++] = "--glob"; argv[a++] = (char *)glob; }
    if (type) { argv[a++] = "--type"; argv[a++] = (char *)type; }
    argv[a++] = "-e"; argv[a++] = (char *)pat; argv[a++] = dir; argv[a] = NULL;
    int head = jgeti(in, "head_limit", 0);
    tool_result r = run_rg(argv, disp, head > 0 ? head : 2000, "matches");
    free(dir); return r;
}

// ---------------------------------------------------------------- WebFetch
void html_text(const char *h, sb *o) {
    int skip = 0;   // inside script or style
    for (const char *s = h; *s; ) {
        if (*s == '<') {
            const char *e = strchr(s, '>'); if (!e) break;
            char tag[16] = {0}; int close = s[1] == '/'; size_t k = 0;
            for (const char *t = s + 1 + close; k < 15 && ((*t >= 'a' && *t <= 'z') || (*t >= 'A' && *t <= 'Z') || (*t >= '0' && *t <= '9')); t++) tag[k++] = *t | 32;
            if (!strcmp(tag, "script") || !strcmp(tag, "style") || !strcmp(tag, "noscript") || !strcmp(tag, "svg")) skip = !close;
            static const char *blk[] = { "p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article", "pre", "table", "ul", "ol", "header", "footer", "title", NULL };
            for (int i = 0; blk[i]; i++) if (!strcmp(tag, blk[i])) { sb_puts(o, "\n"); if (tag[0] == 'h' && tag[1] && !close) sb_puts(o, "# "); if (!strcmp(tag, "li") && !close) sb_puts(o, "- "); break; }
            s = e + 1; continue;
        }
        if (skip) { s++; continue; }
        if (*s == '&') {
            static const char *ent[][2] = { { "&amp;", "&" }, { "&lt;", "<" }, { "&gt;", ">" }, { "&quot;", "\"" }, { "&#39;", "'" }, { "&apos;", "'" }, { "&nbsp;", " " }, { NULL, NULL } };
            int done = 0;
            for (int i = 0; ent[i][0]; i++) { size_t l = strlen(ent[i][0]); if (!strncmp(s, ent[i][0], l)) { sb_puts(o, ent[i][1]); s += l; done = 1; break; } }
            if (done) continue;
            if (s[1] == '#') {
                char *e; long c = s[2] == 'x' || s[2] == 'X' ? strtol(s + 3, &e, 16) : strtol(s + 2, &e, 10);
                if (*e == ';' && c > 0 && c < 0x110000) { utf8(o, (unsigned)c); s = e + 1; continue; }
            }
        }
        // collapse runs of whitespace
        if (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') {
            int nl = 0; while (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n') nl |= *s++ == '\n';
            if (o->n && o->p[o->n - 1] != '\n' && o->p[o->n - 1] != ' ') sb_puts(o, nl ? "\n" : " ");
            continue;
        }
        sb_put(o, s++, 1);
    }
    if (!o->p) sb_puts(o, "");
}
static tool_result t_webfetch(const jv *in, sb *disp) {
    const char *u = jgets(in, "url"), *prompt = jgets(in, "prompt");
    if (!u) return fail("url is required");
    char *url = !strncmp(u, "http://", 7) ? xasprintf("https://%s", u + 7) : xstrdup(u);
    if (strncmp(url, "https://", 8)) { free(url); return fail("Only http and https URLs"); }
    sb body = {0}; char ct[128], err[256], *next = NULL;
    tui_busy("Fetching");
    int rc = http_get(url, &body, ct, sizeof ct, &next, err, sizeof err);
    for (int hop = 0; !rc && next; hop++) {   // a redirect to another host is a new request for the rules
        char why[256], *from = url_host(url), *to = url_host(next); jv nin = jobj(); jset(&nin, "url", jstrv(next));
        int perm = !strcmp(from, to) ? PERM_ALLOW : perm_check("WebFetch", &nin, why, sizeof why);
        jfree(&nin); free(from); free(to);
        if (perm != PERM_ALLOW || hop == 5) {
            tool_result r = perm == PERM_DENY ? fail("%s redirects to %s: %s", url, next, why) : hop == 5 ? fail("%s redirects too many times", u)
                                              : ok(xasprintf("%s redirects to %s\nTo read that page, call WebFetch with its URL.", url, next));
            sb_printf(disp, "Redirects to %s", next);
            free(body.p); free(url); free(next); return r;
        }
        free(url); url = next; body.n = 0;
        rc = http_get(url, &body, ct, sizeof ct, &next, err, sizeof err);
    }
    free(next);
    if (rc) { free(body.p); tool_result r = fail("Fetching %s failed: %s", url, err); free(url); return r; }
    if (!strncmp(ct, "image/", 6) && !strstr(ct, "svg")) { tool_result r = read_image(url, body.p, body.n, disp); free(body.p); free(url); return r; }
    sb text = {0};
    if (strstr(ct, "html")) html_text(body.p, &text); else sb_put(&text, body.p, body.n);
    sb_printf(disp, "Received %.1f KB (%s)\n", body.n / 1024.0, ct);
    free(body.p);
    truncate_middle(&text, 100000);
    char *res;
    if (prompt && *prompt) {
        tui_busy("Reading the page");
        char *q = xasprintf("Web page %s:\n<content>\n%s\n</content>\n\n%s\n\nAnswer from the page content only, concisely. Quote exact text where it matters.", url, text.p, prompt);
        res = side_query("You extract information from web pages.", q, 4096);
        free(q);
        if (!res) res = xasprintf("(the summary request failed; the page text follows)\n%s", text.p);
    } else res = xstrdup(text.p);
    free(text.p); free(url);
    sb_puts(disp, res);
    return ok(res);
}

// ---------------------------------------------------------------- TodoWrite, AskUserQuestion, ExitPlanMode
static tool_result t_todo(const jv *in, sb *disp) {
    jv *t = jget(in, "todos");
    if (!t || t->t != J_ARR) return fail("todos must be an array");
    for (int i = 0; i < t->n; i++) if (!jgets(&t->a[i], "content")) return fail("each todo needs content and status");
    jfree(&g_todos); g_todos = jcopy(t);
    tui_todos(&g_todos);
    int done = 0; for (int i = 0; i < t->n; i++) { const char *s = jgets(&t->a[i], "status"); done += s && !strcmp(s, "completed"); }
    sb_printf(disp, "%d/%d done", done, t->n);   // then the list, as tui shows E_TODO
    for (int i = 0; i < t->n; i++) {
        const char *s = jgets(&t->a[i], "status");
        sb_printf(disp, "\n%s %s", s && !strcmp(s, "completed") ? "☒" : s && !strcmp(s, "in_progress") ? "▶" : "☐", jgets(&t->a[i], "content"));
    }
    return ok(xstrdup("Todos have been updated. Keep using the todo list to track progress, and go on with the current task."));
}
static tool_result t_ask(const jv *in, sb *disp) {
    const char *q = jgets(in, "question"); jv *o = jget(in, "options");
    if (!q || !o || o->t != J_ARR) return fail("question and options are required");
    if (!tui_active) return fail("No user is available to answer (non-interactive run). Decide yourself and say what you chose.");
    const char *opts[16]; int n = 0;
    for (int i = 0; i < o->n && n < 15; i++) if (o->a[i].t == J_STR) opts[n++] = o->a[i].s;
    opts[n++] = "Type another answer";
    int c = tui_choose(q, NULL, opts, n, 1);
    if (c < 0) { tool_result r = fail("The user dismissed the question."); r.stop = 1; return r; }
    char *ans;
    if (c == n - 1) {
        tui_notice("Type your answer to: %s", q);
        ans = tui_input();
        if (!ans) ans = xstrdup("");
    } else ans = xstrdup(opts[c]);
    sb_printf(disp, "%s", ans);
    tool_result r = ok(xasprintf("The user answered: %s", ans)); free(ans); return r;
}
static tool_result t_exit_plan(const jv *in, sb *disp) {
    const char *plan = jgets(in, "plan");
    if (C.mode != MODE_PLAN) return ok(xstrdup("Not in plan mode: go ahead."));
    if (!tui_active) return fail("No user is available to approve the plan.");
    const char *opts[] = { "Yes, and run automatically", "Yes, and approve each edit", "No, keep planning" };
    int c = tui_choose("Ready to code? Here is the plan:", plan ? plan : "", opts, 3, 1);
    if (c == 0 || c == 1) {
        C.mode = c == 0 ? MODE_BYPASS : MODE_DEFAULT;
        sb_puts(disp, "Plan approved");
        return ok(xstrdup("The user approved the plan. Start implementing it now; keep the todo list up to date."));
    }
    sb_puts(disp, "Plan rejected");
    tool_result r = fail("The user rejected the plan and wants to keep planning. Wait for their feedback."); r.stop = 1; return r;
}

// ---------------------------------------------------------------- the permission dialog
static char *perm_body(const char *name, const jv *in) {
    sb b = {0};
    if (!strcmp(name, "Bash")) { const char *c = jgets(in, "command"), *d = jgets(in, "description"); sb_puts(&b, c ? c : ""); if (d) sb_printf(&b, "\n\n%s", d); }
    else if (!strcmp(name, "Edit")) { const char *o = jgets(in, "old_string"), *n = jgets(in, "new_string"); preview(&b, '-', o ? o : "", 60, 0); preview(&b, '+', n ? n : "", 60, 0); }
    else if (!strcmp(name, "Write")) { const char *c = jgets(in, "content"); preview(&b, '+', c ? c : "", 60, 0); }
    else if (!strcmp(name, "WebFetch")) { const char *u = jgets(in, "url"); sb_puts(&b, u ? u : ""); }
    else { char *d = jdump(in); sb_puts(&b, d); free(d); }
    if (!b.p) sb_puts(&b, "");
    return b.p;
}
// a rule that allows this kind of call from now on, and its label
static char *perm_rule(const char *name, const jv *in, char **label) {
    *label = NULL;
    if (!strcmp(name, "Bash")) {
        const char *c = jgets(in, "command"); if (!c) return NULL;
        if (!bash_simple(c)) { *label = xstrdup("Yes, and don't ask again for this exact command"); return xasprintf("Bash(%s)", c); }
        char w1[64] = {0}, w2[64] = {0}; int n = sscanf(c, "%63s %63s", w1, w2);
        char *pre = n == 2 && w2[0] != '-' && !strchr(w2, '/') && !strchr(w2, '.') ? xasprintf("%s %s", w1, w2) : xstrdup(w1);
        *label = xasprintf("Yes, and don't ask again for `%s` commands in %s", pre, C.cwd);
        char *r = xasprintf("Bash(%s:*)", pre); free(pre); return r;
    }
    if (!strcmp(name, "WebFetch")) {
        const char *u = jgets(in, "url"); if (!u) return NULL;
        char *host = url_host(u); if (!*host) { free(host); return NULL; }
        *label = xasprintf("Yes, and don't ask again for %s", host);
        char *r = xasprintf("WebFetch(domain:%s)", host); free(host); return r;
    }
    if (!strcmp(name, "Edit") || !strcmp(name, "Write")) { *label = xstrdup("Yes, and allow all edits this session"); return xstrdup("@acceptEdits"); }
    if (!strncmp(name, "mcp__", 5)) { *label = xasprintf("Yes, and don't ask again for %s", name); return xstrdup(name); }
    return NULL;
}
static int ask_user(const char *name, const jv *in, const char *display) {
    if (!tui_active) return 0;
    char *body = perm_body(name, in), *label, *rule = perm_rule(name, in, &label);
    const char *opts[3]; int n = 0;
    opts[n++] = "Yes";
    if (rule) opts[n++] = label;
    opts[n++] = "No, and tell the model what to do differently (esc)";
    char *title = xasprintf("Allow %s?", display);
    tui_redraw();
    int c = tui_choose(title, body, opts, n, 1);
    int yes = c == 0 || (rule && c == 1);
    if (rule && c == 1) {
        if (!strcmp(rule, "@acceptEdits")) C.mode = MODE_ACCEPT_EDITS;
        else perm_add_allow(rule);
    }
    free(title); free(body); free(label); free(rule);
    return yes;
}

// ---------------------------------------------------------------- one tool call
tool_result tool_run(conv *cv, const char *name, const jv *input, int depth) {
    (void)cv;
    sb title = {0}; tool_display(name, input, &title);
    int ent = tui_add(E_TOOL, depth, title.p);
    tui_redraw();
    tool_result r = {0};
    sb disp = {0};
    // PreToolUse hooks, then the rules
    jv hin = jobj(); jset(&hin, "tool_name", jstrv(name)); jset(&hin, "tool_input", jcopy(input));
    hook_out h = hooks_run("PreToolUse", name, &hin);
    jfree(&hin);
    char why[256];
    int perm = perm_check(name, input, why, sizeof why);
    if (h.decision && !strcmp(h.decision, "allow") && perm == PERM_ASK) perm = PERM_ALLOW;   // it answers for the user; a deny rule stands
    if (h.decision && !strcmp(h.decision, "ask") && perm == PERM_ALLOW) perm = PERM_ASK;
    if (h.block || (h.decision && !strcmp(h.decision, "deny"))) {
        r = fail("Blocked by a PreToolUse hook: %s", h.reason ? h.reason : "no reason given");
    } else if (perm == PERM_DENY) {
        r = fail("Permission denied: %s", why);
    } else if (perm == PERM_ASK && !ask_user(name, input, title.p)) {
        r = fail(tui_active ? "The user doesn't want to proceed with this tool use. The tool use was rejected. STOP what you are doing and wait for the user to tell you how to proceed."
                            : "This tool needs permission, and no user is available to give it (allow it in settings or use --permission-mode).");
        r.stop = tui_active;
    } else {
        tui_busy(!strcmp(name, "Bash") ? "Running" : !strcmp(name, "Task") ? "Working" : "Using tools");
        if (!strcmp(name, "Read")) r = t_read(input, &disp);
        else if (!strcmp(name, "Write")) r = t_write(input, &disp);
        else if (!strcmp(name, "Edit")) r = t_edit(input, &disp);
        else if (!strcmp(name, "Bash")) r = t_bash(input, &disp);
        else if (!strcmp(name, "BashOutput")) r = t_bash_output(input, &disp);
        else if (!strcmp(name, "KillShell")) r = t_kill(input, &disp);
        else if (!strcmp(name, "Glob")) r = t_glob(input, &disp);
        else if (!strcmp(name, "Grep")) r = t_grep(input, &disp);
        else if (!strcmp(name, "WebFetch")) r = t_webfetch(input, &disp);
        else if (!strcmp(name, "TodoWrite")) r = t_todo(input, &disp);
        else if (!strcmp(name, "AskUserQuestion")) r = t_ask(input, &disp);
        else if (!strcmp(name, "ExitPlanMode")) r = t_exit_plan(input, &disp);
        else if (!strcmp(name, "Task")) {
            if (depth) r = fail("Subagents cannot start subagents");
            else {
                int err = 0;
                char *t = subagent_run(jgets(input, "subagent_type"), jgets(input, "prompt") ? jgets(input, "prompt") : "", jgets(input, "description"), &err);
                r.text = t; r.is_error = err; r.stop = g_interrupt;
                sb_puts(&disp, t);
            }
        } else if (!strncmp(name, "mcp__", 5)) {
            sb o = {0}; r.images = jarr(); int rc = mcp_call(name, input, &o, &r.images);
            truncate_middle(&o, MAX_RESULT);
            r.text = o.p ? o.p : xstrdup(""); r.is_error = rc != 0;
            sb_puts(&disp, r.text);
            if (r.images.n) sb_printf(&disp, "%s[%d picture%s]", disp.n ? "\n" : "", r.images.n, r.images.n > 1 ? "s" : "");
        } else r = fail("No such tool: %s", name);
        if (g_interrupt && !r.stop) r.stop = 1;
    }
    hook_out_free(&h);
    if (!r.text) r.text = xstrdup("");
    // PostToolUse hooks
    if (!r.is_error || r.text) {
        jv pin = jobj(); jset(&pin, "tool_name", jstrv(name)); jset(&pin, "tool_input", jcopy(input)); jset(&pin, "tool_response", jstrv(r.text));
        hook_out ph = hooks_run("PostToolUse", name, &pin);
        jfree(&pin);
        if (ph.block && ph.reason) { char *t = xasprintf("%s\n\nPostToolUse hook feedback: %s", r.text, ph.reason); free(r.text); r.text = t; }
        if (ph.context) { char *t = xasprintf("%s\n\n%s", r.text, ph.context); free(r.text); r.text = t; }
        hook_out_free(&ph);
    }
    // the transcript
    if (r.is_error && !disp.n) tui_add(E_ERROR, depth, r.text);
    else if (disp.n || r.is_error) {
        int kind = (!strcmp(name, "Edit") || !strcmp(name, "Write")) && !r.is_error ? E_DIFF : r.is_error ? E_ERROR :
                   !strcmp(name, "TodoWrite") ? E_TODO : E_RESULT;
        tui_add(kind, depth, disp.p);
    }
    (void)ent;
    free(disp.p); free(title.p);
    tui_redraw();
    return r;
}
