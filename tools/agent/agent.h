// metalmoe_agent: a coding agent in the terminal on the Anthropic Messages API (metalmoe_server by default).
// Files: main.c (startup, conversation loop, slash commands, subagents), api.c (HTTP + SSE), tui.c (full-screen
// terminal), jsonui.c (--json: another program instead of the terminal), tools.c (built-in tools), config.c (settings,
// permissions, hooks, sessions, memory files, commands),
// mcp.c (MCP clients, stdio and HTTP).
#pragma once
#include "json.h"
#include <stdint.h>
#include <sys/types.h>

// ---------- JSON values built in code (json.h only parses and writes) ----------
jv jstrv(const char *s);
jv jstrn(const char *s, size_t n);
jv jnumv(double x);
jv jboolv(int b);
jv jobj(void);
jv jarr(void);
jv jcopy(const jv *v);
void jset(jv *o, const char *key, jv val);    // replaces an existing key
void jappend(jv *a, jv val);
void jdel(jv *o, const char *key);
int jgeti(const jv *o, const char *key, int def);
int jgetb(const jv *o, const char *key, int def);
jv *jparse_str(const char *s);                // NULL if invalid; free with jfree_p
void jfree_p(jv *v);
char *jdump(const jv *v);                     // malloc'd
char *read_file(const char *path, size_t *n); // malloc'd, NUL-terminated; NULL on error
int write_file(const char *path, const char *s, size_t n);   // creates parent directories; all or nothing
int mkdirs(const char *dir);
char *xstrdup(const char *s);
char *xasprintf(const char *f, ...);
void truncate_middle(sb *s, size_t max);

// ---------- processes ----------
// argv run in cwd (stdin: stdin_data or /dev/null), in its own process group; output kept up to 8 MB each.
// fd3: also collects what the child writes to file descriptor 3 (the Bash tool's final directory).
// timeout_ms 0: none. Esc (g_interrupt) kills it while the UI pumps.
typedef struct { int status, timed_out, interrupted; sb out, err, fd3; } proc_res;
// argv in a process group of its own, its files in, out, err and f3 (-1: none), its environment env (NULL: this one's); 0 or an errno
int proc_spawn(pid_t *pid, char *const argv[], const char *cwd, char *const env[], int in, int out, int err, int f3);
int proc_run(char *const argv[], const char *cwd, const char *stdin_data, int timeout_ms, int merge_err, int want_fd3, proc_res *r);
void proc_res_free(proc_res *r);
void proc_kill_all(void);   // the commands proc_run waits for (this process ends)

// ---------- configuration ----------
enum { MODE_DEFAULT, MODE_ACCEPT_EDITS, MODE_PLAN, MODE_BYPASS, NMODES };
typedef struct {
    char *base_url, *key, *model, *cwd, *home_dir;   // home_dir: ~/.metalmoe
    int ctx, max_out, timeout_ms, mode, print_mode, local, json;   // local: the engine runs in this process; json: --json
    jv settings;          // merged: permissions {allow, deny, ask}, hooks, env, mcpServers
    char *memory;         // CLAUDE.md files, joined with their paths
    char *warn;           // settings files that could not be read
    const char *no_images;   // why the model cannot see pictures; NULL: it can (or, with --url, the server says)
    char session_id[40];
} config;
extern config C;

void config_load(void);
const char *mode_name(int m);
int mode_from_name(const char *s);
// rule: "Tool" or "Tool(specifier)"; adds to the session and to .metalmoe/settings.local.json
void perm_add_allow(const char *rule);
void local_settings_add(const char *section, const char *key, const char *value);
enum { PERM_ALLOW, PERM_ASK, PERM_DENY };
int perm_check(const char *tool, const jv *input, char *why, size_t nwhy);   // rules and mode, before hooks
int bash_simple(const char *cmd);            // one command, which writes no file by itself: a rule for its first words covers it
int path_inside_workdirs(const char *abs);   // inside C.cwd, symlinks resolved
void path_show(const char *abs);             // from now on the model may Read this file outside C.cwd
char *sandbox_profile(void);                 // sandbox-exec profile for the Bash tool
char *abs_path(const char *p);   // relative to C.cwd, normalized (no symlink resolution), malloc'd

// hooks: event, the input object (session_id, cwd, hook_event_name added); returns the combined result
typedef struct { int block; char *reason; char *context; char *decision; int stop; } hook_out;   // decision: allow/deny/ask
hook_out hooks_run(const char *event, const char *matcher_subject, jv *input);
void hook_out_free(hook_out *h);

// sessions: ~/.metalmoe/sessions/<cwd>/<id>.json
void session_save(const jv *msgs, const jv *todos);
int session_load(const char *id, jv *msgs, jv *todos);   // id NULL: the latest for this directory
typedef struct { char id[40]; char title[120]; double mtime; int nmsg; } session_info;
int session_list(session_info **out);

// custom slash commands and agents: .metalmoe/commands/*.md, ~/.metalmoe/commands/*.md (same for agents/)
typedef struct { char *name, *description, *body, *tools; } md_def;
int md_defs(const char *sub, md_def **out);   // "commands" or "agents"
void md_defs_free(md_def *d, int n);

// ---------- API ----------
typedef struct {
    void (*on_text)(void *u, int index, int thinking, const char *s, size_t n);
    void (*on_block)(void *u, int index, const jv *block);   // a finished tool_use, server_tool_use or result block
    void *u;
} api_cb;
typedef struct { jv content; char stop[32]; int in_tok, cache_tok, out_tok; char err[1024]; } api_resp;
enum { API_OK = 0, API_ERR = -1, API_INTERRUPTED = -2 };
// system: string; msgs: array; tools: array or NULL; thinking_off: send thinking disabled; cb NULL: not streamed
int api_messages(const char *system, const jv *msgs, const jv *tools, int max_tokens, int thinking_off, api_cb *cb, api_resp *r);
void api_resp_free(api_resp *r);
// WebFetch; next: where the page redirects to (malloc'd, else NULL), not followed here
int http_get(const char *url, sb *body, char *ctype, size_t nctype, char **next, char *err, size_t nerr);
char *url_host(const char *url);       // malloc'd, lower case, "" if the URL has none
extern volatile int g_interrupt;
// the engine in this process (unless --url): metalmoe_server built with METALMOE_EMBED, see engine.c
void metalmoe_engine_request(int fd, const char *body, size_t n);
int engine_start(const char *model);   // qwen, inkling, qwen-ablated, inkling-ablated, glimmer, mistral or a .gguf; loads on a thread
int engine_wait(void);                 // 1 ready, -1 failed, 0 interrupted (--json only); shows a spinner while loading
const char *engine_error(void);
extern FILE *g_errf;                   // the terminal's stderr (fd 2 goes to the engine log)   // set by Esc: the request or tool in progress stops

// ---------- terminal UI ----------
enum { E_USER, E_TEXT, E_THINK, E_TOOL, E_RESULT, E_INFO, E_ERROR, E_DIFF, E_WARN, E_TODO };   // E_TODO: a TodoWrite list
int tui_start(void);       // 0: full screen; -1: not a terminal
void tui_stop(void);
int tui_add(int kind, int depth, const char *s);          // a log entry; returns its index
void tui_append(int idx, const char *s, size_t n);         // streamed text
void tui_set(int idx, const char *s);
void tui_tool(int idx, const char *name, const jv *input);   // the call behind an E_TOOL entry, for --json
void tui_busy(const char *what);   // NULL: idle; else a spinner with this label
void tui_tokens(int ctx_used, int out_tok);
void tui_todos(const jv *todos);
void tui_redraw(void);
void tui_pump(void);       // while busy: read keys (Esc interrupts, typing goes to the input), animate
char *tui_input(void);     // blocks for a submitted line; NULL: exit (Ctrl-D, double Ctrl-C)
// a modal choice; returns the option index, -1 on Esc. asked: by the model, when the user may be typing something else
int tui_choose(const char *title, const char *body, const char **opts, int nopts, int asked);
void tui_notice(const char *fmt, ...);   // an E_INFO entry
void tui_set_commands(const char **names, const char **descs, int n);   // slash-command completion
void tui_clear(void);                    // empties the log
void tui_set_input(const char *s);       // the editor's text (rewind puts the chosen prompt back)
void tui_stats(double tok_s, double turn_s, const char *branch);   // status line: <0 or NULL keeps the value
void tui_stream_tick(void);
char *tui_take_queued(void);             // messages typed while busy, joined; NULL if none              // one streamed chunk: the spinner counts them as tokens
extern int tui_active;
extern int tui_mode_changed;   // Shift+Tab cycled C.mode
extern int tui_rewind;         // Esc Esc on an empty input: tui_input returned "" to ask for the rewind dialog
// --json (jsonui.c): another program is the screen; with C.json the functions above hand over to these
void json_start(void);
int json_add(int kind, int depth, const char *s);
void json_append(int i, const char *s, size_t n);
void json_set(int i, const char *s);
void json_tool(int i, const char *name, const jv *input);
void json_busy(const char *what);
void json_tokens(int used, int out);
void json_todos(const jv *t);
void json_pump(void);
char *json_input(void);
int json_choose(const char *title, const char *body, const char **opts, int n, int asked);
void json_set_commands(const char **names, const char **descs, int n);
void json_clear(void);
void json_set_input(const char *s);
void json_stats(double tps, double turn, const char *branch);
char *json_take_queued(void);
void json_bye(void);           // the last event

// ---------- tools ----------
typedef struct conv conv;
// stop: the user rejected, end the turn; images: image blocks for the model, after the text
typedef struct { char *text; int is_error; int stop; jv images; } tool_result;
void tools_init(void);
jv tools_schema(int subagent, const char *only);   // only: comma list of names (agent definitions), or NULL
tool_result tool_run(conv *cv, const char *name, const jv *input, int depth);
void tool_display(const char *name, const jv *input, sb *out);   // "Bash(ls -la)"
void tools_cleanup(void);   // kill background shells
// a file the user names in a prompt, as Read gives it: any picture or PDF, or a text file inside the working directory; disp: for the transcript
tool_result read_for_prompt(const char *path, sb *disp);
jv image_block(const char *media_type, const char *b64);
int project_files(char ***out);            // files under the working directory (rg --files), sorted
extern jv g_todos;

// ---------- MCP ----------
void mcp_start(void);
void mcp_stop(void);
void mcp_tools(jv *tools);   // appends mcp__server__tool schemas
int mcp_call(const char *name, const jv *args, sb *out, jv *images);   // name: mcp__server__tool; 0 ok, 1 tool error, -1 failed
void mcp_status(sb *out);

// ---------- conversation ----------
struct conv {
    jv msgs;
    char *system;
    jv tools;
    int depth;          // 0 main, 1 subagent
    int ctx_used, out_tok;
};
int conv_run(conv *cv);   // the agent loop until the model stops; 0 ok, -1 error, -2 interrupted
int is_command(const char *line);
char *subagent_run(const char *type, const char *prompt, const char *desc, int *is_error);
char *side_query(const char *system, const char *prompt, int max_tokens);   // one non-streamed answer, no tools
