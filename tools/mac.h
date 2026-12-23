// What only macOS's Objective-C frameworks give (mac.m): the pages of a PDF, for the server and the agent, and the clipboard's
// pictures, for the agent.
#pragma once
#include "json.h"

// Pages from..to (from 1; to 0: the last) of a PDF, as a JSON array of the Messages API's content blocks: the text of each, and,
// when see is set, a picture of each if they are at most 5, else of those without text (scans). Returns the number of pages of the
// document, 0 if it is no PDF that can be read, -1 if it needs a password.
int pdf_blocks(const void *data, size_t n, int from, int to, int see, sb *json);
// What the clipboard has to attach: the files copied in Finder, or else a picture, saved as a PNG file in dir (pictures saved
// there more than a week ago are removed). Absolute paths, one per line, malloc'd; NULL: neither. pasteboard NULL: the general one.
char *clipboard_files(const char *dir, const char *pasteboard);

// for the self-tests: a PDF of 7 pages at path, the word "w<page>" in the text of each but the last, which is only a red square;
// and on a private pasteboard the file, or a picture given as PNG and put there as TIFF, or (neither) nothing: it is given back
void pdf_sample(const char *path);
void clipboard_sample(const char *pasteboard, const char *file, const void *png, size_t n);
