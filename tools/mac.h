// What only macOS's Objective-C frameworks give (mac.m): the pages of a PDF, for the server and the agent.
#pragma once
#include "json.h"

// Pages from..to (from 1; to 0: the last) of a PDF, as a JSON array of the Messages API's content blocks: the text of each, and,
// when see is set, a picture of each if they are at most 5, else of those without text (scans). Returns the number of pages of the
// document, 0 if it is no PDF that can be read, -1 if it needs a password.
int pdf_blocks(const void *data, size_t n, int from, int to, int see, sb *json);
// for the self-test: a PDF of 7 pages at path, the word "w<page>" in the text of each but the last, which is only a red square
void pdf_sample(const char *path);
