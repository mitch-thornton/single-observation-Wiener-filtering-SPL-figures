/*
 * csv_io.c
 *
 * Small CSV reader and writer for double-precision matrices. Handles header
 * rows and rejects malformed input. Matches the format produced by
 * python/make_data.py.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ad_wiener.h"

#define MAX_LINE_LEN  (1 << 16)
#define MAX_COLS      4096

static int count_fields(const char *line) {
    int n = 1;
    for (const char *p = line; *p; p++) {
        if (*p == ',') n++;
    }
    return n;
}

int ad_read_csv(const char *path, int has_header,
                int *n_rows, int *n_cols, double **out_data) {
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "ad_read_csv: cannot open %s\n", path);
        return -1;
    }
    char *line = (char *)malloc(MAX_LINE_LEN);
    if (!line) { fclose(f); return -2; }

    int ncols = -1;
    int nrows = 0;
    int header_consumed = 0;
    /* Pre-pass: count rows and detect column count. */
    while (fgets(line, MAX_LINE_LEN, f)) {
        if (!header_consumed && has_header) {
            header_consumed = 1;
            continue;
        }
        /* Strip trailing newline. */
        size_t len = strlen(line);
        while (len && (line[len-1] == '\n' || line[len-1] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0) continue;
        int nf = count_fields(line);
        if (ncols < 0) ncols = nf;
        else if (nf != ncols) {
            fprintf(stderr, "ad_read_csv: row %d has %d fields, expected %d\n",
                    nrows, nf, ncols);
            free(line); fclose(f); return -3;
        }
        nrows++;
    }
    if (ncols < 0 || nrows == 0) {
        fprintf(stderr, "ad_read_csv: empty data in %s\n", path);
        free(line); fclose(f); return -4;
    }

    rewind(f);
    if (has_header) {
        if (fgets(line, MAX_LINE_LEN, f) == NULL) { /* discard */ }
    }

    double *data = (double *)malloc((size_t)nrows * (size_t)ncols
                                      * sizeof(double));
    if (!data) { free(line); fclose(f); return -5; }

    int row = 0;
    while (fgets(line, MAX_LINE_LEN, f)) {
        size_t len = strlen(line);
        while (len && (line[len-1] == '\n' || line[len-1] == '\r')) {
            line[--len] = '\0';
        }
        if (len == 0) continue;
        char *p = line;
        for (int c = 0; c < ncols; c++) {
            char *end;
            double v = strtod(p, &end);
            if (end == p) {
                /* Couldn't parse: store NaN and warn. Skipping is cleaner if
                 * the column is a string label, but we still need to scan
                 * past it. */
                v = 0.0 / 0.0;
                /* advance past the field manually */
                while (*end && *end != ',') end++;
            }
            data[(size_t)row * (size_t)ncols + (size_t)c] = v;
            p = (*end == ',') ? end + 1 : end;
        }
        row++;
    }

    *n_rows = nrows;
    *n_cols = ncols;
    *out_data = data;
    free(line);
    fclose(f);
    return 0;
}

int ad_write_csv(const char *path, const char *header,
                 int n_rows, int n_cols, const double *data) {
    FILE *f = fopen(path, "w");
    if (!f) {
        fprintf(stderr, "ad_write_csv: cannot open %s for writing\n", path);
        return -1;
    }
    if (header) fprintf(f, "%s\n", header);
    for (int r = 0; r < n_rows; r++) {
        for (int c = 0; c < n_cols; c++) {
            fprintf(f, "%.12e", data[(size_t)r * (size_t)n_cols + (size_t)c]);
            if (c + 1 < n_cols) fputc(',', f);
        }
        fputc('\n', f);
    }
    fclose(f);
    return 0;
}
