# Makefile for the C reference implementation of the AD-cyclic estimator
#
# Dependencies: FFTW3 (libfftw3-dev) and LAPACKE (liblapacke-dev) on Linux,
# or `brew install fftw lapack` on macOS. Both are detected via pkg-config
# when available; manual flags can be provided through CFLAGS_EXTRA and
# LDFLAGS_EXTRA on the make command line.
#
# Targets:
#   make            build the ad_wiener executable
#   make test       build and run the cross-language consistency test
#   make fig2       build and run the fig2 reproduction demo
#   make clean      remove all build artifacts

CC      ?= cc
CFLAGS  ?= -Wall -Wextra -O2 -std=c99
INCLUDE  = -Iinclude

# Try pkg-config first; fall back to standard library names.
FFTW_CFLAGS  := $(shell pkg-config --cflags fftw3 2>/dev/null)
FFTW_LIBS    := $(shell pkg-config --libs   fftw3 2>/dev/null || echo -lfftw3)
LAPACK_CFLAGS:= $(shell pkg-config --cflags lapacke 2>/dev/null)
LAPACK_LIBS  := $(shell pkg-config --libs   lapacke 2>/dev/null || echo -llapacke -llapack -lblas)
MATH_LIBS    := -lm

CFLAGS_ALL = $(CFLAGS) $(INCLUDE) $(FFTW_CFLAGS) $(LAPACK_CFLAGS) $(CFLAGS_EXTRA)
LDFLAGS_ALL = $(LDFLAGS) $(FFTW_LIBS) $(LAPACK_LIBS) $(MATH_LIBS) $(LDFLAGS_EXTRA)

SRC  = src/covariance.c src/group_avg.c src/baseline_regularization.c \
       src/wiener.c src/csv_io.c src/main.c
OBJ  = $(SRC:.c=.o)
BIN  = ad_wiener

all: $(BIN)

$(BIN): $(OBJ)
	$(CC) $(OBJ) -o $@ $(LDFLAGS_ALL)

%.o: %.c include/ad_wiener.h
	$(CC) $(CFLAGS_ALL) -c $< -o $@

test: $(BIN)
	./$(BIN) test

# Build and run the corner-case smoke test (separate executable that links
# against everything but main.o)
SMOKE_OBJ = src/covariance.o src/group_avg.o src/baseline_regularization.o \
            src/wiener.o src/csv_io.o
test_smoke: tests/test_smoke
	./tests/test_smoke

tests/test_smoke: tests/test_smoke.c $(SMOKE_OBJ) include/ad_wiener.h
	$(CC) $(CFLAGS_ALL) tests/test_smoke.c $(SMOKE_OBJ) -o $@ $(LDFLAGS_ALL)

fig2: $(BIN)
	./$(BIN) fig2

clean:
	rm -f $(OBJ) $(BIN) tests/test_smoke fig2_c_output.csv

.PHONY: all test test_smoke fig2 clean
