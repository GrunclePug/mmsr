# Shortcuts for the commands in README.md:
#
#   make setup    install the build-time SDKs (once)
#   make run      build and start the host and the viewer
#   make live     the same, and reload the viewer when its code changes (needs
#                 cargo-recast)
#   make build    build without starting anything
#   make test, lint, fmt, fmt-check, ci, clean
#
# Set the variables below on the command line, as in
#   make run ARGS='--no-build -- --scenery sunset'
# or for good in local.mk, which Git ignores.

.DEFAULT_GOAL := build
-include local.mk

.PHONY: setup build run live test lint fmt fmt-check ci clean

# What runs the scripts: uv if it's installed, or else a Python 3.12 or newer.
PYTHON ?= $(if $(shell command -v uv 2>/dev/null),uv run --no-project,python3)
# Directories of local plugins to load besides the bundled ones.
PLUGINS ?=
# More options for scripts/launch_viewer.py. The viewer's own follow a "--".
ARGS ?=
# What `make ci` runs: names from scripts/check.py (all of them if empty), and a
# command to run it under, such as one that caps its memory.
CHECKS ?=
CI_WRAPPER ?=

LAUNCH = $(PYTHON) scripts/launch_viewer.py host $(foreach dir,$(PLUGINS),--path-plugin $(dir))

setup:
	$(PYTHON) scripts/setup_sdks.py --no-models

build:
	$(LAUNCH) --build-only

run:
	$(LAUNCH) $(ARGS)

live:
	$(LAUNCH) --recast $(ARGS)

test:
	$(PYTHON) scripts/check.py test

lint:
	$(PYTHON) scripts/check.py clippy

fmt:
	cargo fmt --all

fmt-check:
	$(PYTHON) scripts/check.py fmt

ci:
	$(CI_WRAPPER) $(PYTHON) scripts/check.py $(CHECKS)

clean:
	cargo clean
