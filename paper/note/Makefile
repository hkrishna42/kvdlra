# Build the Gate-1 negative-result note.
#   make         -> build main.pdf with latexmk if available, else print how to get it
#   make clean   -> remove latexmk aux files
#   make pending -> list every source comment still waiting on a make target
#
# Guarded: `make` is a no-op (with a message) when latexmk is not installed, so
# checking out the repo on a box without a TeX distribution does not error.
# main.tex reads ../refs.bib and note.bib; run from this directory.

MAIN := main

.PHONY: all clean pending
all:
	@command -v latexmk >/dev/null 2>&1 && { \
	  echo "latexmk found -> building $(MAIN).pdf"; \
	  latexmk -pdf -bibtex -interaction=nonstopmode $(MAIN).tex; \
	} || { \
	  echo "latexmk not installed; skipping build (no-op)."; \
	  echo "Install a TeX distribution (e.g. MacTeX / TeX Live) then: make"; \
	}

clean:
	@command -v latexmk >/dev/null 2>&1 && latexmk -C $(MAIN).tex || \
	  rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	        $(MAIN).fdb_latexmk $(MAIN).fls $(MAIN).pdf

pending:
	@grep -n 'pending make' $(MAIN).tex || echo "no pending source left"
