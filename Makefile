.PHONY: reproduce test lint full docs paper
reproduce:        ## recompute every number, table and the figure from committed per-item scores
	mpc reproduce
test:
	pytest
lint:
	ruff check src tests && mypy src
full:             ## the whole pipeline from downloads (several hours on 4 cores, not timed end to end); see README
	bash scripts/run_all.sh
docs:             ## fill README.md, GUIDE_FR.md and the paper's numbers from results/
	python scripts/render_docs.py
paper: docs       ## needs a LaTeX engine (tectonic or pdflatex)
	cd paper && (tectonic main.tex || pdflatex main.tex)
