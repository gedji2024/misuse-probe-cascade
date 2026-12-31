.PHONY: reproduce test lint full
reproduce:        ## recompute every number, table and the figure from committed per-item scores
	mpc reproduce
test:
	pytest
lint:
	ruff check src tests && mypy src
full:             ## the whole pipeline from downloads (about 12 CPU-hours on 4 cores); see README
	bash scripts/run_all.sh
