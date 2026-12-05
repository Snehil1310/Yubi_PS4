PYTHON ?= python

.PHONY: build test run bench docker-build docker-run clean

build:
	$(PYTHON) -m compileall -q src tests

test:
	$(PYTHON) -m pytest -q -p no:cacheprovider

run: build test
	$(PYTHON) -m src.cli run --count 10000 --seed 42 --report report.html

bench: build
	$(PYTHON) -m src.bench

docker-build:
	docker build -t voice-agent-audit:latest .

docker-run: docker-build
	docker run --rm --network none -v "$(CURDIR):/out" voice-agent-audit:latest \
		sh -c "pytest -q && python -m src.cli run --count 10000 --seed 42 --report /out/report.html"

clean:
	rm -f report.html
