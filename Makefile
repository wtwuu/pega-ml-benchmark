SHELL := /bin/bash
PY := .venv/bin/python
BASE_PY ?= $(shell command -v python3.11 2>/dev/null || echo /opt/homebrew/opt/python@3.11/bin/python3.11)
RUN ?=
NOTE ?=

.PHONY: help setup venv install download run-smoke run-main demo test test-int eval analyze report pdf log package clean

help:
	@echo "setup      create .venv with python3.11 and install pinned deps"
	@echo "download   prefetch MMLU + model weights"
	@echo "run-smoke  57-item stratified smoke run (local models)"
	@echo "run-main   285-item reported run (needs GEMINI_API_KEY for the optional row)"
	@echo "demo       offline, fixed 6-item live demo"
	@echo "test       unit + contract tests (offline, < 60 s)"
	@echo "test-int   integration: 5-10 real items, one local model"
	@echo "eval RUN=runs/<id>     recompute metrics from predictions"
	@echo "analyze RUN=runs/<id>  error analysis -> analysis/ (offline)"
	@echo "report RUN=runs/<id>   render report.html from that run"
	@echo "pdf RUN=runs/<id>      render report.pdf + slides.pdf"
	@echo "log        export AI collaboration evidence"
	@echo "package    bundle the reported run's artifacts + PDFs (RUN=runs/<id>)"

setup: venv install

venv:
	@test -d .venv || $(BASE_PY) -m venv .venv
	@$(PY) -V

install: venv
	$(PY) -m pip install --quiet -U pip
	$(PY) -m pip install --quiet -r requirements.txt
	@$(PY) -c "import torch;print('torch', torch.__version__, 'mps', torch.backends.mps.is_available())"

download:
	$(PY) -c "from datasets import load_dataset; \
	d=load_dataset('cais/mmlu','all',split='test',token=False); print('mmlu rows', len(d))"
	$(PY) scripts/prefetch_models.py

run-smoke:
	$(PY) -m pega_bench.cli run --config configs/smoke.yaml

run-main:
	$(PY) -m pega_bench.cli run --config configs/main.yaml

demo:
	$(PY) -m pega_bench.cli run --config configs/demo.yaml

test:
	$(PY) -m pytest -q -m "not integration"

test-int:
	$(PY) -m pytest -q -m integration

eval:
	@test -n "$(RUN)" || (echo "usage: make eval RUN=runs/<id>"; exit 2)
	$(PY) -m pega_bench.cli eval --run $(RUN)

analyze:
	@test -n "$(RUN)" || (echo "usage: make analyze RUN=runs/<id>"; exit 2)
	HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 $(PY) scripts/error_analysis.py --run $(RUN)

report:
	@test -n "$(RUN)" || (echo "usage: make report RUN=runs/<id>"; exit 2)
	$(PY) -m pega_bench.cli report --run $(RUN)

pdf:
	@test -n "$(RUN)" || (echo "usage: make pdf RUN=runs/<id>"; exit 2)
	$(PY) -m pega_bench.report.pdf --run $(RUN)

log:
	bash scripts/export_ai_log.sh

package:
	bash scripts/package_submission.sh $(RUN)

clean:
	rm -rf .pytest_cache runs cache report.html report.pdf slides.pdf submission
	find . -name __pycache__ -prune -exec rm -rf {} +
