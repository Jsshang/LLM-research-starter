PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python
# Optional CA bundle, e.g. make setup PIP_CERT=/etc/ssl/cert.pem
PIP_CERT ?=
PIP_CERT_ARG := $(if $(PIP_CERT),--cert $(PIP_CERT),)

.PHONY: setup test smoke
setup:
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install $(PIP_CERT_ARG) -r requirements.txt
	$(PY) -m pytest

test:
	$(PY) -m pytest -v

smoke:
	$(PY) -m src.smoke
