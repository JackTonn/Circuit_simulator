VENV = .venv
PYTHON = python3
PIP = $(VENV)/bin/pip

.PHONY: setup clean

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install numpy
	$(pip) install scipy
	$(pip) install PySide6
	$(pip) install matplotlib

clean:
	rm -rf $(VENV)
