PYTHON ?= python3
export PYTHONPATH := src

.PHONY: test demo analyze stress optimize simulate clean

test:
	$(PYTHON) -m unittest discover -s tests -v

demo:
	$(PYTHON) -m finance_risk_platform demo

analyze:
	$(PYTHON) -m finance_risk_platform analyze --format markdown

stress:
	$(PYTHON) -m finance_risk_platform stress

optimize:
	$(PYTHON) -m finance_risk_platform optimize --objective max_sharpe

simulate:
	$(PYTHON) -m finance_risk_platform simulate --years 1 --paths 2000

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
