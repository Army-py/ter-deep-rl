# Makefile for the TER reward-design experiments.
# All commands run inside the uv-managed environment.

CONFIGS_DIR := experiments/configs
RESULTS_DIR := results

.DEFAULT_GOAL := help

.PHONY: help sync test baseline sparse shaping safety misspecified \
        run all tensorboard clean clean-results

help: ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

sync: ## Install/update the environment from pyproject (uv sync)
	uv sync

test: ## Run the test suite
	uv run pytest -q

baseline: ## Train + evaluate the baseline variant
	uv run python scripts/run_experiment.py $(CONFIGS_DIR)/baseline.yaml

sparse: ## Train + evaluate the sparse-reward variant
	uv run python scripts/run_experiment.py $(CONFIGS_DIR)/sparse.yaml

shaping: ## Train + evaluate the potential-shaping variant
	uv run python scripts/run_experiment.py $(CONFIGS_DIR)/shaping.yaml

safety: ## Train + evaluate the safety-penalty variant
	uv run python scripts/run_experiment.py $(CONFIGS_DIR)/safety.yaml

misspecified: ## Train + evaluate the misspecified-reward variant
	uv run python scripts/run_experiment.py $(CONFIGS_DIR)/misspecified.yaml

cartpole: ## Train + evaluate the misspecified-reward variant
	uv run python scripts/run_experiment.py $(CONFIGS_DIR)/cartpole.yaml

# Usage: make run CONFIG=experiments/configs/baseline.yaml
run: ## Train + evaluate one variant (CONFIG=path/to/config.yaml)
	@test -n "$(CONFIG)" || { echo "Usage: make run CONFIG=$(CONFIGS_DIR)/<variant>.yaml"; exit 1; }
	uv run python scripts/run_experiment.py $(CONFIG)

all: ## Train + evaluate all five variants sequentially
	uv run python scripts/run_all.py

tensorboard: ## Launch TensorBoard on the results directory
	uv run tensorboard --logdir $(RESULTS_DIR)

clean: ## Remove Python caches and build artifacts
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type d -name '*.egg-info' -prune -exec rm -rf {} +
	rm -rf .pytest_cache build dist

clean-results: ## Delete all experiment outputs (models, logs, metrics)
	find $(RESULTS_DIR) -mindepth 1 ! -name .gitkeep -exec rm -rf {} +
