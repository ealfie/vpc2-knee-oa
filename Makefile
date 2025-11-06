.PHONY: download image_stats deps help

PYTHON := uv run python3

DATASET_DSTDIR := ./datasets/knee-oa-5classes
IMAGE_STATS_TSV := ./outputs/image_stats.tsv

deps:
	uv sync

download:
	uv sync
	$(eval DOWNLOAD_PATH := $(shell uv run scripts/download_dataset.py))
	ln -s -f $(DOWNLOAD_PATH) $(DATASET_DSTDIR)


outputs/image_stats.tsv: $(DATASET_DSTDIR)
	uv sync
	mkdir -p $(dir $@)
	uv run scripts/collect_image_stats.py -o $@ $(DATASET_DSTDIR)

image_stats: $(IMAGE_STATS_TSV)

summarize_dataset: $(IMAGE_STATS_TSV)
	uv sync
	uv run scripts/summarize_dataset.py -i $< -o outputs/summary_report


train_eval_timm: $(DATASET_DSTDIR)
	uv sync
	bash tran_eval_timm.sh


train_eval_yolos: $(DATASET_DSTDIR)
	uv sync
	bash train_eval_yolos.sh

init_wandb:
	uv run wandb login --relogin

help:
	@echo "Available make targets:"
	@echo "  deps      - Install project dependencies"
	@echo "  download  - Download the Knee Osteoarthritis Dataset with Severity"
	@echo "  image_stats - Compute image statistics and save to outputs/image_stats.tsv"
	@echo "  summarize_dataset - Generate summary report from image statistics"
	@echo "  train_eval_timm - Train and evaluate model using timm-based architecture"
	@echo "  train_eval_yolos - Train and evaluate model using YOLOS architecture"
	@echo "  help      - Show this help message"
