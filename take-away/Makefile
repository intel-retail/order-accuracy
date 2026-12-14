# Copyright © 2025 Intel Corporation. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Take-Away Order Accuracy - Makefile
# =============================================================================

.PHONY: help build up down logs restart status clean benchmark benchmark-quick benchmark-results \
		logs-vlm logs-gradio logs-frame-selector shell test-api ps exec dev-build replay \
		check-env check-device show-config init-env benchmark-oa benchmark-stream-density \
		benchmark-oa-metrics benchmark-oa-results benchmark-oa-help \
		update-submodules fetch-benchmark build-benchmark \
		consolidate-metrics plot-metrics clean-images clean-containers clean-all \
		clean-metrics clean-results clean-minio setup-dirs

# =============================================================================
# Load Environment Variables from .env file
# =============================================================================
# Shell-provided GPU group IDs must win over values saved in .env
ifeq ($(origin RENDER_GID),environment)
_ENV_RENDER_GID := $(RENDER_GID)
endif
ifeq ($(origin VIDEO_GID),environment)
_ENV_VIDEO_GID := $(VIDEO_GID)
endif

-include .env
export
ifdef _ENV_RENDER_GID
RENDER_GID := $(_ENV_RENDER_GID)
endif
ifdef _ENV_VIDEO_GID
VIDEO_GID := $(_ENV_VIDEO_GID)
endif

# GID entries auto-written by sync-gpu-gids carry a marker comment and are refreshed from the host
# (not trusted from .env), so a checkout moved to another host never keeps stale IDs.
_gid_managed = $(shell grep -B1 '^$(1)=' .env 2>/dev/null | grep -c 'make sync-gpu-gids')
ifneq ($(call _gid_managed,RENDER_GID),0)
ifndef _ENV_RENDER_GID
RENDER_GID := $(shell getent group render | cut -d: -f3)
endif
endif
ifneq ($(call _gid_managed,VIDEO_GID),0)
ifndef _ENV_VIDEO_GID
VIDEO_GID := $(shell getent group video | cut -d: -f3)
endif
endif

# Render group ID differs per host; detect it so GPU access works in containers
RENDER_GID ?= $(shell getent group render | cut -d: -f3)
VIDEO_GID ?= $(shell getent group video | cut -d: -f3)

# =============================================================================
# Configuration Variables (with defaults)
# =============================================================================

# Service mode
SERVICE_MODE ?= single
WORKERS ?= 0
SCALING_MODE ?= fixed

# VLM Backend
VLM_BACKEND ?= ovms
OVMS_ENDPOINT ?= http://ovms-vlm:8000
OVMS_MODEL_NAME ?= openbmb/MiniCPM-V-4_5-int4
OPENVINO_DEVICE ?= $(TARGET_DEVICE)
# OVMS image per target device (override OVMS_IMAGE or OVMS_IMAGE_NPU to pin another tag):
#   CPU -> CPU-only image
#   NPU -> newer image: older images bundle an NPU driver/compiler that cannot detect recent NPU
#          platforms ("Unsupported platform: 'AUTO_DETECT'")
#   GPU -> default GPU image
OVMS_IMAGE_NPU ?= openvino/model_server:2026.5.0-gpu
OVMS_IMAGE ?= $(if $(filter CPU,$(TARGET_DEVICE)),openvino/model_server:2026.3.1,$(if $(filter NPU,$(TARGET_DEVICE)),$(OVMS_IMAGE_NPU),openvino/model_server:2026.3.1-gpu))
# The NPU is exposed to the OVMS container through /dev/accel instead of /dev/dri.
OVMS_DEVICE_NODE ?= $(if $(filter NPU,$(TARGET_DEVICE)),/dev/accel,/dev/dri)
# Select YOLO model: INT8 for CPU (fast integer ops), FP32 for GPU (avoids INT8 op fall-backs
# that degrade GPU utilisation). Honoured by docker-compose via ${YOLO_MODEL_PATH}.
# YOLO frame selection never runs on the NPU (the frame-selector image has no NPU user-space driver and
# crashes with SIGSEGV); only the VLM uses the NPU, so YOLO is kept on CPU.
YOLO_DEVICE ?= $(if $(filter NPU,$(TARGET_DEVICE)),CPU,$(TARGET_DEVICE))
YOLO_MODEL_PATH ?= $(if $(filter CPU,$(YOLO_DEVICE)),/models/yolo11n_int8_openvino_model,/models/yolo11n_openvino_model)

# Semantic Service
SEMANTIC_VLM_BACKEND ?= ovms
DEFAULT_MATCHING_STRATEGY ?= hybrid
SIMILARITY_THRESHOLD ?= 0.85
OVMS_TIMEOUT ?= 60
SEMANTIC_LOG_LEVEL ?= INFO

# Benchmark configuration
CONCURRENCY_START ?= 1
CONCURRENCY_INCREMENT ?= 1
CONCURRENCY_MAX ?= 10
REQUESTS_PER_LEVEL ?= 10
REQUEST_TIMEOUT ?= 60
RESULTS_DIR ?= ./results
OOM_PROTECTION ?= 1

# Performance tools path
PERF_TOOLS_DIR ?= ../performance-tools/benchmark-scripts

# Version tag for registry images
TAG ?= $(shell cat ../VERSION)
export TAG

# Sample video for quick-start testing (orders 384 → 651 → 925)
#   SAMPLE_VIDEO_URL=<url> make download-sample-video
SAMPLE_VIDEO_URL ?= https://www.pexels.com/download/video/35120438/
SAMPLE_VIDEO_DEST ?= storage/videos/test.mp4

# Registry configuration: true=pull from registry, false=build locally
REGISTRY ?= true
REGISTRY_BENCHMARK ?= intel/retail-benchmark:$(TAG)

# Benchmark Order Accuracy settings
BENCHMARK_WORKERS ?= 1
BENCHMARK_TARGET_LATENCY_MS ?= 10000
BENCHMARK_LATENCY_METRIC ?= avg
BENCHMARK_INIT_DURATION ?= 10
BENCHMARK_DURATION ?= 200

# OCR warmup - reduced from 5 to 2 for faster startup (~10s vs ~25s)
OCR_WARMUP_FRAMES ?= 2
# Accept user-friendly aliases from the command line
BENCHMARK_WORKER_INCREMENT ?= $(or $(BENCHMARK_DENSITY_INCREMENT),1)
BENCHMARK_MIN_TRANSACTIONS ?= $(or $(BENCHMARK_MIN_REQUESTS),1)
BENCHMARK_REQUEST_TIMEOUT ?= 600
BENCHMARK_CONTAINER ?= oa_service

# Docker compose file
COMPOSE_FILE = docker-compose.yaml

# Colors for output
RED := \033[0;31m
GREEN := \033[0;32m
YELLOW := \033[0;33m
BLUE := \033[0;34m
NC := \033[0m  # No Color

# =============================================================================
# Directory Setup
# =============================================================================

setup-dirs:
	@echo "$(BLUE)Creating required directories...$(NC)"
	@[ -d results ] || mkdir results
	@[ -d metrics ] || mkdir metrics
	@[ -d storage/videos ] || mkdir -p storage/videos
	@[ -d storage/uploads ] || mkdir -p storage/uploads
	@[ -d models ] || mkdir -p models
	@[ -f storage/videos/.gitkeep ] || touch storage/videos/.gitkeep
	@[ -f storage/uploads/.gitkeep ] || touch storage/uploads/.gitkeep
	@echo "$(GREEN)✓ Directories created$(NC)"
	@if [ ! -f "$(SAMPLE_VIDEO_DEST)" ]; then \
		echo "$(YELLOW)Tip: No sample video found. Run 'make download-sample-video' to get one.$(NC)"; \
	fi

# Download the sample video from GitHub Releases (run once after cloning)
download-sample-video: setup-dirs
	@echo "$(BLUE)Downloading sample video...$(NC)"
	@if [ -f "$(SAMPLE_VIDEO_DEST)" ]; then \
		echo "$(GREEN)✓ Sample video already exists: $(SAMPLE_VIDEO_DEST)$(NC)"; \
	else \
		echo "  URL : $(SAMPLE_VIDEO_URL)"; \
		echo "  Dest: $(SAMPLE_VIDEO_DEST)"; \
		if command -v curl >/dev/null 2>&1; then \
			curl -L --progress-bar -o "$(SAMPLE_VIDEO_DEST)" "$(SAMPLE_VIDEO_URL)" \
				&& echo "$(GREEN)✓ Download complete: $(SAMPLE_VIDEO_DEST)$(NC)" \
				|| (echo "$(RED)✗ Download failed. Check SAMPLE_VIDEO_URL or add a video manually.$(NC)" && exit 1); \
		elif command -v wget >/dev/null 2>&1; then \
			wget -q --show-progress -O "$(SAMPLE_VIDEO_DEST)" "$(SAMPLE_VIDEO_URL)" \
				&& echo "$(GREEN)✓ Download complete: $(SAMPLE_VIDEO_DEST)$(NC)" \
				|| (echo "$(RED)✗ Download failed. Check SAMPLE_VIDEO_URL or add a video manually.$(NC)" && exit 1); \
		else \
			echo "$(RED)✗ Neither curl nor wget found. Install one or copy the video manually to $(SAMPLE_VIDEO_DEST)$(NC)"; \
			exit 1; \
		fi; \
	fi

# =============================================================================
# Environment Validation
# =============================================================================

# Required variables for specific modes
REQUIRED_OVMS_VARS := OVMS_ENDPOINT OVMS_MODEL_NAME
REQUIRED_OPENVINO_VARS := OPENVINO_DEVICE VLM_MODEL_PATH

# Path to the exported OVMS model directory (relative to take-away/)
OVMS_MODELS_DIR ?= ../ovms-service/models

check-device: ## Check that graph.pbtxt device matches TARGET_DEVICE (auto-updates on mismatch)
	@GRAPH="$(OVMS_MODELS_DIR)/$(OVMS_MODEL_NAME)/graph.pbtxt"; \
	if [ ! -f "$$GRAPH" ]; then \
		echo "$(YELLOW)Warning: graph.pbtxt not found at $$GRAPH (model not yet exported?)$(NC)"; \
		exit 0; \
	fi; \
	GRAPH_DEVICE=$$(grep -oP '(?<=device: ")[^"]+' "$$GRAPH" || true); \
	if [ "$$GRAPH_DEVICE" = "$(TARGET_DEVICE)" ]; then \
		echo "$(GREEN)✓ graph.pbtxt device matches TARGET_DEVICE ($(TARGET_DEVICE))$(NC)"; \
	elif [ "$$GRAPH_DEVICE" = "NPU" ] || [ "$(TARGET_DEVICE)" = "NPU" ]; then \
		echo "$(RED)Error: model was exported for \"$$GRAPH_DEVICE\" but TARGET_DEVICE=$(TARGET_DEVICE). NPU models need a different export; re-run: cd ../ovms-service && TARGET_DEVICE=$(TARGET_DEVICE) ./setup_models.sh --app take-away$(NC)"; \
		exit 1; \
	else \
		echo "$(YELLOW)⚙ Auto-updating graph.pbtxt: $$GRAPH_DEVICE → $(TARGET_DEVICE)$(NC)"; \
		sed -i "s/device: \"$$GRAPH_DEVICE\"/device: \"$(TARGET_DEVICE)\"/" "$$GRAPH"; \
		echo "$(GREEN)✓ graph.pbtxt updated to TARGET_DEVICE ($(TARGET_DEVICE))$(NC)"; \
	fi

check-env:
	@echo "$(BLUE)Checking environment configuration...$(NC)"
	@# Check if .env exists
	@if [ ! -f .env ]; then \
		echo "$(YELLOW)Warning: .env file not found. Using defaults.$(NC)"; \
		echo "$(YELLOW)Run 'make init-env' to create from template.$(NC)"; \
	fi
	@# Validate VLM_BACKEND value
	@if [ "$(VLM_BACKEND)" != "ovms" ] && [ "$(VLM_BACKEND)" != "openvino" ]; then \
		echo "$(RED)Error: VLM_BACKEND must be 'ovms' or 'openvino' (got: $(VLM_BACKEND))$(NC)"; \
		exit 1; \
	fi
	@# Validate SEMANTIC_VLM_BACKEND value
	@if [ "$(SEMANTIC_VLM_BACKEND)" != "ovms" ] && [ "$(SEMANTIC_VLM_BACKEND)" != "openvino" ]; then \
		echo "$(RED)Error: SEMANTIC_VLM_BACKEND must be 'ovms' or 'openvino' (got: $(SEMANTIC_VLM_BACKEND))$(NC)"; \
		exit 1; \
	fi
	@# Validate DEFAULT_MATCHING_STRATEGY value
	@if [ "$(DEFAULT_MATCHING_STRATEGY)" != "exact" ] && [ "$(DEFAULT_MATCHING_STRATEGY)" != "semantic" ] && [ "$(DEFAULT_MATCHING_STRATEGY)" != "hybrid" ]; then \
		echo "$(RED)Error: DEFAULT_MATCHING_STRATEGY must be 'exact', 'semantic', or 'hybrid' (got: $(DEFAULT_MATCHING_STRATEGY))$(NC)"; \
		exit 1; \
	fi
	@# Validate SERVICE_MODE value
	@if [ "$(SERVICE_MODE)" != "single" ] && [ "$(SERVICE_MODE)" != "parallel" ]; then \
		echo "$(RED)Error: SERVICE_MODE must be 'single' or 'parallel' (got: $(SERVICE_MODE))$(NC)"; \
		exit 1; \
	fi
	@# Check OVMS settings if VLM_BACKEND is ovms
	@if [ "$(VLM_BACKEND)" = "ovms" ]; then \
		if [ -z "$(OVMS_ENDPOINT)" ]; then \
			echo "$(RED)Error: OVMS_ENDPOINT is required when VLM_BACKEND=ovms$(NC)"; \
			exit 1; \
		fi; \
		if [ -z "$(OVMS_MODEL_NAME)" ]; then \
			echo "$(RED)Error: OVMS_MODEL_NAME is required when VLM_BACKEND=ovms$(NC)"; \
			exit 1; \
		fi; \
	fi
	@echo "$(GREEN)✓ Environment configuration valid$(NC)"
	@$(MAKE) --no-print-directory check-device
# Git Submodules
# =============================================================================

update-submodules:
	@echo "$(BLUE)Cloning/updating performance tool repositories...$(NC)"
	cd .. && git submodule deinit -f .
	cd .. && git submodule update --init --recursive --remote
	@echo "$(GREEN)Submodules updated successfully.$(NC)"

fetch-benchmark:
	@echo "$(BLUE)Fetching benchmark image from registry...$(NC)"
	docker pull $(REGISTRY_BENCHMARK)
	@echo "$(GREEN)Benchmark image ready$(NC)"

build-benchmark:
	@echo "$(BLUE)Building benchmark Docker image...$(NC)"
	@if [ "$(REGISTRY)" = "true" ]; then \
		$(MAKE) fetch-benchmark; \
	else \
		cd ../performance-tools && $(MAKE) build-benchmark-docker; \
	fi

init-env:
	@if [ -f .env ]; then \
		echo "$(YELLOW).env file already exists. Backup and overwrite? [y/N]$(NC)"; \
		read -r answer; \
		if [ "$$answer" = "y" ] || [ "$$answer" = "Y" ]; then \
			cp .env .env.backup; \
			echo "$(GREEN)Backed up to .env.backup$(NC)"; \
			cp .env.example .env; \
			echo "$(GREEN)✓ Created .env from .env.example$(NC)"; \
		else \
			echo "$(YELLOW)Skipped$(NC)"; \
		fi; \
	else \
		cp .env.example .env; \
		echo "$(GREEN)✓ Created .env from .env.example$(NC)"; \
	fi
	@echo "Edit .env to customize your configuration."

show-config:
	@echo "$(BLUE)Current Configuration:$(NC)"
	@echo "======================"
	@echo ""
	@echo "$(YELLOW)Service Mode:$(NC)"
	@echo "  SERVICE_MODE         = $(SERVICE_MODE)"
	@echo "  WORKERS              = $(WORKERS)"
	@echo "  SCALING_MODE         = $(SCALING_MODE)"
	@echo ""
	@echo "$(YELLOW)VLM Backend (Order Accuracy):$(NC)"
	@echo "  VLM_BACKEND          = $(VLM_BACKEND)"
	@if [ "$(VLM_BACKEND)" = "ovms" ]; then \
		echo "  OVMS_ENDPOINT        = $(OVMS_ENDPOINT)"; \
		echo "  OVMS_MODEL_NAME      = $(OVMS_MODEL_NAME)"; \
	else \
		echo "  VLM_MODEL_PATH       = $(VLM_MODEL_PATH)"; \
		echo "  OPENVINO_DEVICE      = $(OPENVINO_DEVICE)"; \
	fi
	@echo ""
	@echo "$(YELLOW)Semantic Service:$(NC)"
	@echo "  SEMANTIC_VLM_BACKEND = $(SEMANTIC_VLM_BACKEND)"
	@echo "  MATCHING_STRATEGY    = $(DEFAULT_MATCHING_STRATEGY)"
	@echo "  SIMILARITY_THRESHOLD = $(SIMILARITY_THRESHOLD)"
	@echo "  OVMS_TIMEOUT         = $(OVMS_TIMEOUT)s"
	@echo "  LOG_LEVEL            = $(SEMANTIC_LOG_LEVEL)"
	@echo ""

# =============================================================================
# Help
# =============================================================================

help:
	@echo "$(BLUE)Take-Away Order Accuracy - Available Commands$(NC)"
	@echo "=============================================="
	@echo ""
	@echo "$(YELLOW)Setup:$(NC)"
	@echo "  make update-submodules        - Clone/update git submodules"
	@echo "  make init-env                 - Create .env from template"
	@echo "  make setup-dirs               - Create required directories (results, metrics)"
	@echo "  make download-sample-video    - Download sample test video (orders 384→651→925)"
	@echo "  make show-config              - Show current configuration"
	@echo "  make check-env                - Validate environment variables"
	@echo "  make check-device             - Verify graph.pbtxt device matches TARGET_DEVICE"
	@echo ""
	@echo "$(YELLOW)Basic Commands:$(NC)"
	@echo "  make build                    - Pull images (or build locally with REGISTRY=false)"
	@echo "  make up                       - Start all services"
	@echo "  make up-parallel              - Start with RTSP streamer (parallel mode)"
	@echo "  make down                     - Stop all services"
	@echo "  make restart                  - Restart all services"
	@echo "  make status                   - Show service status"
	@echo ""
	@echo "$(YELLOW)Logs:$(NC)"
	@echo "  make logs                     - View order-accuracy logs"
	@echo "  make logs-vlm                 - View OVMS VLM logs"
	@echo "  make logs-gradio              - View Gradio UI logs"
	@echo "  make logs-semantic            - View semantic service logs"
	@echo "  make logs-all                 - View all logs (combined)"
	@echo ""
	@echo "$(YELLOW)Benchmark Commands:$(NC)"
	@echo "  make fetch-benchmark          - Pull benchmark image from registry"
	@echo "  make build-benchmark          - Build benchmark Docker image"
	@echo "  make benchmark                - Run Order Accuracy benchmark (benchmark_order_accuracy.py)"
	@echo "  make benchmark-quick          - Quick API test with curl (sanity check)"
	@echo "  make benchmark-stream-density  - Run stream density test (latency-based)"
	@echo "  make benchmark-oa-metrics     - View VLM metrics logs"
	@echo "  make benchmark-oa-results     - View all benchmark results"
	@echo "  make benchmark-oa-help        - Show benchmark options"
	@echo ""
	@echo "$(YELLOW)Metrics Processing:$(NC)"
	@echo "  make consolidate-metrics      - Consolidate benchmark metrics to CSV"
	@echo "  make plot-metrics             - Generate plots from benchmark metrics"
	@echo ""
	@echo "$(YELLOW)Cleanup:$(NC)"
	@echo "  make clean                    - Stop containers and remove volumes"
	@echo "  make clean-images             - Remove dangling Docker images"
	@echo "  make clean-containers         - Remove stopped containers"
	@echo "  make clean-all                - Remove all unused Docker resources"
	@echo "  make clean-metrics            - Remove metrics files only"
	@echo "  make clean-results            - Remove all results files"
	@echo ""
	@echo "$(YELLOW)Development:$(NC)"
	@echo "  make shell                    - Open shell in order-accuracy container"
	@echo "  make test-api                 - Test API health endpoints"
	@echo "  make dev-build                - Build and restart services"
	@echo "  make replay                   - Replay the MCP event log in original order (read-only, dev/validation)"
	@echo ""
	@echo "$(YELLOW)Current Configuration:$(NC)"
	@echo "  SERVICE_MODE=$(SERVICE_MODE)   VLM_BACKEND=$(VLM_BACKEND)"
	@echo "  MATCHING_STRATEGY=$(DEFAULT_MATCHING_STRATEGY)  SEMANTIC_BACKEND=$(SEMANTIC_VLM_BACKEND)"
	@echo ""
	@echo "Run 'make show-config' for full configuration details"
	@echo ""

# =============================================================================
# Build & Run
# =============================================================================

build: check-env
	@echo "$(BLUE)Building Take-Away Docker images...$(NC)"
	@if [ "$(REGISTRY)" = "false" ] || [ "$(REGISTRY)" = "FALSE" ]; then \
		echo "$(YELLOW)REGISTRY=false → Building images locally...$(NC)"; \
		docker compose -f $(COMPOSE_FILE) --profile parallel build; \
	else \
		echo "$(YELLOW)REGISTRY=true → Pulling images from registry...$(NC)"; \
		docker compose -f $(COMPOSE_FILE) pull order-accuracy frame-selector gradio-ui rtsp-streamer metrics-collector; \
	fi
	@echo "$(GREEN)✓ Build complete$(NC)"

sync-gpu-gids:
	@touch .env; [ -z "$$(tail -c1 .env)" ] || echo >> .env
	@for kv in RENDER_GID=$(RENDER_GID):render VIDEO_GID=$(VIDEO_GID):video; do \
		k=$${kv%%=*}; rest=$${kv#*=}; v=$${rest%%:*}; g=$${rest##*:}; \
		host=$$(getent group $$g | cut -d: -f3); \
		if [ -z "$$v" ] && [ "$(TARGET_DEVICE)" = "NPU" ]; then \
			v=$$(stat -c %g $$(ls -d $(OVMS_DEVICE_NODE)/* 2>/dev/null | head -1) 2>/dev/null); \
			[ -z "$$v" ] || echo "$(YELLOW)Note: no '$$g' group on host; using $(OVMS_DEVICE_NODE) group $$v for $$k$(NC)"; \
		fi; \
		if [ -z "$$v" ]; then \
			if [ "$(TARGET_DEVICE)" = "NPU" ]; then echo "$(YELLOW)Warning: $$k not set (no '$$g' group or $(OVMS_DEVICE_NODE) device found)$(NC)"; continue; fi; \
			echo "$(RED)Error: $$k is empty - host has no matching group. Set $$k manually (shell or .env) to start GPU services.$(NC)"; exit 1; \
		fi; \
		if grep -q "^$$k=" .env; then \
			cur=$$(grep "^$$k=" .env | tail -1 | cut -d= -f2); \
			if grep -B1 "^$$k=" .env | head -1 | grep -q 'make sync-gpu-gids'; then \
				if [ -n "$$host" ] && [ "$$cur" != "$$host" ]; then \
					sed -i "s/^$$k=.*/$$k=$$host/" .env; \
					echo "$(YELLOW)Updated $$k in .env: $$cur -> $$host (host changed)$(NC)"; \
				fi; \
			else \
				[ "$$cur" = "$$v" ] || echo "$(YELLOW)Warning: $$k in .env differs from the value in use ($$v)$(NC)"; \
			fi; \
		else \
			printf '%s\n%s=%s\n' "# auto-detected by make sync-gpu-gids" "$$k" "$$v" >> .env; \
		fi; \
	done

up: check-env setup-dirs sync-gpu-gids
	@echo "$(BLUE)Starting Take-Away services...$(NC)"
	@if [ "$(REGISTRY)" = "false" ] || [ "$(REGISTRY)" = "FALSE" ]; then \
		echo "$(YELLOW)REGISTRY=false → Building and starting services locally...$(NC)"; \
		docker compose -f $(COMPOSE_FILE) up -d --build; \
	else \
		docker compose -f $(COMPOSE_FILE) up -d; \
	fi
	@echo ""
	@echo "$(GREEN)✓ Services started$(NC)"
	@echo "  - Order Accuracy API: http://localhost:8000"
	@echo "  - Gradio UI: http://localhost:7860"
	@echo "  - MinIO Console: http://localhost:9001"
	@echo "  - OVMS VLM: http://localhost:8001"
	@echo "  - Semantic Service: http://localhost:8080"
	@echo ""
	@echo "Run 'make logs' to view logs"

up-parallel: check-env sync-gpu-gids
	@echo "$(BLUE)Starting Take-Away services with RTSP streamer ($(WORKERS) stations)...$(NC)"
	@if [ "$(REGISTRY)" = "false" ] || [ "$(REGISTRY)" = "FALSE" ]; then \
		echo "$(YELLOW)REGISTRY=false → Building and starting services locally...$(NC)"; \
		SERVICE_MODE=parallel WORKERS=$(WORKERS) docker compose -f $(COMPOSE_FILE) --profile parallel up -d --build; \
	else \
		SERVICE_MODE=parallel WORKERS=$(WORKERS) docker compose -f $(COMPOSE_FILE) --profile parallel up -d; \
	fi
	@echo ""
	@echo "$(GREEN)✓ Services started (parallel mode with $(WORKERS) stations)$(NC)"
	@echo "  - Order Accuracy API: http://localhost:8000"
	@echo "  - Gradio UI: http://localhost:7860"
	@echo "  - RTSP Streamer: rtsp://localhost:8554"
	@echo "  - Stations: $(WORKERS) (single frame-selector handles all)"
	@echo ""

down:
	@echo "Stopping Take-Away services..."
	docker compose -f $(COMPOSE_FILE) --profile parallel down
	@echo "✓ All services stopped"

clean-minio:
	@echo "Removing MinIO data volume..."
	@docker stop oa_minio 2>/dev/null || true
	@docker rm oa_minio 2>/dev/null || true
	@docker volume rm take-away_minio_data 2>/dev/null || true
	@echo "✓ MinIO data cleared"

restart: down clean-minio up
	@echo "✓ Services restarted with clean MinIO"

# =============================================================================
# Status & Monitoring
# =============================================================================

status:
	@echo "Service Status:"
	@echo "==============="
	@docker ps --filter "name=oa_" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
	@echo ""

ps:
	docker compose -f $(COMPOSE_FILE) ps

# =============================================================================
# Logs
# =============================================================================

logs:
	@echo "Showing order-accuracy logs (Ctrl+C to exit)..."
	docker logs -f oa_service

logs-vlm:
	@echo "Showing OVMS VLM logs (Ctrl+C to exit)..."
	docker logs -f oa_ovms_vlm

logs-gradio:
	@echo "Showing Gradio UI logs (Ctrl+C to exit)..."
	docker logs -f oa_gradio

logs-frame-selector:
	@echo "Showing frame-selector logs (Ctrl+C to exit)..."
	docker compose -f $(COMPOSE_FILE) logs -f frame-selector

logs-minio:
	@echo "Showing MinIO logs (Ctrl+C to exit)..."
	docker logs -f oa_minio

logs-semantic:
	@echo "Showing Semantic Service logs (Ctrl+C to exit)..."
	docker logs -f oa_semantic_service

logs-all:
	@echo "Showing all logs (Ctrl+C to exit)..."
	docker compose -f $(COMPOSE_FILE) logs -f

# =============================================================================
# Benchmark
# =============================================================================

benchmark: check-env setup-dirs ## Run Order Accuracy benchmark (uses benchmark_order_accuracy.py)
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║       Take-Away Order Accuracy Benchmark                          ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	@echo "Workers: $(BENCHMARK_WORKERS)"
	@echo "Duration: $(BENCHMARK_DURATION)s"
	@echo "Init Duration: $(BENCHMARK_INIT_DURATION)s"
	@echo "Target Device: $(OPENVINO_DEVICE)"
	@echo ""
	cd $(PERF_TOOLS_DIR) && \
	( \
		python3 -m venv venv && \
		. venv/bin/activate && \
		pip3 install -r requirements.txt && \
		python3 benchmark_order_accuracy.py \
			--compose_file $(CURDIR)/$(COMPOSE_FILE) \
			--workers $(BENCHMARK_WORKERS) \
			--duration $(BENCHMARK_DURATION) \
			--init_duration $(BENCHMARK_INIT_DURATION) \
			--results_dir $(CURDIR)/$(RESULTS_DIR) \
			--target_device $(OPENVINO_DEVICE) \
			--skip_perf_tools; \
		deactivate \
	)

benchmark-quick: setup-dirs ## Quick API test with curl (latency only)
	@echo "Running quick API test with test video..."
	@bash -c '\
		if [ ! -f storage/videos/test.mp4 ]; then \
			echo "Error: No test video found at storage/videos/test.mp4"; \
			echo "Please add a test video first."; \
			exit 1; \
		fi; \
		echo "=== Starting Quick API Test ==="; \
		echo "Video: storage/videos/test.mp4"; \
		echo ""; \
		START_TIME=$$(date +%s%3N); \
		RESPONSE=$$(curl -s -X POST http://localhost:8000/upload-video \
			-F "file=@storage/videos/test.mp4" \
			-F "video_id=benchmark_test"); \
		END_TIME=$$(date +%s%3N); \
		LATENCY=$$((END_TIME - START_TIME)); \
		echo ""; \
		echo "=== API Test Results ==="; \
		echo "$$RESPONSE" | jq . 2>/dev/null || echo "$$RESPONSE"; \
		echo ""; \
		echo "Latency: $${LATENCY}ms"; \
		TIMESTAMP=$$(date "+%Y-%m-%d %H:%M:%S"); \
		echo "[$$TIMESTAMP] latency_ms=$$LATENCY" >> results/benchmark_performance.log; \
		echo "Results logged to results/benchmark_performance.log"; \
	'

benchmark-oa: check-env setup-dirs ## Run Order Accuracy benchmark with fixed workers
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║       Take-Away Order Accuracy Benchmark                          ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	@echo "Workers: $(BENCHMARK_WORKERS)"
	@echo "Duration: $(BENCHMARK_DURATION)s"
	@echo "Init Duration: $(BENCHMARK_INIT_DURATION)s"
	@echo "Target Device: $(OPENVINO_DEVICE)"
	@echo ""
	cd $(PERF_TOOLS_DIR) && \
	( \
		python3 -m venv venv && \
		. venv/bin/activate && \
		pip3 install -r requirements.txt && \
		python3 benchmark_order_accuracy.py \
			--compose_file $(CURDIR)/$(COMPOSE_FILE) \
			--workers $(BENCHMARK_WORKERS) \
			--duration $(BENCHMARK_DURATION) \
			--init_duration $(BENCHMARK_INIT_DURATION) \
			--results_dir $(CURDIR)/$(RESULTS_DIR) \
			--target_device $(OPENVINO_DEVICE) \
			--skip_perf_tools; \
		deactivate \
	)

benchmark-stream-density: check-env setup-dirs ## Run Order Accuracy stream density benchmark (latency-based)
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║       Take-Away Stream Density Benchmark (Latency-based)          ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	@echo "Target Latency: $(BENCHMARK_TARGET_LATENCY_MS)ms"
	@echo "Latency Metric: $(BENCHMARK_LATENCY_METRIC)"
	@echo "Init Duration: $(BENCHMARK_INIT_DURATION)s"
	@echo "Min Transactions: $(BENCHMARK_MIN_TRANSACTIONS)"
	@echo "Worker Increment: $(BENCHMARK_WORKER_INCREMENT)"
	@echo ""
	cd $(PERF_TOOLS_DIR) && \
	( \
		python3 -m venv venv && \
		. venv/bin/activate && \
		pip3 install -r requirements.txt && \
		OOM_PROTECTION=$(OOM_PROTECTION) MAX_WAIT_SEC=$(BENCHMARK_REQUEST_TIMEOUT) python3 stream_density_latency_oa.py \
			--compose_file $(CURDIR)/$(COMPOSE_FILE) \
			--target_latency_ms $(BENCHMARK_TARGET_LATENCY_MS) \
			--latency_metric $(BENCHMARK_LATENCY_METRIC) \
			--init_duration $(BENCHMARK_INIT_DURATION) \
			--min_transactions $(BENCHMARK_MIN_TRANSACTIONS) \
			--worker_increment $(BENCHMARK_WORKER_INCREMENT) \
			--results_dir $(CURDIR)/$(RESULTS_DIR); \
		deactivate \
	)

benchmark-oa-metrics: setup-dirs ## View VLM metrics from vlm_metrics_logger
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║                     VLM Metrics Logs                              ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	@if ls results/vlm_application_metrics_*.txt 1>/dev/null 2>&1; then \
		echo "=== Application Metrics ==="; \
		cat results/vlm_application_metrics_*.txt; \
		echo ""; \
	else \
		echo "No VLM application metrics found."; \
	fi
	@if ls results/vlm_performance_metrics_*.txt 1>/dev/null 2>&1; then \
		echo "=== Performance Metrics ==="; \
		cat results/vlm_performance_metrics_*.txt; \
	else \
		echo "No VLM performance metrics found."; \
	fi

benchmark-oa-results: setup-dirs ## View all Order Accuracy benchmark results
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║                   Benchmark Results Summary                       ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "=== Results Directory: $(RESULTS_DIR) ==="
	@if [ -d $(RESULTS_DIR) ]; then \
		ls -la $(RESULTS_DIR)/; \
		echo ""; \
		for f in $(RESULTS_DIR)/*.json; do \
			if [ -f "$$f" ]; then \
				echo "--- $$f ---"; \
				cat "$$f" | python3 -m json.tool 2>/dev/null || cat "$$f"; \
				echo ""; \
			fi; \
		done; \
	else \
		echo "No results directory found. Run a benchmark first."; \
	fi
	@echo ""
	@echo "=== VLM Metrics ==="
	@$(MAKE) --no-print-directory benchmark-oa-metrics

benchmark-oa-help: ## Show benchmark options
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║                   Benchmark Options Help                          ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	@echo ""
	@echo "$(YELLOW)Current Benchmark Configuration:$(NC)"
	@echo "  BENCHMARK_WORKERS            = $(BENCHMARK_WORKERS)"
	@echo "  BENCHMARK_DURATION           = $(BENCHMARK_DURATION)s"
	@echo "  BENCHMARK_INIT_DURATION      = $(BENCHMARK_INIT_DURATION)s"
	@echo "  BENCHMARK_TARGET_LATENCY_MS  = $(BENCHMARK_TARGET_LATENCY_MS)ms"
	@echo "  BENCHMARK_LATENCY_METRIC     = $(BENCHMARK_LATENCY_METRIC)"
	@echo "  BENCHMARK_WORKER_INCREMENT   = $(BENCHMARK_WORKER_INCREMENT)"
	@echo "  BENCHMARK_MIN_TRANSACTIONS   = $(BENCHMARK_MIN_TRANSACTIONS)"
	@echo "  RESULTS_DIR                  = $(RESULTS_DIR)"
	@echo "  OOM_PROTECTION               = $(OOM_PROTECTION)"
	@echo ""
	@echo "$(YELLOW)Override Examples:$(NC)"
	@echo "  make benchmark BENCHMARK_WORKERS=4 BENCHMARK_DURATION=300"
	@echo "  make benchmark-stream-density BENCHMARK_TARGET_LATENCY_MS=15000"
	@echo ""

# =============================================================================
# Metrics Processing
# =============================================================================

consolidate-metrics: setup-dirs ## Consolidate metrics from multiple benchmark runs
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║                   Consolidating Metrics                           ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	cd $(PERF_TOOLS_DIR) && \
	( \
		python3 -m venv venv && \
		. venv/bin/activate && \
		pip3 install -r requirements.txt && \
		python3 consolidate_multiple_run_of_metrics.py \
			--root_directory $(CURDIR)/$(RESULTS_DIR) \
			--output $(CURDIR)/$(RESULTS_DIR)/consolidated_metrics.csv; \
		deactivate \
	)

plot-metrics: setup-dirs ## Generate plots from benchmark metrics
	@echo "╔═══════════════════════════════════════════════════════════════════╗"
	@echo "║                   Generating Metrics Plots                        ║"
	@echo "╚═══════════════════════════════════════════════════════════════════╝"
	cd $(PERF_TOOLS_DIR) && \
	( \
		python3 -m venv venv && \
		. venv/bin/activate && \
		pip3 install -r requirements.txt && \
		python3 usage_graph_plot.py \
			--dir $(CURDIR)/$(RESULTS_DIR); \
		deactivate \
	)

# =============================================================================
# Development Helpers
# =============================================================================

shell:
	@echo "Opening shell in order-accuracy container..."
	docker exec -it oa_service /bin/bash

exec:
	docker exec -it oa_service $(CMD)

test-api:
	@echo "Testing API endpoints..."
	@echo ""
	@echo "=== Health Check ==="
	@curl -s http://localhost:8000/health | jq . 2>/dev/null || curl -s http://localhost:8000/health
	@echo ""
	@echo "=== OVMS Config ==="
	@curl -s http://localhost:8001/v1/config | jq . 2>/dev/null || curl -s http://localhost:8001/v1/config
	@echo ""

dev-build: build restart
	@echo "✓ Development build complete"

replay: ## Replay the durable MCP event log in original order (read-only, dev/validation workflow — Issue #102)
	@echo "Replaying Order Accuracy event log (read-only, no side effects)..."
	@# /scripts (not /app/scripts) — the compose dev bind mount "./src:/app:ro"
	@# overlays the whole /app directory, which would hide a script copied
	@# under /app/scripts; the Dockerfile also copies scripts/ to /scripts,
	@# which the mount does not touch, so that path works in both the
	@# default (mounted) dev setup and a plain `docker run` of the image.
	docker exec -it oa_service python3 /scripts/replay_log.py

# =============================================================================
# Cleanup
# =============================================================================

clean:
	@echo "Cleaning up containers and volumes..."
	docker compose -f $(COMPOSE_FILE) --profile parallel down -v
	@echo "$(GREEN)✓ Cleanup complete$(NC)"

clean-images:
	@echo "Cleaning up dangling Docker images..."
	@docker image prune -f
	@echo "Cleaning up unused Docker images..."
	@docker images -f "dangling=true" -q | xargs -r docker rmi
	@echo "$(GREEN)Dangling images cleaned up$(NC)"

clean-containers:
	@echo "Cleaning up stopped containers..."
	@docker container prune -f
	@echo "$(GREEN)Stopped containers cleaned up$(NC)"

clean-all: clean clean-images
	@echo "Removing all unused Docker resources..."
	docker system prune -f
	@echo "Cleaning up build cache..."
	@docker builder prune -f
	@echo "$(GREEN)✓ Full cleanup complete$(NC)"

clean-metrics:
	@echo "Cleaning up metrics files..."
	@rm -f $(RESULTS_DIR)/vlm_application_metrics_*.txt $(RESULTS_DIR)/vlm_performance_metrics_*.txt
	@rm -f $(RESULTS_DIR)/*.csv
	@echo "$(GREEN)✓ Metrics files cleaned$(NC)"

clean-results:
	@echo "Cleaning up results directory..."
	@rm -rf $(RESULTS_DIR)/*
	@echo "$(GREEN)✓ Results directory cleaned$(NC)"

# =============================================================================
# Service-specific Commands
# =============================================================================

restart-vlm:
	@echo "Restarting OVMS VLM service..."
	docker compose -f $(COMPOSE_FILE) restart ovms-vlm

restart-service:
	@echo "Restarting order-accuracy service..."
	docker compose -f $(COMPOSE_FILE) restart order-accuracy

restart-gradio:
	@echo "Restarting Gradio UI..."
	docker compose -f $(COMPOSE_FILE) restart gradio-ui

# Check OVMS model status
check-model:
	@echo "Checking OVMS model status..."
	@curl -s http://localhost:8001/v1/config | jq '."$(OVMS_MODEL_NAME)"' 2>/dev/null || \
		echo "OVMS not responding. Is the service running?"

# View results
results: setup-dirs
	@echo "=== Order Accuracy Results ==="
	@if [ -f results/station_1_results.jsonl ]; then \
		tail -20 results/station_1_results.jsonl | jq .; \
	else \
		echo "No results found yet."; \
	fi
