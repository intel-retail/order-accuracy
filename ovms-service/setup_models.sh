#!/bin/bash

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "${SCRIPT_DIR}")"
MODELS_DIR="${SCRIPT_DIR}/models"

###############################################
# ARGUMENT PARSING
# --app take-away  (default)
# --app dine-in
###############################################
APP="take-away"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --app)
            APP="$2"
            shift 2
            ;;
        *)
            echo "Unknown argument: $1"
            echo "Usage: $0 [--app take-away|dine-in]"
            exit 1
            ;;
    esac
done

if [ "${APP}" != "take-away" ] && [ "${APP}" != "dine-in" ]; then
    echo "Error: --app must be 'take-away' or 'dine-in' (got: ${APP})"
    exit 1
fi

###############################################
# SUPPORTED MODEL REGISTRY
# key = model_name passed to --model_name (also used as path under MODELS_DIR)
# value = HuggingFace source passed to --source_model
###############################################
declare -A SUPPORTED_MODEL_SOURCES
SUPPORTED_MODEL_SOURCES["Qwen/Qwen2.5-VL-7B-Instruct"]="Qwen/Qwen2.5-VL-7B-Instruct"
SUPPORTED_MODEL_SOURCES["openbmb/MiniCPM-V-4_5"]="openbmb/MiniCPM-V-4_5"
# NOTE: "openbmb/MiniCPM-V-4_5-int4" on Hugging Face is a bitsandbytes-quantized
# PyTorch checkpoint (tagged "8-bit"), which optimum-intel/NNCF cannot import
# directly into OpenVINO IR. The verified, reproducible path is to export from
# the full-precision "openbmb/MiniCPM-V-4_5" source and let NNCF perform its own
# INT4 weight compression (--weight-format int4 / VLM_PRECISION=int4), writing
# the result to a locally-named "-int4" directory to reflect the applied
# precision. This entry documents that convention so setup_models.sh can
# reproduce the model already present under models/openbmb/MiniCPM-V-4_5-int4.
SUPPORTED_MODEL_SOURCES["openbmb/MiniCPM-V-4_5-int4"]="openbmb/MiniCPM-V-4_5"
SUPPORTED_MODEL_SOURCES["openbmb/MiniCPM-V-2_6"]="openbmb/MiniCPM-V-2_6"
SUPPORTED_MODEL_SOURCES["OpenVINO/Phi-3.5-vision-instruct-int8-ov"]="OpenVINO/Phi-3.5-vision-instruct-int8-ov"

POTENTIAL_SOURCE_DIRS=(
    "${HOME}/ovms-vlm/models"
    "/opt/ovms/models"
    "${PROJECT_ROOT}/../ovms-vlm/models"
)

###############################################
# LOAD CONFIG FROM APP-SPECIFIC .env
###############################################
read_env_value() {
    local key="$1"
    local file="$2"
    grep -E "^${key}=" "${file}" 2>/dev/null | head -1 | cut -d'=' -f2- | tr -d '"\r'
}

# Per-app default model. Both dine-in and take-away run MiniCPM-V-4_5 at INT4;
# these defaults are only used when OVMS_MODEL_NAME is not set in the shell
# environment or in the app's .env file.
declare -A APP_DEFAULT_MODEL
APP_DEFAULT_MODEL["take-away"]="openbmb/MiniCPM-V-4_5-int4"
APP_DEFAULT_MODEL["dine-in"]="openbmb/MiniCPM-V-4_5-int4"

ENV_FILE="${PROJECT_ROOT}/${APP}/.env"
echo "App: ${APP}  →  reading config from ${ENV_FILE}"
if [ -f "${ENV_FILE}" ]; then
    _OVMS_MODEL_NAME_FILE=$(read_env_value "OVMS_MODEL_NAME" "${ENV_FILE}")
fi
# Read OVMS_MODEL_NAME: shell env var takes precedence over app .env
OVMS_MODEL_NAME_ENV="${OVMS_MODEL_NAME:-${_OVMS_MODEL_NAME_FILE:-${APP_DEFAULT_MODEL[${APP}]}}}"

if [ -z "${SUPPORTED_MODEL_SOURCES[${OVMS_MODEL_NAME_ENV}]+x}" ]; then
    echo "ERROR: Unsupported OVMS_MODEL_NAME='${OVMS_MODEL_NAME_ENV}'"
    echo "Supported models:"
    for supported_model in "${!SUPPORTED_MODEL_SOURCES[@]}"; do
        echo "  - ${supported_model}"
    done
    echo "Set OVMS_MODEL_NAME in ${ENV_FILE} to one of the values above."
    exit 1
fi

declare -A MODEL_SOURCES
MODEL_SOURCES["${OVMS_MODEL_NAME_ENV}"]="${SUPPORTED_MODEL_SOURCES[${OVMS_MODEL_NAME_ENV}]}"

# Optional Hugging Face token loading from the selected app .env.
# If present, export both names for broad compatibility:
# - HF_TOKEN
# - HUGGINGFACE_HUB_TOKEN
_HF_TOKEN_FILE=""
_HUGGINGFACE_HUB_TOKEN_FILE=""
if [ -f "${ENV_FILE}" ]; then
    _HF_TOKEN_FILE=$(read_env_value "HF_TOKEN" "${ENV_FILE}")
    _HUGGINGFACE_HUB_TOKEN_FILE=$(read_env_value "HUGGINGFACE_HUB_TOKEN" "${ENV_FILE}")
fi

HF_TOKEN_ENV="${HF_TOKEN:-${HUGGINGFACE_HUB_TOKEN:-${_HF_TOKEN_FILE:-${_HUGGINGFACE_HUB_TOKEN_FILE:-}}}}"
if [ -n "${HF_TOKEN_ENV}" ]; then
    export HF_TOKEN="${HF_TOKEN_ENV}"
    export HUGGINGFACE_HUB_TOKEN="${HF_TOKEN_ENV}"
    echo "Hugging Face authentication: token loaded from environment/.env"
else
    echo "Hugging Face authentication: no token found; using anonymous access"
fi

# Read TARGET_DEVICE: shell env var takes precedence over the app .env, default GPU
_TARGET_DEVICE_FILE=$(read_env_value "TARGET_DEVICE" "${ENV_FILE}")
TARGET_DEVICE_ENV="${TARGET_DEVICE:-${_TARGET_DEVICE_FILE:-GPU}}"
case "${TARGET_DEVICE_ENV}" in
    GPU.*[!0-9]*|GPU.)
        echo "ERROR: Unsupported TARGET_DEVICE='${TARGET_DEVICE_ENV}' (GPU index must be digits only, e.g. GPU.1)"
        exit 1
        ;;
    CPU|GPU|GPU.[0-9]*) ;;  # GPU.<n> pins a specific GPU (e.g. GPU.1 for a dGPU)
    NPU)
        # Preconverted INT8 IR is downloaded as-is, so NPU's INT4 export can't be applied
        if [ "${OVMS_MODEL_NAME_ENV}" = "OpenVINO/Phi-3.5-vision-instruct-int8-ov" ]; then
            echo "ERROR: ${OVMS_MODEL_NAME_ENV} has preconverted INT8 weights and cannot be exported for NPU."
            echo "Use OVMS_MODEL_NAME=openbmb/MiniCPM-V-4_5-int4 for NPU, or select TARGET_DEVICE=CPU or GPU."
            exit 1
        fi
        ;;
    *)
        echo "ERROR: Unsupported TARGET_DEVICE='${TARGET_DEVICE_ENV}' (expected CPU, GPU, GPU.<index> or NPU)"
        exit 1
        ;;
esac

# NPU only: maximum prompt length (tokens) compiled into the NPU model.
# Prompts longer than this are rejected by OVMS.
_NPU_MAX_PROMPT_LEN_FILE=$(read_env_value "NPU_MAX_PROMPT_LEN" "${ENV_FILE}")
NPU_MAX_PROMPT_LEN_ENV="${NPU_MAX_PROMPT_LEN:-${_NPU_MAX_PROMPT_LEN_FILE:-4096}}"

# Read VLM_PRECISION: shell env var takes precedence over the app .env.
# The default is derived from the precision suffix of OVMS_MODEL_NAME
# (e.g. "-int4" → int4), falling back to int8 when there is no suffix.
_VLM_PRECISION_FILE=$(read_env_value "VLM_PRECISION" "${ENV_FILE}")
case "${OVMS_MODEL_NAME_ENV}" in
    *-int4) _VLM_PRECISION_DEFAULT="int4" ;;
    *-int8) _VLM_PRECISION_DEFAULT="int8" ;;
    *)      _VLM_PRECISION_DEFAULT="int8" ;;
esac
VLM_PRECISION_ENV="${VLM_PRECISION:-${_VLM_PRECISION_FILE:-${_VLM_PRECISION_DEFAULT}}}"

# The precision suffix in the model name is only a directory label, so an
# int8 export written into an "-int4" directory silently produces slower
# weights than the name advertises.  Warn loudly on a mismatch.
case "${OVMS_MODEL_NAME_ENV}" in
    *-int4|*-int8)
        if [ "${VLM_PRECISION_ENV}" != "${_VLM_PRECISION_DEFAULT}" ]; then
            echo ""
            echo "  ⚠ WARNING: OVMS_MODEL_NAME='${OVMS_MODEL_NAME_ENV}' implies"
            echo "    ${_VLM_PRECISION_DEFAULT} weights, but VLM_PRECISION='${VLM_PRECISION_ENV}'."
            echo "    The exported weights will NOT match the model directory name."
            echo "    Set VLM_PRECISION=${_VLM_PRECISION_DEFAULT} in ${ENV_FILE} to align them."
            echo ""
        fi
        ;;
esac

# Read CACHE_SIZE: KV cache size in GB for OVMS.  Default is 4 GB which is
# adequate for a single-station app (max_num_seqs=4).  On GPU the KV cache
# occupies VRAM; Intel Arc A770 has 8–16 GB VRAM and the INT8 model already
# consumes ~8 GB, so values above 8 will overflow to system RAM and can cause
# OOM on 32 GB platforms (ITEP-91499).  Users with more VRAM/RAM can raise
# this via `export CACHE_SIZE=8` before running setup_models.sh.
_CACHE_SIZE_FILE=$(read_env_value "CACHE_SIZE" "${ENV_FILE}")
CACHE_SIZE_ENV="${CACHE_SIZE:-${_CACHE_SIZE_FILE:-4}}"
# Validate CACHE_SIZE_ENV is a non-negative integer (0 = dynamic allocation)
if ! echo "${CACHE_SIZE_ENV}" | grep -qE '^[0-9]+$'; then
    echo "ERROR: CACHE_SIZE must be a non-negative integer (got '${CACHE_SIZE_ENV}'). Defaulting to 4."
    CACHE_SIZE_ENV=4
fi

###############################################
echo "=========================================="
echo "OVMS Model Setup for Order Accuracy"
echo "=========================================="
echo ""

###############################################
# Validate that the OpenVINO IR XML files in a model directory are non-empty
# and have a valid XML header.  A system running out of memory during export
# (e.g. WCL / MTL platforms with 32 GB RAM) can write a partial, corrupt XML
# file that passes a file-existence check but fails when OpenVINO tries to
# load it (ITEP-90866 / ITEP-91499).
###############################################
validate_model_xml() {
    local model_path="$1"
    local found_valid=0

    for xml_file in "${model_path}"/*.xml; do
        [ -e "${xml_file}" ] || continue

        if [ ! -s "${xml_file}" ]; then
            echo "  ✗ Model XML file is empty: ${xml_file}"
            return 1
        fi

        # OpenVINO IR XML files must start with the '<?xml' processing instruction.
        # A truncated/corrupt export will typically start with binary garbage or
        # be missing this header entirely.
        local header
        header=$(head -c 5 "${xml_file}" 2>/dev/null || true)
        if [ "${header}" != "<?xml" ]; then
            echo "  ✗ Model XML appears corrupt (invalid header in ${xml_file##*/})"
            echo "    This often happens when the export ran out of memory and wrote an"
            echo "    incomplete file. Re-run setup_models.sh on a system with at least"
            echo "    48 GB RAM (64 GB recommended), or delete ${model_path} and retry."
            return 1
        fi

        found_valid=1
    done

    if [ "${found_valid}" -eq 0 ]; then
        return 1
    fi

    return 0
}

###############################################
# Warn when available system RAM is below the threshold needed for a safe
# model export.  The Qwen2.5-VL-7B INT8 quantisation step can temporarily
# require >32 GB of RAM; running it on a 32 GB platform can cause partial /
# corrupt writes without an obvious error (ITEP-90866 / ITEP-91499).
###############################################
check_memory_for_export() {
    local recommended_gb=64
    local total_gb=0

    if [ -f /proc/meminfo ]; then
        total_gb=$(awk '/MemTotal/ {printf "%.0f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo 0)
    fi

    if [ "${total_gb}" -gt 0 ] && [ "${total_gb}" -lt "${recommended_gb}" ]; then
        echo ""
        echo "  ⚠ WARNING: System RAM is ${total_gb} GB (${recommended_gb} GB recommended for model export)."
        echo "    On platforms with less than ${recommended_gb} GB RAM (e.g. Wildcat Lake / Meteor Lake"
        echo "    with 32 GB RAM), the INT8 quantisation step may exhaust memory and produce"
        echo "    corrupt model files that cannot be loaded by OVMS."
        echo "    If export fails or OVMS reports 'Unable to read the model', re-run"
        echo "    setup_models.sh on a system with at least ${recommended_gb} GB RAM."
        echo ""
    fi
}

###############################################
check_model() {
    local model_path="$1"

    if [ ! -d "${model_path}" ]; then
        return 1
    fi

    # A successfully exported OVMS model always has:
    #   - graph.pbtxt  (created by export_model.py for all VLM/LLM models)
    #   - at least one .xml file (OpenVINO IR; name varies by model architecture)
    if [ -f "${model_path}/graph.pbtxt" ] && \
       ls "${model_path}"/*.xml > /dev/null 2>&1; then
        # Also validate the XML files are not corrupt (ITEP-90866)
        if validate_model_xml "${model_path}"; then
            echo "  ✓ Model found at ${model_path}"
            return 0
        else
            echo "  ✗ Model at ${model_path} has corrupt XML files — will re-export"
            return 1
        fi
    else
        echo "  ✗ Model not ready at ${model_path} (missing graph.pbtxt or .xml files)"
        return 1
    fi
}

# NPU and CPU/GPU exports are not interchangeable (pipeline type and weight
# quantization differ). Returns non-zero if the graph cannot be used for the
# current TARGET_DEVICE without a fresh export.
graph_reusable_for_target() {
    local graph="$1" dev
    dev=$(grep -oP '(?<=device: ")[^"]+' "${graph}" || true)
    if [ "${dev}" != "${TARGET_DEVICE_ENV}" ] && \
       { [ "${dev}" = "NPU" ] || [ "${TARGET_DEVICE_ENV}" = "NPU" ]; }; then
        return 1
    fi
    if [ "${TARGET_DEVICE_ENV}" = "NPU" ]; then
        grep -qE 'pipeline_type:[[:space:]]*VLM[[:space:]]*,?[[:space:]]*$' "${graph}" || return 1
        local len
        len=$(grep -oE '"MAX_PROMPT_LEN"[[:space:]]*:[[:space:]]*[0-9]+' "${graph}" | grep -oE '[0-9]+$' || true)
        [ "${len}" = "${NPU_MAX_PROMPT_LEN_ENV}" ] || return 1
    fi
    return 0
}

###############################################
# Migrate a model from a legacy path to the expected target path.
# Pre-v2026.0.0 releases exported to Qwen2.5-VL-7B-Instruct-ov-int8;
# current releases use Qwen/Qwen2.5-VL-7B-Instruct.
# If the new path doesn't exist but an old one does, copy it so that
# users don't need to re-export the full 7B model from scratch.
###############################################
migrate_legacy_model() {
    local target_path="$1"

    if [ -d "${target_path}" ]; then
        return 0  # Already at the new location, nothing to do
    fi

    # The legacy layout only ever contained Qwen2.5-VL-7B-Instruct, so never
    # migrate it into a directory named after a different model (e.g. MiniCPM)
    # — that would serve Qwen weights under the wrong model name.
    if [ "${target_path}" != "${MODELS_DIR}/Qwen/Qwen2.5-VL-7B-Instruct" ]; then
        return 1
    fi

    local legacy_paths=(
        "${MODELS_DIR}/Qwen/Qwen2.5-VL-7B-Instruct-ov-int8"
        "${MODELS_DIR}/Qwen2.5-VL-7B-Instruct-ov-int8"
    )

    for legacy_path in "${legacy_paths[@]}"; do
        if check_model "${legacy_path}"; then
            echo "  Legacy model found at ${legacy_path}"
            echo "  Migrating to new path: ${target_path} ..."
            mkdir -p "$(dirname "${target_path}")"
            cp -r "${legacy_path}" "${target_path}"
            echo "  ✓ Migration complete (original preserved at ${legacy_path})"
            return 0
        fi
    done

    return 1
}

###############################################
# Replace the host MODELS_DIR path with the container path /models in graph.pbtxt.
# export_model.py always writes the absolute host path, but OVMS runs inside a
# container where the models directory is mounted at /models.
###############################################
patch_graph_pbtxt_paths() {
    local model_name="$1"
    local graph_file="${MODELS_DIR}/${model_name}/graph.pbtxt"

    if [ ! -f "${graph_file}" ]; then
        return 0
    fi

    if grep -qF "${MODELS_DIR}" "${graph_file}"; then
        sed -i "s|${MODELS_DIR}|/models|g" "${graph_file}"
        echo "  ✓ graph.pbtxt paths patched (host path → /models)"
    fi
}

###############################################
# Update device in graph.pbtxt when TARGET_DEVICE doesn't match.
# The device field is just a text string — edit it directly with sed.
# No need to re-run export_model.py (that would require HuggingFace source).
###############################################
update_graph_pbtxt_device() {
    local model_name="$1"
    local graph_file="${MODELS_DIR}/${model_name}/graph.pbtxt"

    if [ ! -f "${graph_file}" ]; then
        return 0
    fi

    # Always patch container paths first (handles models that existed before this fix)
    patch_graph_pbtxt_paths "${model_name}"

    local current_device
    current_device=$(grep -oP '(?<=device: ")[^"]+' "${graph_file}" || true)

    if [ "${current_device}" = "${TARGET_DEVICE_ENV}" ]; then
        echo "  ✓ graph.pbtxt device already set to ${TARGET_DEVICE_ENV}"
        return 0
    fi

    echo "  Device mismatch: graph.pbtxt has \"${current_device}\", TARGET_DEVICE is \"${TARGET_DEVICE_ENV}\""
    sed -i "s|device: \"${current_device}\"|device: \"${TARGET_DEVICE_ENV}\"|g" "${graph_file}"
    echo "  ✓ graph.pbtxt device updated: ${current_device} → ${TARGET_DEVICE_ENV}"
}

###############################################
ask_user_model() {
    local model_name="$1"
    echo "Setting up ${model_name}..."
    return 0
}

###############################################
# Only export_model.py is taken from the OVMS release branch; its graph.pbtxt
# templates must match the OVMS server image, so keep this aligned with
# OVMS_IMAGE in the app docker-compose files (currently 2026.3.1).
# Python dependencies come from export_requirements.txt instead — the
# branch requirements.txt is unpinned on transformers and breaks MiniCPM-V.
OVMS_EXPORT_BRANCH="2026/4"
EXPORT_REQUIREMENTS="${SCRIPT_DIR}/export_requirements.txt"

# Some corporate proxies return 504 for raw.githubusercontent.com; the GitHub
# contents API serves the same blob over a host that is usually allowed.
download_export_tool() {
    local dest="$1"
    local path="demos/common/export_models/export_model.py"

    curl -fsSL \
        "https://raw.githubusercontent.com/openvinotoolkit/model_server/refs/heads/releases/${OVMS_EXPORT_BRANCH}/${path}" \
        -o "${dest}" && return 0

    echo "  raw.githubusercontent.com unreachable; retrying via GitHub API..."
    curl -fsSL -H "Accept: application/vnd.github.raw" \
        "https://api.github.com/repos/openvinotoolkit/model_server/contents/${path}?ref=releases/${OVMS_EXPORT_BRANCH}" \
        -o "${dest}"
}

setup_python_env() {

    if [ ! -f "${EXPORT_REQUIREMENTS}" ]; then
        echo "ERROR: missing ${EXPORT_REQUIREMENTS}"
        exit 1
    fi

    # Rebuild the venv whenever the branch or the pinned dependency set changes.
    local env_marker="${SCRIPT_DIR}/.export_tools_state"
    local env_state
    env_state="${OVMS_EXPORT_BRANCH} $(sha256sum "${EXPORT_REQUIREMENTS}" | cut -d' ' -f1)"
    local cached_state=""
    [ -f "${env_marker}" ] && cached_state=$(cat "${env_marker}")

    if [ ! -f "${SCRIPT_DIR}/export_model.py" ] || [ "${cached_state}" != "${env_state}" ]; then
        echo "[1/3] Downloading OVMS export tool (branch ${OVMS_EXPORT_BRANCH})..."

        if ! download_export_tool "${SCRIPT_DIR}/export_model.py"; then
            rm -f "${SCRIPT_DIR}/export_model.py"
            echo "  ✗ Could not download export_model.py for branch ${OVMS_EXPORT_BRANCH}"
            echo "    Behind a corporate proxy, export HTTP_PROXY/HTTPS_PROXY before re-running."
            exit 1
        fi

        if [ -d "${SCRIPT_DIR}/venv" ]; then
            echo "  Export environment changed; discarding old venv"
            rm -rf "${SCRIPT_DIR}/venv"
        fi
        echo "${env_state}" > "${env_marker}"
        echo "  ✓ Export tool downloaded"
    else
        echo "[1/3] Export tool already present (branch ${OVMS_EXPORT_BRANCH})"
    fi

    if [ ! -d "${SCRIPT_DIR}/venv" ] || [ ! -f "${SCRIPT_DIR}/venv/bin/pip" ]; then
        echo "[2/3] Creating Python virtual environment..."
        python3 -m venv "${SCRIPT_DIR}/venv" --clear
        echo "  ✓ Virtual environment created"
    else
        echo "[2/3] Virtual environment already exists"
    fi

    source "${SCRIPT_DIR}/venv/bin/activate"

    echo "[3/3] Installing Python dependencies (this may take a minute)..."
    pip install -q --upgrade pip
    pip install -q -r "${EXPORT_REQUIREMENTS}"

    # pip only warns on unsatisfied pins and carries on; surface that here
    # instead of as an ImportError 20 minutes into the export.
    if ! pip check; then
        echo "  ✗ Export environment has dependency conflicts — see ${EXPORT_REQUIREMENTS}"
        exit 1
    fi
    echo "  ✓ Dependencies installed"
}

###############################################
export_model() {

    local MODEL_NAME="$1"
    local SOURCE_MODEL="$2"

    echo ""
    echo "Exporting ${MODEL_NAME} (device: ${TARGET_DEVICE_ENV}, precision: ${VLM_PRECISION_ENV}, cache_size: ${CACHE_SIZE_ENV} GB)"
    echo ""

    # The 2026/4 exporter leaves `device` out of the graph when --target_device
    # is unset, so pass it explicitly (including CPU) to pin the selection.
    local target_device_args=(--target_device "${TARGET_DEVICE_ENV}")

        local export_log
        export_log=$(mktemp)

        # The NPU needs a different export from CPU/GPU: the continuous-batching
        # pipeline (VLM_CB) and its cache/batching options are not supported, and
        # the weights must be symmetric INT4 (export_model.py applies
        # --sym --ratio 1.0 --group-size -1 automatically for NPU).
        local pipeline_args=(--pipeline_type VLM_CB
            --cache_size "${CACHE_SIZE_ENV}"
            --max_num_seqs 4
            --max_num_batched_tokens 8192
            --enable_prefix_caching True)
        if [ "${TARGET_DEVICE_ENV}" = "NPU" ]; then
            pipeline_args=(--pipeline_type VLM --max_prompt_len "${NPU_MAX_PROMPT_LEN_ENV}")
            if [ "${VLM_PRECISION_ENV}" != "int4" ]; then
                echo "  ⚠ NPU requires int4 weights; overriding VLM_PRECISION=${VLM_PRECISION_ENV} → int4"
            fi
        fi
        local overwrite_args=()
        if [ "${REEXPORT}" -eq 1 ]; then
            overwrite_args=(--overwrite_models)
        fi

        python "${SCRIPT_DIR}/export_model.py" text_generation \
            --source_model "${SOURCE_MODEL}" \
            --weight-format "${VLM_PRECISION_ENV}" \
            "${pipeline_args[@]}" \
            "${target_device_args[@]}" \
            "${overwrite_args[@]}" \
            --config_file_path "${MODELS_DIR}/config.json" \
            --model_repository_path "${MODELS_DIR}" \
            --model_name "${MODEL_NAME}" 2>&1 | tee "${export_log}"
        # Use PIPESTATUS[0] instead of $? so the export's own exit code (not
        # tee's) determines success/failure of the pipeline.
        local export_status="${PIPESTATUS[0]}"

        if [ "${export_status}" -ne 0 ]; then

                if grep -qiE "gated repo|access to model .* is restricted|401 client error|please log in" "${export_log}"; then
                        echo ""
                        echo "ERROR: Model download/export requires Hugging Face authentication."
                        echo "The selected model may be gated."
                        echo ""
                        echo "Fix options:"
                        echo "  1) Add HF_TOKEN=<your_token> (or HUGGINGFACE_HUB_TOKEN=<your_token>) to ${ENV_FILE}"
                        echo "  2) Or run: huggingface-cli login"
                        echo ""
                fi

                rm -f "${export_log}"
                return 1
        fi

        rm -f "${export_log}"
}

###############################################
mkdir -p "${MODELS_DIR}"

_PYTHON_ENV_READY=0
ensure_python_env() {
    if [ "${_PYTHON_ENV_READY}" -eq 0 ]; then
        echo "Setting up Python environment..."
        echo ""
        setup_python_env
        echo ""
        echo "✓ Python environment ready"
        _PYTHON_ENV_READY=1
    fi
}

###############################################
# MAIN MODEL LOOP
###############################################

for MODEL_NAME in "${!MODEL_SOURCES[@]}"; do

    SOURCE_MODEL="${MODEL_SOURCES[$MODEL_NAME]}"
    TARGET_PATH="${MODELS_DIR}/${MODEL_NAME}"

    echo ""
    echo "------------------------------------------"
    echo "Model: ${MODEL_NAME}"
    echo "------------------------------------------"

    if ! ask_user_model "${MODEL_NAME}"; then
        echo "Skipped ${MODEL_NAME}"
        continue
    fi

    ###########################################
    # NPU and CPU/GPU models are exported differently (pipeline type and weight
    # quantization), so a device switch to or from NPU cannot be done by
    # editing graph.pbtxt — the model must be re-exported.
    ###########################################
    REEXPORT=0
    if [ -f "${TARGET_PATH}/graph.pbtxt" ] && ! graph_reusable_for_target "${TARGET_PATH}/graph.pbtxt"; then
        echo "  Existing model is not compatible with ${TARGET_DEVICE_ENV}; re-exporting"
        REEXPORT=1
    fi

    ###########################################
    # Check if already exists locally
    ###########################################
    if [ "${REEXPORT}" -eq 0 ] && check_model "${TARGET_PATH}"; then
        echo "✓ Model already exists locally"
        update_graph_pbtxt_device "${MODEL_NAME}"
        continue
    fi

    ###########################################
    # Migrate from legacy model path (pre-v2026.0.0)
    ###########################################
    if [ "${REEXPORT}" -eq 0 ] && [ "${TARGET_DEVICE_ENV}" != "NPU" ] && migrate_legacy_model "${TARGET_PATH}"; then
        echo "✓ Migrated from legacy path"
        update_graph_pbtxt_device "${MODEL_NAME}"
        continue
    fi

    ###########################################
    # Check copy from external sources
    ###########################################
    for SOURCE_DIR in "${POTENTIAL_SOURCE_DIRS[@]}"; do
        [ "${REEXPORT}" -eq 0 ] || break
        if [ -f "${SOURCE_DIR}/${MODEL_NAME}/graph.pbtxt" ] && \
           ! graph_reusable_for_target "${SOURCE_DIR}/${MODEL_NAME}/graph.pbtxt"; then
            continue
        fi
        if [ -d "${SOURCE_DIR}/${MODEL_NAME}" ]; then

            if check_model "${SOURCE_DIR}/${MODEL_NAME}"; then
                echo "Copying model from ${SOURCE_DIR}"

                mkdir -p "$(dirname "${MODELS_DIR}/${MODEL_NAME}")"
                cp -r "${SOURCE_DIR}/${MODEL_NAME}" "$(dirname "${MODELS_DIR}/${MODEL_NAME}")/"

                echo "✓ Copied ${MODEL_NAME}"
                update_graph_pbtxt_device "${MODEL_NAME}"
                continue 2
            fi
        fi
    done

    ###########################################
    # Download/export automatically
    ###########################################
    echo ""
    echo "Model not found locally."
    echo "Downloading and exporting from HuggingFace..."
    echo ""

    # Warn if system RAM is below recommended threshold (ITEP-91499)
    check_memory_for_export

    ensure_python_env
    export_model "${MODEL_NAME}" "${SOURCE_MODEL}"

    ###########################################
    # Verify and patch container paths
    ###########################################
    if check_model "${TARGET_PATH}"; then
        patch_graph_pbtxt_paths "${MODEL_NAME}"
        echo "✓ Export successful for ${MODEL_NAME}"
    else
        echo "✗ Export failed for ${MODEL_NAME}"
        exit 1
    fi

done

###############################################
# GENERATE OVMS config.json (mediapipe_config_list)
# export_model.py generates a model_config_list config which does NOT support
# the /v3/chat/completions endpoint. OVMS LLM/VLM serving requires a
# mediapipe_config_list entry (pointing at the graph.pbtxt). The model name
# is read from OVMS_MODEL_NAME in the selected app's .env so it always matches
# what the OA service requests (e.g. "openbmb/MiniCPM-V-4_5-int4").
###############################################
generate_ovms_config() {
    echo ""
    echo "------------------------------------------"
    echo "Generating OVMS config.json "
    echo "------------------------------------------"
    echo "  OVMS_MODEL_NAME: ${OVMS_MODEL_NAME_ENV}"

    local config_entries=""
    local first=1

    for MODEL_NAME in "${!MODEL_SOURCES[@]}"; do
        local TARGET_PATH="${MODELS_DIR}/${MODEL_NAME}"

        if [ ! -d "${TARGET_PATH}" ]; then
            echo "  Skipping ${MODEL_NAME} (not found)"
            continue
        fi

        if [ $first -ne 1 ]; then
            config_entries+=","
        fi
        config_entries+="
        {
            \"name\": \"${OVMS_MODEL_NAME_ENV}\",
            \"base_path\": \"${MODEL_NAME}\"
        }"
        first=0
        echo "  + ${OVMS_MODEL_NAME_ENV}  →  ${MODEL_NAME}"
    done

    cat > "${MODELS_DIR}/config.json" << EOF
{
    "model_config_list": [],
    "mediapipe_config_list": [${config_entries}
    ]
}
EOF

    echo "  ✓ config.json written to ${MODELS_DIR}/config.json"
}

generate_ovms_config

###############################################
echo ""
echo "=========================================="
echo "✓ All Model Setup Complete!"
echo "=========================================="

###############################################
# EasyOCR and the YOLO frame-selector models are take-away-only; dine-in uses
# neither, so skip their download entirely rather than failing on it.
###############################################
if [ "${APP}" != "take-away" ]; then
    echo ""
    echo "=========================================="
    echo "✓ All Setup Complete! (${APP})"
    echo "=========================================="
    exit 0
fi

###############################################
# SHARED VENV FOR EASYOCR + YOLO DOWNLOADS
# Ubuntu 24.04 (PEP 668) blocks pip install on system Python.
# A single shared venv is used to download both EasyOCR and YOLO
# model weights to disk. The containers never use this venv —
# they have their own Python environments.
###############################################
TAKEAWAY_DIR="$(dirname "${SCRIPT_DIR}")/take-away"
EASYOCR_DIR="${TAKEAWAY_DIR}/models/easyocr"
YOLO_MODEL_DIR="${TAKEAWAY_DIR}/models"
YOLO_DATASETS_DIR="${TAKEAWAY_DIR}/datasets"
YOLO_PT="${YOLO_MODEL_DIR}/yolo11n.pt"
YOLO_FP32_DIR="${YOLO_MODEL_DIR}/yolo11n_openvino_model"
YOLO_INT8_DIR="${YOLO_MODEL_DIR}/yolo11n_int8_openvino_model"
MODEL_TOOLS_VENV="${SCRIPT_DIR}/model-tools-venv"

_easyocr_present() {
    [ -f "${EASYOCR_DIR}/craft_mlt_25k.pth" ] && [ -f "${EASYOCR_DIR}/english_g2.pth" ]
}

_yolo_all_present() {
    [ -f "${YOLO_PT}" ] && [ -d "${YOLO_FP32_DIR}" ] && [ -d "${YOLO_INT8_DIR}" ]
}

# Only create the venv if at least one model set is missing
if _easyocr_present && _yolo_all_present; then
    echo ""
    echo "✓ EasyOCR and YOLO models already present, skipping."
else
    echo ""
    echo "Setting up shared Python environment for model downloads..."
    if [ ! -d "${MODEL_TOOLS_VENV}" ] || [ ! -f "${MODEL_TOOLS_VENV}/bin/pip" ]; then
        python3 -m venv "${MODEL_TOOLS_VENV}" --clear
    fi
    source "${MODEL_TOOLS_VENV}/bin/activate"
    pip install -q --upgrade pip
    # CPU-only torch (mirrors the frame-selector Dockerfile)
    pip install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install -q ultralytics openvino easyocr
    echo "  ✓ Dependencies installed"
fi

###############################################
# EASYOCR MODEL DOWNLOAD
###############################################
echo ""
echo "=========================================="
echo "EasyOCR Model Setup"
echo "=========================================="
echo "Target: ${EASYOCR_DIR}"
echo ""

if _easyocr_present; then
    echo "✓ EasyOCR models already present, skipping download."
else
    mkdir -p "${EASYOCR_DIR}"
    echo "Downloading EasyOCR models to ${EASYOCR_DIR} ..."
    echo "  (detection model ~90MB + recognition model ~100MB)"

    EASYOCR_DIR="${EASYOCR_DIR}" python3 -c "
import os
import easyocr
easyocr_dir = os.environ['EASYOCR_DIR']
easyocr.Reader(['en'], gpu=False, verbose=True, model_storage_directory=easyocr_dir)
print('Done.')
"

    if _easyocr_present; then
        echo "✓ EasyOCR models downloaded to ${EASYOCR_DIR}"
    else
        echo "✗ EasyOCR download may have failed — check ${EASYOCR_DIR}"
    fi
fi

###############################################
# YOLO MODEL DOWNLOAD AND QUANTIZATION
# YOLO11n is used by the frame-selector service for frame quality scoring.
# Three artifacts are pre-built here so the container starts instantly:
#   take-away/models/yolo11n.pt                    — base PyTorch weights
#   take-away/models/yolo11n_openvino_model/        — FP32 OpenVINO IR
#   take-away/models/yolo11n_int8_openvino_model/   — INT8 quantized OpenVINO IR
# docker-compose mounts take-away/models/ → /app/models inside the container.
###############################################
echo ""
echo "=========================================="
echo "YOLO Model Setup (Frame Selector)"
echo "=========================================="
echo "Target: ${YOLO_MODEL_DIR}"
echo ""

if _yolo_all_present; then
    echo "✓ YOLO models already present, skipping."
else
    echo "One or more YOLO model artifacts are missing:"
    [ ! -f "${YOLO_PT}" ]       && echo "  - yolo11n.pt"
    [ ! -d "${YOLO_FP32_DIR}" ] && echo "  - yolo11n_openvino_model/  (FP32 OpenVINO)"
    [ ! -d "${YOLO_INT8_DIR}" ] && echo "  - yolo11n_int8_openvino_model/  (INT8 OpenVINO)"
    echo ""
    echo "Downloading and quantizing YOLO models..."

    mkdir -p "${YOLO_MODEL_DIR}" "${YOLO_DATASETS_DIR}"

        echo "[1/3] Downloading yolo11n.pt and exporting OpenVINO FP32 model..."

        # ── Download base weights (no OpenVINO plugin involved; safe inline) ─
        if [ ! -f "${YOLO_PT}" ]; then
            echo "  Downloading yolo11n.pt ..."
            YOLO_MODEL_DIR="${YOLO_MODEL_DIR}" python3 -c "
import os
from pathlib import Path
from ultralytics import YOLO

model_dir = Path(os.environ['YOLO_MODEL_DIR'])
orig = os.getcwd()
os.chdir(str(model_dir))
YOLO('yolo11n.pt')   # ultralytics downloads to CWD when the file is absent
os.chdir(orig)
"
            echo "  ✓ Downloaded: ${YOLO_PT}"
        else
            echo "  yolo11n.pt already exists: ${YOLO_PT}"
        fi

        # ── FP32 OpenVINO export: isolated and retried (ITEP-94280) ──────────
        # Exporting through ultralytics invokes the OpenVINO CPU plugin, which
        # can abort with SIGSEGV on CPUs it does not yet recognise — the same
        # crash documented for INT8 quantization below. Because this script
        # runs under `set -e`, an inline crash here previously killed setup
        # outright with a bare "Segmentation fault (core dumped)" and no
        # chance to retry or report a clear error. Run it in isolation and
        # retry once with a conservative oneDNN ISA before giving up.
        if [ -d "${YOLO_FP32_DIR}" ]; then
            echo "  FP32 model already exists: ${YOLO_FP32_DIR}"
        else
            echo "  Exporting to OpenVINO FP32 ..."
            _fp32_script="$(mktemp /tmp/yolo_fp32_XXXXXX.py)"
            cat > "${_fp32_script}" << 'PYEOF'
import os
from pathlib import Path
from ultralytics import YOLO

model_dir = Path(os.environ["YOLO_MODEL_DIR"])
yolo_pt   = model_dir / "yolo11n.pt"

orig = os.getcwd()
os.chdir(str(model_dir))
YOLO(str(yolo_pt)).export(format="openvino", half=False)
os.chdir(orig)
PYEOF

            _fp32_ok=0
            for _isa in "" "AVX2"; do
                if [ -n "${_isa}" ]; then
                    echo "  ⚙ Retrying FP32 export with ONEDNN_MAX_CPU_ISA=${_isa} ..."
                fi
                env ${_isa:+ONEDNN_MAX_CPU_ISA=${_isa}} \
                    YOLO_MODEL_DIR="${YOLO_MODEL_DIR}" \
                    python3 "${_fp32_script}"
                _rc=$?
                set -e
                if [ "${_rc}" -eq 0 ] && [ -d "${YOLO_FP32_DIR}" ]; then
                    _fp32_ok=1
                    echo "  ✓ FP32 export: ${YOLO_FP32_DIR}"
                    break
                fi
                if [ "${_rc}" -gt 128 ]; then
                    echo "  ✗ FP32 export crashed with signal $(( _rc - 128 )) (exit ${_rc})."
                else
                    echo "  ✗ FP32 export failed (exit ${_rc})."
                fi
                # Remove any half-written IR so it is never loaded at runtime
                rm -rf "${YOLO_FP32_DIR}"
            done
            rm -f "${_fp32_script}"

            if [ "${_fp32_ok}" -ne 1 ]; then
                echo ""
                echo "  ✗ ERROR: FP32 OpenVINO export could not be completed on this CPU."
                echo "    This is a known OpenVINO CPU-plugin crash (ITEP-94280) during"
                echo "    model export/inference on CPUs the plugin does not yet recognise."
                echo "    The FP32 model is required for the take-away frame-selector."
                exit 1
            fi
        fi

        # ── INT8 quantization: isolated and non-fatal (ITEP-94280) ───────────
        # NNCF calibration runs real inference through the OpenVINO CPU plugin.
        # On CPUs the plugin does not yet recognise, that inference can abort with
        # SIGSEGV during statistics collection. Because this script runs under
        # `set -e`, an inline crash previously killed setup outright and skipped
        # artifact verification. Run it in isolation, retry once with a
        # conservative oneDNN ISA, and degrade to FP32 rather than failing setup.
        if [ -d "${YOLO_INT8_DIR}" ]; then
            echo "[2/3] INT8 model already exists, skipping quantization."
        else
            echo "[2/3] Quantizing to OpenVINO INT8 (downloads COCO128 ~7 MB if needed)..."
            _int8_script="$(mktemp /tmp/yolo_int8_XXXXXX.py)"
            cat > "${_int8_script}" << 'PYEOF'
import os
from pathlib import Path
from ultralytics import YOLO
from ultralytics.utils import SETTINGS

model_dir    = Path(os.environ["YOLO_MODEL_DIR"])
datasets_dir = Path(os.environ["YOLO_DATASETS_DIR"])
datasets_dir.mkdir(parents=True, exist_ok=True)

# Ultralytics reads datasets_dir from its persisted settings.json, not from
# an environment variable — a stale settings.json (e.g. baked into a CI/base
# image with paths like "/home/runner/datasets") silently overrides any env
# var and can point INT8 calibration downloads at an unwritable directory
# (PermissionError: [Errno 13]). Explicitly repoint it here so calibration
# data always lands under our own YOLO_DATASETS_DIR.
SETTINGS.update({"datasets_dir": str(datasets_dir)})

yolo_pt  = model_dir / "yolo11n.pt"
int8_dir = model_dir / "yolo11n_int8_openvino_model"

orig = os.getcwd()
os.chdir(str(model_dir))
YOLO(str(yolo_pt)).export(format="openvino", int8=True, data="coco128.yaml")
# Older ultralytics exports INT8 to "yolo11n_openvino_model/" in CWD;
# rename it so it doesn't overwrite the FP32 export.
default_out = Path("yolo11n_openvino_model")
if default_out.exists() and not int8_dir.exists():
    default_out.rename(int8_dir.name)
os.chdir(orig)
print(f"  INT8 quantization written to: {int8_dir}")
PYEOF

            _int8_ok=0
            for _isa in "" "AVX2"; do
                if [ -n "${_isa}" ]; then
                    echo "  ⚙ Retrying INT8 quantization with ONEDNN_MAX_CPU_ISA=${_isa} ..."
                fi
                set +e
                env ${_isa:+ONEDNN_MAX_CPU_ISA="${_isa}"} \
                    YOLO_MODEL_DIR="${YOLO_MODEL_DIR}" \
                    YOLO_DATASETS_DIR="${YOLO_DATASETS_DIR}" \
                    python3 "${_int8_script}"
                _rc=$?
                set -e
                if [ "${_rc}" -eq 0 ] && [ -d "${YOLO_INT8_DIR}" ]; then
                    _int8_ok=1
                    echo "  ✓ INT8 quantization: ${YOLO_INT8_DIR}"
                    break
                fi
                if [ "${_rc}" -gt 128 ]; then
                    echo "  ✗ INT8 quantization crashed with signal $(( _rc - 128 )) (exit ${_rc})."
                else
                    echo "  ✗ INT8 quantization failed (exit ${_rc})."
                fi
                # Remove any half-written IR so it is never loaded at runtime
                rm -rf "${YOLO_INT8_DIR}"
            done
            rm -f "${_int8_script}"

            if [ "${_int8_ok}" -ne 1 ]; then
                echo ""
                echo "  ⚠ WARNING: INT8 quantization could not be completed on this CPU."
                echo "    This is a known OpenVINO CPU-plugin crash during NNCF"
                echo "    calibration on CPUs the plugin does not yet recognise."
                echo "    Setup continues: the frame-selector automatically falls back"
                echo "    to the FP32 OpenVINO model, so take-away remains functional."
            fi
        fi

        echo "[3/3] Verifying YOLO artifacts..."
        _ok=1
        if [ -f "${YOLO_PT}" ]; then
            echo "  ✓ yolo11n.pt"
        else
            echo "  ✗ yolo11n.pt missing"
            _ok=0
        fi
        if [ -d "${YOLO_FP32_DIR}" ]; then
            echo "  ✓ yolo11n_openvino_model/"
        else
            echo "  ✗ yolo11n_openvino_model/ missing"
            _ok=0
        fi
        if [ -d "${YOLO_INT8_DIR}" ]; then
            echo "  ✓ yolo11n_int8_openvino_model/"
        else
            # Not fatal: CPU inference falls back to the FP32 IR.
            echo "  ⚠ yolo11n_int8_openvino_model/ missing — using FP32 on CPU"
        fi

        if [ "${_ok}" -eq 1 ] && [ -d "${YOLO_INT8_DIR}" ]; then
            echo "✓ YOLO models ready"
        elif [ "${_ok}" -eq 1 ]; then
            echo "✓ YOLO models ready (FP32 only — INT8 unavailable on this CPU)"
        else
            echo "✗ Some YOLO artifacts are missing — check ${YOLO_MODEL_DIR}"
        fi
fi

# Deactivate the shared venv if it was activated
deactivate 2>/dev/null || true

echo ""
echo "=========================================="
echo "✓ All Setup Complete!"
echo "=========================================="
