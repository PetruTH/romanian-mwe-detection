#!/bin/bash
# =============================================================================
# Download PARSEME Shared Task Data (editions 1.1, 1.2, and 2.0)
# =============================================================================
# Usage: bash scripts/download_data.sh [output_dir]
# =============================================================================

set -e

OUTPUT_DIR="${1:-data/raw}"
REPO_URL="https://gitlab.com/parseme/sharedtask-data.git"
CLONE_DIR="${OUTPUT_DIR}/sharedtask-data"

echo "============================================"
echo "PARSEME Data Downloader (1.1 + 1.2 + 2.0)"
echo "============================================"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

# Clone the repository (full clone to get all editions)
if [ -d "${CLONE_DIR}" ]; then
    echo "Data directory already exists: ${CLONE_DIR}"
    echo "Skipping download. Delete directory to re-download."
else
    echo "Cloning PARSEME data repository..."
    echo "This may take a while (~500MB)..."
    git clone --depth 1 "${REPO_URL}" "${CLONE_DIR}"
    echo "Download complete!"
fi

# Verify all editions
for VERSION in 1.1 1.2 2.0; do
    DATA_DIR="${CLONE_DIR}/${VERSION}"
    if [ -d "${DATA_DIR}" ]; then
        echo ""
        echo "PARSEME ${VERSION} data found at: ${DATA_DIR}"
        echo "Available languages:"
        for lang_dir in "${DATA_DIR}"/*/; do
            lang=$(basename "${lang_dir}")
            if [ ${#lang} -eq 2 ]; then
                files=$(ls "${lang_dir}"*.cupt 2>/dev/null | wc -l)
                echo "  ${lang}: ${files} .cupt files"
            fi
        done

        # Verify Romanian data specifically
        if [ -f "${DATA_DIR}/RO/train.cupt" ] && [ -f "${DATA_DIR}/RO/dev.cupt" ] && [ -f "${DATA_DIR}/RO/test.cupt" ]; then
            echo "  ✓ Romanian data (train/dev/test) verified!"
            echo "    Train sentences: $(grep -c '^$' ${DATA_DIR}/RO/train.cupt)"
            echo "    Dev sentences:   $(grep -c '^$' ${DATA_DIR}/RO/dev.cupt)"
            echo "    Test sentences:  $(grep -c '^$' ${DATA_DIR}/RO/test.cupt)"
        elif [ -d "${DATA_DIR}/RO" ]; then
            echo "  ⚠ Romanian directory exists but some splits may be missing"
            ls "${DATA_DIR}/RO/"*.cupt 2>/dev/null || echo "    No .cupt files found"
        else
            echo "  ✗ Romanian data not available in ${VERSION}"
        fi
    else
        echo ""
        echo "⚠ PARSEME ${VERSION} directory not found at ${DATA_DIR}"
    fi
done

echo ""
echo "Data download and verification complete!"
echo "Configure data_root in configs/base_config.yaml to: ${CLONE_DIR}"
