#!/bin/bash

# Setup and Test Script for sim2realDiffusion
# This script will:
# 1. Check/create conda environment
# 2. Install dependencies
# 3. Run evaluation with pre-trained NoMaD model

set -e  # Exit on error

# Color output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=== sim2realDiffusion Setup and Test Script ===${NC}"

# Configuration
ENV_NAME="vint_train"
PYTHON_VERSION="3.8.5"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Detect system architecture
ARCH=$(uname -m)
if [[ "$ARCH" == "arm64" ]] || [[ "$ARCH" == "aarch64" ]]; then
    ENV_FILE="train_environment_mac.yml"
    echo -e "${YELLOW}Detected ARM64 architecture (Apple Silicon)${NC}"
    echo -e "${YELLOW}Using Mac-specific environment file${NC}"
else
    ENV_FILE="train_environment.yml"
fi

# Step 1: Check if conda is installed
echo -e "\n${YELLOW}[1/6] Checking conda installation...${NC}"
if ! command -v conda &> /dev/null; then
    echo -e "${RED}Error: conda not found. Please install Anaconda or Miniconda first.${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Conda is installed${NC}"

# Step 2: Check if environment exists
echo -e "\n${YELLOW}[2/6] Checking conda environment '${ENV_NAME}'...${NC}"
if conda env list | grep -q "^${ENV_NAME} "; then
    echo -e "${GREEN}✓ Environment '${ENV_NAME}' already exists${NC}"
    ENV_EXISTS=true
else
    echo -e "${YELLOW}Environment '${ENV_NAME}' not found. Creating new environment...${NC}"
    ENV_EXISTS=false
fi

# Step 3: Create or update environment
if [ "$ENV_EXISTS" = false ]; then
    echo -e "\n${YELLOW}[3/6] Creating conda environment from ${ENV_FILE}...${NC}"
    cd "${PROJECT_ROOT}/train"

    # Check if environment file exists
    if [ ! -f "${ENV_FILE}" ]; then
        echo -e "${RED}Error: ${ENV_FILE} not found${NC}"
        exit 1
    fi

    echo -e "${YELLOW}Using environment file: ${ENV_FILE}${NC}"
    conda env create -f "${ENV_FILE}"
    echo -e "${GREEN}✓ Environment created successfully${NC}"
else
    echo -e "\n${YELLOW}[3/6] Environment exists, skipping creation${NC}"
fi

# Step 4: Activate environment and install packages
echo -e "\n${YELLOW}[4/6] Installing project packages...${NC}"

# Get conda base path
CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"

# Activate environment
conda activate ${ENV_NAME}
echo -e "${GREEN}✓ Activated environment '${ENV_NAME}'${NC}"

# Install vint_train package
echo -e "${YELLOW}Installing vint_train package...${NC}"
cd "${PROJECT_ROOT}/train"
pip install -e . --quiet
echo -e "${GREEN}✓ vint_train installed${NC}"

# Check if diffusion_policy directory exists
if [ ! -d "${PROJECT_ROOT}/diffusion_policy" ]; then
    echo -e "${RED}Error: diffusion_policy directory not found${NC}"
    exit 1
fi

# Install diffusion_policy package
echo -e "${YELLOW}Installing diffusion_policy package...${NC}"
cd "${PROJECT_ROOT}/diffusion_policy"
pip install -e . --quiet
echo -e "${GREEN}✓ diffusion_policy installed${NC}"

# Install any missing dependencies
echo -e "${YELLOW}Checking additional dependencies...${NC}"
pip install diffusers==0.11.1 --quiet 2>/dev/null || echo "diffusers already installed"
pip install wandb --quiet 2>/dev/null || echo "wandb already installed"
pip install efficientnet-pytorch --quiet 2>/dev/null || echo "efficientnet-pytorch already installed"

echo -e "${GREEN}✓ All dependencies installed${NC}"

# Step 5: Check for pre-trained model and test data
echo -e "\n${YELLOW}[5/6] Checking for pre-trained model and test data...${NC}"

cd "${PROJECT_ROOT}/train"

# Check if config file exists
if [ ! -f "config/nomad.yaml" ]; then
    echo -e "${RED}Error: config/nomad.yaml not found${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Config file found${NC}"

# Check if evaluation script exists
if [ ! -f "evaluate_nomad.py" ]; then
    echo -e "${RED}Error: evaluate_nomad.py not found${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Evaluation script found${NC}"

# Check for model checkpoint
MODEL_FOUND=false
if [ -d "logs" ]; then
    # Look for any .pth files
    if find logs -name "*.pth" -type f | grep -q .; then
        MODEL_PATH=$(find logs -name "*.pth" -type f | head -1)
        echo -e "${GREEN}✓ Found model checkpoint: ${MODEL_PATH}${NC}"
        MODEL_FOUND=true
    fi
fi

if [ "$MODEL_FOUND" = false ]; then
    echo -e "${YELLOW}⚠ No pre-trained model found in logs/ directory${NC}"
    echo -e "${YELLOW}Please place a trained model (.pth file) in the appropriate logs/ subdirectory${NC}"
    echo -e "${YELLOW}Or download a pre-trained model from the project documentation${NC}"
    echo -e "${YELLOW}Model path should be: logs/<project_name>/<run_name>/latest.pth${NC}"
    echo -e "\n${YELLOW}Checking if test data is available anyway...${NC}"
fi

# Check for test data
TEST_DATA_FOUND=false
# Check common dataset locations from config
if grep -q "data_folder:" config/nomad.yaml; then
    echo -e "${YELLOW}Config specifies custom data folders - please ensure test data is available${NC}"
    echo -e "${YELLOW}You can modify config/nomad.yaml to point to your dataset location${NC}"
fi

# Step 6: Run evaluation (if model exists)
echo -e "\n${YELLOW}[6/6] Running evaluation...${NC}"

if [ "$MODEL_FOUND" = true ]; then
    echo -e "${GREEN}Starting NoMaD evaluation...${NC}"
    echo -e "${YELLOW}Output will be saved to: train/evaluation_plots/${NC}\n"

    # Create output directory if it doesn't exist
    mkdir -p evaluation_plots

    # Run evaluation
    python evaluate_nomad.py --config-path "config/nomad.yaml"

    if [ $? -eq 0 ]; then
        echo -e "\n${GREEN}✓ Evaluation completed successfully!${NC}"
        echo -e "${GREEN}Check train/evaluation_plots/ for visualization results${NC}"
    else
        echo -e "\n${RED}✗ Evaluation failed. Check error messages above.${NC}"
        exit 1
    fi
else
    echo -e "${YELLOW}⚠ Skipping evaluation - no pre-trained model found${NC}"
    echo -e "\nTo run evaluation later:"
    echo -e "  1. Place model checkpoint in logs/<project>/<run>/latest.pth"
    echo -e "  2. Update config/nomad.yaml with correct data paths"
    echo -e "  3. Run: conda activate ${ENV_NAME}"
    echo -e "  4. Run: cd train && python evaluate_nomad.py --config-path config/nomad.yaml"
fi

# Summary
echo -e "\n${GREEN}=== Setup Complete ===${NC}"
echo -e "Environment name: ${GREEN}${ENV_NAME}${NC}"
echo -e "Project root: ${GREEN}${PROJECT_ROOT}${NC}"
echo -e "\nTo activate environment manually:"
echo -e "  ${YELLOW}conda activate ${ENV_NAME}${NC}"
echo -e "\nTo train a new model:"
echo -e "  ${YELLOW}cd train && python train.py --config config/nomad.yaml${NC}"
echo -e "\nTo run evaluation:"
echo -e "  ${YELLOW}cd train && python evaluate_nomad.py --config-path config/nomad.yaml${NC}"

echo -e "\n${GREEN}Done!${NC}\n"
