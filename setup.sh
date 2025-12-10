#!/bin/bash
# Setup script for DeepSeek OCR on RunPod
# Run this once after creating your pod

set -e  # Exit on error

echo "=========================================="
echo "DeepSeek OCR Setup Script"
echo "=========================================="

# Update package list
echo "Updating package list..."
apt-get update -qq

# Install system dependencies
echo "Installing system dependencies (poppler-utils)..."
apt-get install -y poppler-utils > /dev/null 2>&1
echo "✓ System dependencies installed"

# Install Python packages
echo "Installing Python packages..."
echo "  - Fixing torchvision compatibility..."
pip uninstall -y torchvision > /dev/null 2>&1 || true
echo "  - Core dependencies..."
pip install --quiet --no-cache-dir \
    torch==2.6.0 \
    torchvision==0.19.0 \
    transformers==4.46.3 \
    tokenizers==0.20.3 \
    einops \
    addict \
    easydict \
    pdf2image \
    pillow \
    hf_transfer

echo "  - Flash Attention (this may take a few minutes)..."
pip install --quiet --no-build-isolation flash-attn==2.7.3

echo "✓ Python packages installed"

# Verify installation
echo ""
echo "Verifying installation..."
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import transformers; print(f'Transformers: {transformers.__version__}')"
python3 -c "import pdf2image; print('pdf2image: OK')"
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
if [ $? -eq 0 ]; then
    python3 -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0)}')"
fi

echo ""
echo "=========================================="
echo "✓ Setup complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Upload your PDFs to the pod"
echo "2. Run: python3 ocr_deepseek.py --input-dir <pdf_folder> --output-dir <output_folder>"
echo ""

