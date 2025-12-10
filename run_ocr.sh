#!/bin/bash
# Pre-configured script to process tax_related_data PDFs
# This script is ready to run on RunPod after setup

# Configuration
INPUT_DIR="tax_related_data"
OUTPUT_DIR="output_markdowns"
DPI=200
BASE_SIZE=1024
IMAGE_SIZE=640

echo "=========================================="
echo "DeepSeek OCR - Processing Tax Related PDFs"
echo "=========================================="
echo ""
echo "Input directory: $INPUT_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "DPI: $DPI"
echo ""

# Check if input directory exists
if [ ! -d "$INPUT_DIR" ]; then
    echo "✗ Error: Input directory '$INPUT_DIR' not found!"
    echo "Make sure you've uploaded the tax_related_data folder to the pod."
    exit 1
fi

# Count PDFs
PDF_COUNT=$(find "$INPUT_DIR" -name "*.pdf" | wc -l)
echo "Found $PDF_COUNT PDF file(s) to process"
echo ""

# Run OCR
python3 ocr_deepseek.py \
    --input-dir "$INPUT_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --dpi "$DPI" \
    --base-size "$BASE_SIZE" \
    --image-size "$IMAGE_SIZE"

echo ""
echo "=========================================="
echo "Processing complete!"
echo "Output files are in: $OUTPUT_DIR"
echo "=========================================="

