# DeepSeek OCR - Legal Document Processing

Convert scanned PDFs to markdown using DeepSeek-OCR model on RunPod GPU.

## Quick Start

### 1. Setup on RunPod Pod

```bash
bash setup.sh
```

### 2. Process PDFs

```bash
bash run_ocr.sh
```

Or manually:
```bash
python3 ocr_deepseek.py --input-dir tax_related_data --output-dir output_markdowns
```

## Files

- `ocr_deepseek.py` - Main OCR script
- `setup.sh` - Install dependencies
- `run_ocr.sh` - Process all PDFs in tax_related_data folder
- `requirements.txt` - Python dependencies
- `output_markdowns/` - Generated markdown files

## Requirements

- RunPod pod with GPU (RTX 4090 or A100 recommended)
- Python 3.10+
- CUDA support

## Usage

```bash
# Process single PDF
python3 ocr_deepseek.py --input-file input.pdf --output-file output.md

# Process directory
python3 ocr_deepseek.py --input-dir pdf_folder --output-dir output_folder
```

## Output

Markdown files with extracted text from PDFs, preserving document structure and formatting.

