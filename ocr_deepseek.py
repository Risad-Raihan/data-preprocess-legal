#!/usr/bin/env python3
"""
DeepSeek OCR - PDF to Markdown Converter
Converts scanned PDFs to markdown using DeepSeek-OCR model
"""

from transformers import AutoModel, AutoTokenizer
import torch
import os
from pdf2image import convert_from_path
from PIL import Image
from pathlib import Path
import tempfile
import sys
from io import StringIO
import re
import argparse
from datetime import datetime

# Configuration
os.environ["CUDA_VISIBLE_DEVICES"] = '0'
MODEL_NAME = 'deepseek-ai/DeepSeek-OCR'

# Global model and tokenizer (loaded once)
model = None
tokenizer = None


def extract_markdown_from_output(output_text):
    """Extract clean markdown from the model's output text"""
    lines = output_text.split('\n')
    markdown_lines = []
    
    for line in lines:
        # Skip lines with special tokens and detection coordinates
        if '<|ref|>' in line or '<|det|>' in line or '<|/ref|>' in line or '<|/det|>' in line:
            continue
        elif line.startswith('==') or 'image size:' in line or 'tokens:' in line or 'compression ratio:' in line:
            continue
        elif line.strip():
            markdown_lines.append(line)
    
    return '\n'.join(markdown_lines)


def capture_model_output(func, *args, **kwargs):
    """Capture stdout from model.infer() call"""
    old_stdout = sys.stdout
    sys.stdout = captured_output = StringIO()
    
    try:
        result = func(*args, **kwargs)
        output = captured_output.getvalue()
    finally:
        sys.stdout = old_stdout
    
    return result, output


def load_model():
    """Load the DeepSeek-OCR model (only once)"""
    global model, tokenizer
    
    if model is None or tokenizer is None:
        print("Loading DeepSeek-OCR model...")
        print("This may take a few minutes on first run...")
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        model = AutoModel.from_pretrained(MODEL_NAME, trust_remote_code=True, use_safetensors=True)
        model = model.eval().cuda().to(torch.bfloat16)
        
        print("✓ Model loaded successfully!")
    
    return model, tokenizer


def ocr_pdf_to_markdown(pdf_path, output_md_path, dpi=200, base_size=1024, image_size=640):
    """
    Convert a scanned PDF to markdown using DeepSeek-OCR
    
    Args:
        pdf_path: Path to the input PDF file
        output_md_path: Path to save the output markdown file
        dpi: DPI for PDF to image conversion (higher = better quality, slower)
        base_size: Base size parameter for OCR model
        image_size: Image size parameter for OCR model
    """
    global model, tokenizer
    
    # Ensure model is loaded
    if model is None or tokenizer is None:
        model, tokenizer = load_model()
    
    print(f"\n{'='*60}")
    print(f"Processing PDF: {pdf_path}")
    print(f"{'='*60}")
    
    # Convert PDF to images
    print("Converting PDF pages to images...")
    try:
        images = convert_from_path(pdf_path, dpi=dpi)
        print(f"✓ Found {len(images)} pages")
    except Exception as e:
        print(f"✗ Error converting PDF to images: {e}")
        return None
    
    # Create temporary directory for intermediate images
    with tempfile.TemporaryDirectory() as temp_dir:
        all_markdown = []
        
        for page_num, image in enumerate(images, 1):
            print(f"\nProcessing page {page_num}/{len(images)}...", end=" ", flush=True)
            
            # Save temporary image
            temp_image_path = os.path.join(temp_dir, f"page_{page_num}.png")
            image.save(temp_image_path, 'PNG')
            
            # OCR the image and capture output
            prompt = "<image>\n<|grounding|>Convert the document to markdown."
            
            try:
                # Capture the printed output from model.infer()
                res, output = capture_model_output(
                    model.infer,
                    tokenizer,
                    prompt=prompt,
                    image_file=temp_image_path,
                    output_path=temp_dir,
                    base_size=base_size,
                    image_size=image_size,
                    crop_mode=True,
                    save_results=False,
                    test_compress=True
                )
                
                # Extract markdown from the captured output
                markdown_text = extract_markdown_from_output(output)
                
                if markdown_text.strip():
                    all_markdown.append(f"# Page {page_num}\n\n{markdown_text}\n\n---\n")
                    print(f"✓ ({len(markdown_text)} chars)")
                else:
                    all_markdown.append(f"# Page {page_num}\n\n[No text extracted from this page]\n\n---\n")
                    print(f"⚠ (no text)")
                
            except Exception as e:
                print(f"✗ Error: {e}")
                all_markdown.append(f"# Page {page_num}\n\n[Error processing this page: {e}]\n\n---\n")
    
    # Save combined markdown
    print(f"\nSaving markdown to: {output_md_path}")
    os.makedirs(os.path.dirname(output_md_path) if os.path.dirname(output_md_path) else '.', exist_ok=True)
    
    with open(output_md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(all_markdown))
    
    print("✓ Done!")
    return output_md_path


def batch_process_pdfs(pdf_dir, output_dir, dpi=200, base_size=1024, image_size=640):
    """
    Process multiple PDFs in a directory
    
    Args:
        pdf_dir: Directory containing PDF files
        output_dir: Directory to save markdown files
        dpi: DPI for PDF to image conversion
        base_size: Base size parameter for OCR model
        image_size: Image size parameter for OCR model
    """
    # Load model once before processing all PDFs
    print("Initializing model...")
    load_model()
    
    os.makedirs(output_dir, exist_ok=True)
    
    pdf_files = sorted(list(Path(pdf_dir).glob("*.pdf")))
    
    if not pdf_files:
        print(f"✗ No PDF files found in {pdf_dir}")
        return
    
    print(f"\n{'='*60}")
    print(f"Found {len(pdf_files)} PDF file(s) to process")
    print(f"{'='*60}")
    
    start_time = datetime.now()
    
    for idx, pdf_file in enumerate(pdf_files, 1):
        print(f"\n[{idx}/{len(pdf_files)}] Processing: {pdf_file.name}")
        output_md = os.path.join(output_dir, f"{pdf_file.stem}.md")
        ocr_pdf_to_markdown(str(pdf_file), output_md, dpi=dpi, base_size=base_size, image_size=image_size)
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    print(f"\n{'='*60}")
    print(f"✓ All PDFs processed!")
    print(f"Total time: {duration}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description='Convert PDFs to Markdown using DeepSeek-OCR',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process all PDFs in a directory
  python ocr_deepseek.py --input-dir tax_related_data --output-dir output_markdowns
  
  # Process a single PDF
  python ocr_deepseek.py --input-file tax_related_data/1_Introductory_pages.pdf --output-file output.md
  
  # Custom DPI and model parameters
  python ocr_deepseek.py --input-dir tax_related_data --output-dir output --dpi 300 --base-size 1536
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument('--input-dir', type=str, help='Directory containing PDF files')
    input_group.add_argument('--input-file', type=str, help='Single PDF file to process')
    
    # Output options
    parser.add_argument('--output-dir', type=str, default='output_markdowns', 
                       help='Output directory for markdown files (default: output_markdowns)')
    parser.add_argument('--output-file', type=str, 
                       help='Output file path (only used with --input-file)')
    
    # Processing parameters
    parser.add_argument('--dpi', type=int, default=200, 
                       help='DPI for PDF to image conversion (default: 200)')
    parser.add_argument('--base-size', type=int, default=1024, 
                       help='Base size parameter for OCR model (default: 1024)')
    parser.add_argument('--image-size', type=int, default=640, 
                       help='Image size parameter for OCR model (default: 640)')
    
    args = parser.parse_args()
    
    # Process based on input type
    if args.input_file:
        # Single file mode
        if not os.path.exists(args.input_file):
            print(f"✗ Error: File not found: {args.input_file}")
            sys.exit(1)
        
        if args.output_file:
            output_path = args.output_file
        else:
            # Auto-generate output filename
            pdf_name = Path(args.input_file).stem
            os.makedirs(args.output_dir, exist_ok=True)
            output_path = os.path.join(args.output_dir, f"{pdf_name}.md")
        
        load_model()
        ocr_pdf_to_markdown(
            args.input_file, 
            output_path, 
            dpi=args.dpi,
            base_size=args.base_size,
            image_size=args.image_size
        )
    else:
        # Batch mode
        if not os.path.exists(args.input_dir):
            print(f"✗ Error: Directory not found: {args.input_dir}")
            sys.exit(1)
        
        batch_process_pdfs(
            args.input_dir,
            args.output_dir,
            dpi=args.dpi,
            base_size=args.base_size,
            image_size=args.image_size
        )


if __name__ == "__main__":
    main()

