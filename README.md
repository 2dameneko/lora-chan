# lora-chan

**lora-chan** is a robust metadata analyzer for ComfyUI generated images. It scans folders of images to extract, aggregate, and analyze LoRA usage statistics, helping you audit your datasets or rediscover the exact LoRA combinations and weights used to create your favorite images.

## Overview

When generating thousands of images in ComfyUI, it becomes difficult to track which LoRAs were most effective or which specific combinations of weights produced the best results. **lora-chan** automates this by digging into the embedded metadata of your PNGs, WebPs, and JPEGs to generate a detailed distribution report.

Unlike simple metadata readers, **lora-chan** is designed to handle complex workflows, including the popular **rgthree** node suites, and can recover metadata hidden in various EXIF chunks.

## Features

- **Robust Metadata Extraction**: Searches multiple metadata locations (Info, Text, and raw EXIF chunks) to find ComfyUI `prompt` and `workflow` JSONs.
- **Advanced Node Support**: Specifically handles:
    - Standard `LoraLoader` nodes.
    - **rgthree Lora Loader Stack** (supports `lora_01`, `strength_01`, etc.).
    - **rgthree Power Lora Loader** (handles dynamic dictionary inputs).
- **Combination Tracking**: Identifies the most common "LoRA recipes" (groups of LoRAs used together with their specific weights).
- **Statistical Analysis**: Calculates individual LoRA usage counts, average weights, and weight ranges (Min/Max).
- **High Performance**: Uses a `ThreadPoolExecutor` for fast, parallel processing of large image galleries.
- **Safe & Non-Destructive**: Only reads files; never modifies your original images.

## Installation

### Prerequisites
- Python 3.8+
- `Pillow` (for image metadata access)
- `tqdm` (for progress tracking)

### Setup
```bash
pip install Pillow tqdm
```

## Usage

### Basic Analysis
Run the script against a folder containing your ComfyUI images:
```bash
python lora-chan.py /path/to/your/images
```

### Save Report to File
By default, the report is printed to the console. To save it to a specific text file:
```bash
python lora-chan.py /path/to/your/images -o analysis_report.txt
```

### Advanced Options
| Argument | Short | Description | Default |
| :--- | :--- | :--- | :--- |
| `--input` | (Positional) | Path to image folder or single file | Required |
| `--output` | `-o` | Path to save the `.txt` report | `lora_stats.txt` |
| `--no-recursive` | | Disable scanning of subfolders | Recursive (On) |
| `--jobs` | `-j` | Number of parallel worker threads | 16 |
| `--debug` | | Print raw metadata for a specific image | None |

## Understanding the Report

The generated report is divided into three main sections:

1.  **General Summary**: Total images analyzed, how many contained LoRAs, and how many had missing/corrupt metadata.
2.  **Combination Statistics**: A ranked list of the most frequent LoRA sets. 
    - *Example:* `LoraA:0.80, LoraB:0.50` $\rightarrow$ Shows how often this exact pairing and weight combination was used.
3.  **Individual LoRA Statistics**: A leaderboard of your most used LoRAs, including the average weight they were applied at.

## Technical Note: Metadata Recovery
**lora-chan** implements a multi-stage recovery process for metadata:
1. It checks the standard `info` and `text` dictionaries of the image.
2. It parses raw EXIF bytes, stripping common headers (ASCII/UNICODE) used by different image encoders.
3. It checks specific EXIF tags (`0x010F`, `0x0110`) and the `UserComment` field.
4. It supports both the "API Prompt" format and the "UI Workflow" format.

## License
This project is licensed under the **Apache License 2.0**.