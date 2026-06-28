#!/usr/bin/env python3
"""
ComfyUI LoRA Distribution Analyzer (Robust WebP/PNG EXIF + rgthree Edition)

Analyzes a folder of images generated with ComfyUI to extract and aggregate 
LoRA usage statistics. Handles standard nodes, rgthree Lora Loader Stack, 
rgthree Power Lora Loader, and raw EXIF chunks.
"""

import argparse
import json
import sys
import os
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Tuple

try:
    from PIL import Image
except ImportError:
    print("Error: The 'Pillow' library is required but not installed.")
    print("Install it via: pip install Pillow")
    sys.exit(1)

try:
    from tqdm import tqdm
except ImportError:
    print("Error: The 'tqdm' library is required but not installed.")
    print("Install it via: pip install tqdm")
    sys.exit(1)

# ============================================================================
# METADATA EXTRACTION (ROBUST)
# ============================================================================
def parse_raw_metadata(raw: Any, expected_key: str) -> Any:
    """Safely parses JSON from metadata, handling bytes, strings, and EXIF prefixes."""
    if not raw: return None
    
    if isinstance(raw, bytes):
        for prefix in [b"ASCII\x00\x00\x00", b"UNICODE\x00", b"\x00" * 8]:
            if raw.startswith(prefix):
                raw = raw[len(prefix):]
                break
        try: raw = raw.decode("utf-8", errors="ignore")
        except Exception: raw = str(raw)
            
    raw_str = str(raw).strip()
    if raw_str.startswith("workflow:"): raw_str = raw_str[9:]
    elif raw_str.startswith("prompt:"): raw_str = raw_str[7:]
    
    try: return json.loads(raw_str)
    except Exception: pass
        
    if isinstance(raw, dict): return raw
    return None

def get_comfy_data(img_path: Path) -> Tuple[str, Any]:
    """Extracts ComfyUI workflow or prompt JSON from all possible metadata hiding spots."""
    try:
        with Image.open(img_path) as img:
            info = getattr(img, "info", {})
            text = getattr(img, "text", {})
            
            for source in [info, text]:
                if not isinstance(source, dict): continue
                for key in ["prompt", "workflow"]:
                    if key in source:
                        parsed = parse_raw_metadata(source[key], key)
                        if parsed: return key, parsed

            exif = None
            exif_bytes = info.get("exif") or info.get("raw_exif")
            if exif_bytes and isinstance(exif_bytes, bytes):
                try:
                    exif = Image.Exif()
                    exif.load(exif_bytes)
                except Exception: pass
            
            if not exif:
                try: exif = img.getexif()
                except Exception: pass

            if exif:
                for tag_id, key in [(0x010F, "workflow"), (0x0110, "prompt")]:
                    val = exif.get(tag_id)
                    if val:
                        parsed = parse_raw_metadata(val, key)
                        if parsed: return key, parsed
                
                user_comment = exif.get(0x9286)
                if user_comment:
                    parsed = parse_raw_metadata(user_comment, "combined")
                    if parsed: return "combined", parsed

            return None, None
    except Exception:
        return None, None

# ============================================================================
# LORA PARSING LOGIC (Handles rgthree Stack & Power Loader)
# ============================================================================
def extract_loras_prompt(data: dict) -> List[Dict[str, Any]]:
    """Extracts LoRAs from ComfyUI API 'prompt' format."""
    loras = []
    if not isinstance(data, dict): return loras
    
    for node_id, node in data.items():
        if not isinstance(node, dict): continue
        class_type = node.get("class_type", "")
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict): continue
        
        is_lora_node = "lora" in class_type.lower()
        if not is_lora_node: continue
            
        node_loras = {} # Dict to deduplicate within the same node
        
        # 1. Standard ComfyUI LoraLoader
        lora_name = inputs.get("lora_name") or inputs.get("filename") or inputs.get("lora")
        if lora_name and isinstance(lora_name, str):
            weight = inputs.get("strength_model", 
                     inputs.get("strength_clip", 
                     inputs.get("weight", 
                     inputs.get("strength", 1.0))))
            if isinstance(weight, list): weight = weight[0] if weight else 1.0
            try: node_loras[str(lora_name)] = float(weight)
            except ValueError: node_loras[str(lora_name)] = 1.0
        
        # 2. rgthree Lora Loader Stack (lora_01, strength_01, lora_02, etc.)
        for key, val in inputs.items():
            if key.startswith("lora_") and isinstance(val, str) and val.lower() != "none":
                strength_key = key.replace("lora_", "strength_")
                weight = inputs.get(strength_key, 1.0)
                if isinstance(weight, list): weight = weight[0] if weight else 1.0
                try: node_loras[str(val)] = float(weight)
                except ValueError: node_loras[str(val)] = 1.0
                
        # 3. rgthree Power Lora Loader (dynamic inputs where value is a dict)
        for key, val in inputs.items():
            if key.lower().startswith("lora_") and isinstance(val, dict):
                if val.get("on", True) and val.get("lora"):
                    l_name = val.get("lora")
                    weight = val.get("strength", val.get("strengthTwo", 1.0))
                    if isinstance(weight, list): weight = weight[0] if weight else 1.0
                    try: node_loras[str(l_name)] = float(weight)
                    except ValueError: node_loras[str(l_name)] = 1.0
                    
        # 4. Fallback for any other custom node
        if not node_loras:
            for k, v in inputs.items():
                if isinstance(v, str) and any(ext in v.lower() for ext in [".safetensors", ".pt", ".ckpt", ".bin"]):
                    weight = 1.0
                    for k2, v2 in inputs.items():
                        if isinstance(v2, (int, float)) and not isinstance(v2, bool):
                            weight = float(v2)
                            break
                    node_loras[str(v)] = weight
                    
        for name, weight in node_loras.items():
            loras.append({"name": name, "weight": weight})
            
    return loras

def extract_loras_workflow(data: dict) -> List[Dict[str, Any]]:
    """Extracts LoRAs from ComfyUI 'workflow' format (widgets_values)."""
    loras = []
    nodes = data.get("nodes", [])
    if not isinstance(nodes, list): return loras
    
    for node in nodes:
        if not isinstance(node, dict): continue
        node_type = node.get("type", "")
        wv = node.get("widgets_values", [])
        
        is_lora_node = "lora" in node_type.lower()
        if not is_lora_node: continue
            
        if not wv or not isinstance(wv, list): continue
        
        node_loras = {}
        
        # rgthree Lora Loader Stack / Power Loader in UI format
        # Usually alternates: lora_name, strength, lora_name, strength...
        if "stack" in node_type.lower() or "power" in node_type.lower() or "rgthree" in node_type.lower():
            i = 0
            while i < len(wv):
                val = wv[i]
                if isinstance(val, str) and val.lower() != "none" and any(ext in val.lower() for ext in [".safetensors", ".pt", ".ckpt", ".bin"]):
                    lora_name = val
                    weight = 1.0
                    if i + 1 < len(wv) and isinstance(wv[i+1], (int, float)) and not isinstance(wv[i+1], bool):
                        weight = float(wv[i+1])
                        i += 2
                    else:
                        i += 1
                    node_loras[lora_name] = weight
                else:
                    i += 1
        else:
            # Standard LoraLoader
            lora_name = None
            weight = 1.0
            for val in wv:
                if isinstance(val, str) and any(ext in val.lower() for ext in [".safetensors", ".pt", ".ckpt", ".bin"]):
                    lora_name = val
                    break
            if lora_name:
                found_name = False
                for val in wv:
                    if val == lora_name:
                        found_name = True
                        continue
                    if found_name and isinstance(val, (int, float)) and not isinstance(val, bool):
                        weight = float(val)
                        break
                node_loras[lora_name] = weight
                
        for name, weight in node_loras.items():
            loras.append({"name": name, "weight": weight})
            
    return loras

def process_file(img_path: Path) -> Tuple[Path, List[Dict[str, Any]], bool]:
    """Processes a single image file to extract LoRAs, preventing duplicates."""
    dtype, data = get_comfy_data(img_path)
    if not data: return img_path, [], False
    
    loras = []
    
    if dtype == "combined" and isinstance(data, dict):
        if "prompt" in data and data["prompt"]:
            loras = extract_loras_prompt(data["prompt"])
        if not loras and "workflow" in data and data["workflow"]:
            loras = extract_loras_workflow(data["workflow"])
    elif dtype == "prompt":
        loras = extract_loras_prompt(data)
    elif dtype == "workflow":
        loras = extract_loras_workflow(data)
        
    if not loras and isinstance(data, dict):
        loras.extend(extract_loras_prompt(data))
        if not loras:
            loras.extend(extract_loras_workflow(data))
        
    unique_loras = {}
    for l in loras:
        unique_loras[l["name"]] = l["weight"]
        
    final_loras = [{"name": k, "weight": v} for k, v in unique_loras.items()]
        
    return img_path, final_loras, True

# ============================================================================
# MAIN LOGIC
# ============================================================================
def gather_files(input_path: Path, recursive: bool) -> List[Path]:
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    if input_path.is_file():
        return [input_path] if input_path.suffix.lower() in exts else []
    if recursive:
        return sorted([f for f in input_path.rglob("*") if f.is_file() and f.suffix.lower() in exts])
    return sorted([f for f in input_path.iterdir() if f.is_file() and f.suffix.lower() in exts])

def parse_args():
    p = argparse.ArgumentParser(description="Analyze ComfyUI LoRA distribution in a folder of images.")
    p.add_argument("input", type=Path, help="Input folder or file")
    p.add_argument("-o", "--output", type=Path, default=None, help="Output .txt file path")
    p.add_argument("--no-recursive", action="store_true", help="Disable recursive scanning")
    p.add_argument("-j", "--jobs", type=int, default=16, help="Parallel workers")
    p.add_argument("--debug", type=str, default=None, help="Path to a single image to print raw metadata debug info")
    return p.parse_args()

def main():
    args = parse_args()
    
    if args.debug:
        debug_path = Path(args.debug).resolve()
        if debug_path.exists():
            dtype, data = get_comfy_data(debug_path)
            print(f"Detected format: {dtype}")
            print("Raw Data:")
            print(json.dumps(data, indent=2) if data else "None")
            if data:
                loras = extract_loras_prompt(data) if dtype == "prompt" else extract_loras_workflow(data)
                print("Extracted LoRAs:")
                print(json.dumps(loras, indent=2))
        else:
            print(f"Debug file not found: {debug_path}")
        sys.exit(0)

    input_path = args.input.resolve()
    if not input_path.exists():
        print(f"Error: Input path '{input_path}' does not exist.")
        sys.exit(1)
        
    output_path = args.output.resolve() if args.output else (input_path.parent if input_path.is_file() else input_path) / "lora_stats.txt"
    
    files = gather_files(input_path, not args.no_recursive)
    if not files:
        print("No supported images found.")
        sys.exit(0)
        
    print(f"Found {len(files)} images. Analyzing...")
    
    combinations = defaultdict(int)
    individual = defaultdict(lambda: {"count": 0, "weights": []})
    
    total_images = 0
    images_with_loras = 0
    images_no_metadata = 0
    
    workers = min(args.jobs, os.cpu_count() * 2 or 16)
    
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process_file, f): f for f in files}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Extracting LoRas"):
            img_path, loras, success = future.result()
            total_images += 1
            
            if not success:
                images_no_metadata += 1
                continue
                
            if not loras: continue
                
            images_with_loras += 1
            
            loras_sorted = sorted(loras, key=lambda x: x["name"])
            key_parts = [f"{l['name']}:{l['weight']:.2f}" for l in loras_sorted]
            comb_key = ", ".join(key_parts)
            combinations[comb_key] += 1
            
            for l in loras:
                individual[l["name"]]["count"] += 1
                individual[l["name"]]["weights"].append(l["weight"])

    lines = []
    lines.append("="*80)
    lines.append("COMFYUI LORA DISTRIBUTION ANALYSIS")
    lines.append("="*80)
    lines.append(f"Total Images Analyzed: {total_images}")
    lines.append(f"Images with LoRAs:    {images_with_loras}")
    lines.append(f"Images without LoRAs:  {total_images - images_with_loras}")
    lines.append(f"No Metadata Found:     {images_no_metadata}")
    lines.append("="*80)
    
    lines.append("\n--- COMBINATION STATISTICS (Grouped by exact LoRAs + Weights used) ---")
    sorted_combs = sorted(combinations.items(), key=lambda item: item[1], reverse=True)
    
    lines.append(f"{'Rank':<6} {'Count':<8} {'Percentage':<12} {'Combination'}")
    lines.append("-"*80)
    for i, (k, v) in enumerate(sorted_combs[:30]):
        pct = (v / images_with_loras) * 100 if images_with_loras > 0 else 0
        lines.append(f"{i+1:<6} {v:<8} {pct:>6.2f}%      {k}")
        
    lines.append("\n--- INDIVIDUAL LORA STATISTICS ---")
    sorted_ind = sorted(individual.items(), key=lambda item: item[1]["count"], reverse=True)
    
    lines.append(f"{'Rank':<6} {'LoRA Name':<45} {'Count':<8} {'Avg W':<8} {'Min W':<8} {'Max W':<8}")
    lines.append("-"*80)
    for i, (k, v) in enumerate(sorted_ind[:30]):
        avg_w = sum(v["weights"]) / len(v["weights"])
        lines.append(f"{i+1:<6} {k:<45} {v['count']:<8} {avg_w:>6.2f}  {min(v['weights']):>6.2f}  {max(v['weights']):>6.2f}")
        
    report = "\n".join(lines)
    print("\n" + report)
    
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nReport saved to: {output_path}")
    except Exception as e:
        print(f"\nFailed to save report: {e}")

if __name__ == "__main__":
    main()