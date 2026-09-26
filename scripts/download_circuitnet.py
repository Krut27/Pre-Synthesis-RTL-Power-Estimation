import os
import sys
import zipfile
import requests
from tqdm import tqdm

URL = "https://huggingface.co/datasets/SKLP-EDA-LAB/CircuitNet3.0/resolve/main/circuitNetv3.zip"
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
ZIP_PATH = os.path.join(DATA_DIR, "circuitNetv3.zip")
EXTRACT_DIR = os.path.join(DATA_DIR, "circuitnet_raw")

def download_file(url, target_path):
    os.makedirs(os.path.dirname(target_path), exist_ok=True)
    headers = {}
    resume_byte_pos = 0

    if os.path.exists(target_path):
        resume_byte_pos = os.path.getsize(target_path)
        print(f"Existing file found ({resume_byte_pos / (1024*1024):.2f} MB). Checking if complete...")

    response = requests.get(url, stream=True, headers={"Range": f"bytes={resume_byte_pos}-"} if resume_byte_pos > 0 else {})
    
    if response.status_code == 416: # Range not satisfiable (already fully downloaded)
        print("File already completely downloaded.")
        return target_path
    
    total_size = int(response.headers.get('content-length', 0)) + resume_byte_pos
    
    if resume_byte_pos > 0 and response.status_code == 206:
        print(f"Resuming download from byte {resume_byte_pos}...")
        mode = 'ab'
    else:
        print(f"Starting fresh download of {total_size / (1024*1024):.2f} MB...")
        mode = 'wb'
        resume_byte_pos = 0

    with open(target_path, mode) as f, tqdm(
        desc="circuitNetv3.zip",
        initial=resume_byte_pos,
        total=total_size,
        unit='iB',
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for chunk in response.iter_content(chunk_size=1024 * 1024 * 2): # 2MB chunks
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))
                
    print(f"Download complete: {target_path} ({os.path.getsize(target_path) / (1024*1024):.2f} MB)")
    return target_path

def extract_archive(zip_path, extract_to):
    print(f"Extracting {zip_path} to {extract_to}...")
    os.makedirs(extract_to, exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        members = zip_ref.namelist()
        print(f"Total files in archive: {len(members)}")
        for member in tqdm(members, desc="Extracting"):
            zip_ref.extract(member, extract_to)
    print(f"Extraction finished successfully to {extract_to}")

if __name__ == "__main__":
    download_file(URL, ZIP_PATH)
    extract_archive(ZIP_PATH, EXTRACT_DIR)
