import os
import zipfile
import shutil

def create_team_zip():
    base_dir = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    zip_path = os.path.join(base_dir, "Pre-Synthesis-RTL-Power-Estimation-Team-Bundle.zip")
    
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print(f"Removed existing zip: {zip_path}")
        
    print(f"Packaging repository from: {base_dir}")
    print(f"Target zip: {zip_path}")
    
    # Files to include
    include_files = [
        "TEAM_SETUP_GUIDE.md",
        "SPRINT_2_PLAN.md",
        "IEEE_CONFERENCE_PAPER.tex",
        "IEEE_CONFERENCE_PAPER.md",
        "MIDSEM_PRESENTATION_UPDATE.md",
        "PROGRESS_TRACKER.md",
        "TECHNICAL_SPECIFICATIONS.md",
        "MIDTERM_COMPREHENSIVE_REPORT.md",
        "MIDSEM_REPORT_CHANGELOG.md",
        "README.md",
        "experiments.csv",
        "requirements.txt",
        "presentation_dialogues.md",
        "ppt.pdf",
    ]
    
    # Directories to include
    include_dirs = [
        ("scripts", "scripts"),
        ("src", "src"),
        ("data/processed", "data/processed")
    ]
    
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Add root files
        for fname in include_files:
            fpath = os.path.join(base_dir, fname)
            if os.path.exists(fpath):
                zipf.write(fpath, arcname=fname)
                print(f"  + Added file: {fname}")
            else:
                print(f"  ! Warning: {fname} not found")
                
        # Add directories
        for rel_src, rel_dest in include_dirs:
            full_src = os.path.join(base_dir, rel_src)
            if os.path.exists(full_src):
                for root, dirs, files in os.walk(full_src):
                    # Exclude __pycache__
                    dirs[:] = [d for d in dirs if d != "__pycache__"]
                    for file in files:
                        if file.endswith(".pyc"):
                            continue
                        file_path = os.path.join(root, file)
                        arcname = os.path.join(rel_dest, os.path.relpath(file_path, full_src))
                        zipf.write(file_path, arcname=arcname)
                        print(f"  + Added: {arcname}")
            else:
                print(f"  ! Warning: Directory {rel_src} not found")

    zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print("\n" + "="*50)
    print(f"Successfully created: {zip_path}")
    print(f"Total Archive Size: {zip_size_mb:.2f} MB")
    print("="*50)

if __name__ == "__main__":
    create_team_zip()
