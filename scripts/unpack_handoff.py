import zipfile
import os

ZIP_PATH = "Pre-Synthesis-RTL-Power-Estimation-Sprint2-Handoff.zip"
PREFIX = "Pre-Synthesis-RTL-Power-Estimation-Sprint2/"

# Files we must preserve from our local workspace (do not overwrite)
DO_NOT_OVERWRITE = {
    "IEEE_CONFERENCE_PAPER.tex",
    "IEEE_CONFERENCE_PAPER.md",
    "MidsemSubmission.pptx",
    "MidsemSubmission_clean.pptx",
    "MidsemSubmission_fixed.pptx",
    "ML_FOR_EEE_IEEE.pdf",
    "ML_FOR_EEE_IEEE_fixed.pdf",
    "ML_FOR_EEE_IEEE_perfect.pdf",
    "ML_FOR_EEE_IEEE_updated.pdf",
    "fixed_ref8_text.txt",
    "references_clean.tex",
    "references_extracted.txt",
}

def unpack():
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        extracted_count = 0
        skipped_count = 0
        for member in z.namelist():
            if not member.startswith(PREFIX) or member.endswith("/"):
                continue
            rel_path = member[len(PREFIX):]
            if rel_path in DO_NOT_OVERWRITE:
                skipped_count += 1
                continue
            
            target_path = os.path.join(".", rel_path.replace("/", os.sep))
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            with open(target_path, "wb") as f:
                f.write(z.read(member))
            extracted_count += 1
            if extracted_count % 1000 == 0:
                print(f"Extracted {extracted_count} files...")
                
        print(f"Done! Successfully extracted {extracted_count} files, skipped {skipped_count} protected files.")

if __name__ == "__main__":
    unpack()

