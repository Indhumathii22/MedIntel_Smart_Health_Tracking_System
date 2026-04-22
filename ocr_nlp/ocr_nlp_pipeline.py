import os
import json
from PIL import Image
import spacy
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

# Paths to datasets
IMAGE_FOLDERS = {
    "handwritten_prescriptions": r"C:\Users\A Indhumathi\OneDrive\Documents\Trinity\data\handwritten_prescriptions",
    "lab_reports": r"C:\Users\A Indhumathi\OneDrive\Documents\Trinity\data\lab_reports"
}
OUTPUT_FILE = r"C:\Users\A Indhumathi\OneDrive\Documents\Trinity\ocr_nlp\prescription_metadata.json"

# Load NLP model
nlp = spacy.load("en_core_web_sm")

# Keywords (expand as needed)
SYMPTOM_KEYWORDS = ["fever", "cough", "headache", "pain", "fatigue", "dizziness"]
DISEASE_KEYWORDS = ["diabetes", "hypertension", "asthma", "flu", "infection", "cold"]

# Load TrOCR model + processor
print("Loading TrOCR model (this may take a few seconds)...")
processor = TrOCRProcessor.from_pretrained("microsoft/trocr-base-handwritten")
model = VisionEncoderDecoderModel.from_pretrained("microsoft/trocr-base-handwritten")

# Function to run OCR with TrOCR
def extract_text_with_trocr(image_path):
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    generated_ids = model.generate(pixel_values)
    text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return text

metadata_list = []

# Loop through folders
for folder_name, folder_path in IMAGE_FOLDERS.items():
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(folder_path, filename)

            # OCR extraction
            extracted_text = extract_text_with_trocr(img_path)

            # NLP processing
            doc = nlp(extracted_text.lower())

            # Extract symptoms/diseases by keyword matching
            symptoms_found = [word for word in SYMPTOM_KEYWORDS if word in extracted_text.lower()]
            diseases_found = [word for word in DISEASE_KEYWORDS if word in extracted_text.lower()]

            # Save metadata
            metadata_list.append({
                "filename": filename,
                "folder": folder_name,
                "text": extracted_text,
                "symptoms": symptoms_found,
                "diseases": diseases_found
            })

# Save all metadata to JSON
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(metadata_list, f, indent=4, ensure_ascii=False)

print(f"✅ Metadata extracted for {len(metadata_list)} documents!")
