import json

# Load the JSON metadata generated from previous OCR/NLP step
with open(r"C:\Users\A Indhumathi\OneDrive\Documents\Trinity\ocr_nlp\prescription_metadata.json", "r") as f:
    documents = json.load(f)

def search_documents(query):
    query = query.lower()
    results = []

    for item in documents:
        if query in item.get("symptoms", []) or query in item.get("diseases", []):
            results.append(item)
    
    return results

# Example usage
user_input = input("Enter symptom/problem to search: ")
matches = search_documents(user_input)

print(f"\nFound {len(matches)} matching documents:\n")
for m in matches:
    print(f"Filename: {m['filename']}")
    print(f"Type/Folder: {m['folder']}")   # Shows 'handwritten_prescriptions' or 'lab_reports'
    print(f"Symptoms: {m['symptoms']}")
    print(f"Diseases: {m['diseases']}")
    print(f"Extracted Text: {m['text'][:100]}...")  # print first 100 chars
    print("-"*50)
