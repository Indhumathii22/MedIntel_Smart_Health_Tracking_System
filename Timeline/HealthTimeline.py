import json
import os
from datetime import datetime
from typing import List, Dict, Any, Optional
import easyocr
import cv2
import re

class HealthTimelineManager:
    
    def __init__(self, documents_file: str = 'documents1.json'):
        self.documents_file = documents_file
        self.documents = []
        self.ocr_reader = None
        self.load_documents()
    
    def load_documents(self) -> List[Dict[str, Any]]:
        """Load documents from JSON file"""
        try:
            if os.path.exists(self.documents_file):
                with open(self.documents_file, 'r') as f:
                    self.documents = json.load(f)
            return self.documents
        except Exception as e:
            print(f"Error loading documents: {e}")
            return []
    
    def save_documents(self) -> bool:
        """Save documents to JSON file"""
        try:
            with open(self.documents_file, 'w') as f:
                json.dump(self.documents, f, indent=4)
            return True
        except Exception as e:
            print(f"Error saving documents: {e}")
            return False
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get all documents"""
        return self.documents
    
    def filter_documents_by_month(self, month: int) -> List[Dict[str, Any]]:
        """Filter documents by month (1-12)"""
        filtered = []
        for doc in self.documents:
            doc_date = datetime.fromisoformat(doc['uploaded_at'].replace('Z', '+00:00'))
            if doc_date.month == month:
                filtered.append(doc)
        return filtered
    
    def filter_documents_by_year(self, year: int) -> List[Dict[str, Any]]:
        """Filter documents by year"""
        filtered = []
        for doc in self.documents:
            doc_date = datetime.fromisoformat(doc['uploaded_at'].replace('Z', '+00:00'))
            if doc_date.year == year:
                filtered.append(doc)
        return filtered
    
    def filter_documents(self, month: Optional[int] = None, year: Optional[int] = None) -> List[Dict[str, Any]]:
        """Filter documents by month and/or year"""
        filtered = self.documents.copy()
        
        if month:
            filtered = [doc for doc in filtered 
                       if datetime.fromisoformat(doc['uploaded_at'].replace('Z', '+00:00')).month == month]
        
        if year:
            filtered = [doc for doc in filtered 
                       if datetime.fromisoformat(doc['uploaded_at'].replace('Z', '+00:00')).year == year]
        
        # Sort by date (newest first)
        filtered.sort(key=lambda x: datetime.fromisoformat(x['uploaded_at'].replace('Z', '+00:00')), reverse=True)
        return filtered
    
    def get_unique_months(self) -> List[int]:
        """Get unique months from all documents"""
        months = set()
        for doc in self.documents:
            doc_date = datetime.fromisoformat(doc['uploaded_at'].replace('Z', '+00:00'))
            months.add(doc_date.month)
        return sorted(list(months))
    
    def get_unique_years(self) -> List[int]:
        """Get unique years from all documents"""
        years = set()
        for doc in self.documents:
            doc_date = datetime.fromisoformat(doc['uploaded_at'].replace('Z', '+00:00'))
            years.add(doc_date.year)
        return sorted(list(years), reverse=True)
    
    def get_month_name(self, month_num: int) -> str:
        """Convert month number to name"""
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
        return months[month_num - 1] if 1 <= month_num <= 12 else ''
    
    def get_report_type(self, file_name: str, report_type: Optional[str] = None) -> str:
        """Determine report type from filename or provided type"""
        if report_type:
            return report_type
        
        file_lower = file_name.lower()
        if 'ct' in file_lower:
            return 'CT Scan Report'
        elif 'prescription' in file_lower:
            return 'Prescription'
        elif 'blood' in file_lower:
            return 'Blood Test Report'
        elif 'xray' in file_lower or 'x-ray' in file_lower:
            return 'X-Ray Report'
        elif 'mri' in file_lower:
            return 'MRI Report'
        elif 'lab' in file_lower:
            return 'Lab Report'
        else:
            return 'Medical Report'
    
    def format_date(self, date_string: str) -> str:
        """Format date string for display"""
        try:
            date = datetime.fromisoformat(date_string.replace('Z', '+00:00'))
            return date.strftime('%B %d, %Y at %I:%M %p')
        except:
            return date_string
    
    def initialize_ocr(self):
        """Initialize OCR reader"""
        if not self.ocr_reader:
            self.ocr_reader = easyocr.Reader(['en'])
    
    def process_medical_image(self, image_path: str) -> Dict[str, Any]:
        """Process medical image with OCR and extract information"""
        self.initialize_ocr()
        
        try:
            # Preprocessing
            image = cv2.imread(image_path)
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            denoised = cv2.medianBlur(thresh, 3)
            
            # OCR Extraction
            result = self.ocr_reader.readtext(denoised)
            text = "\n".join([res[1] for res in result])
            
            # Extract Medicine Details
            med_lines = [line for line in text.split('\n') 
                        if re.search(r'\d+\s*(mg|ml|tablet|syrup)', line.lower())]
            
            instr_lines = [line for line in text.split('\n') 
                          if re.search(r'\b(take|before food|after food|once daily|twice daily)\b', line.lower())]
            
            medicine_info = {
                "medicines": med_lines,
                "instructions": instr_lines
            }
            
            return {
                "text": text,
                "medicine_info": medicine_info,
                "processed": True
            }
            
        except Exception as e:
            print(f"Error processing image: {e}")
            return {
                "text": "Error processing image",
                "medicine_info": {"medicines": [], "instructions": []},
                "processed": False
            }
    
    def add_new_report(self, file_name: str, report_type: str = "Medical Report", 
                      additional_notes: str = "", image_path: Optional[str] = None) -> bool:
        """Add new medical report to timeline"""
        try:
            # Process image if provided
            if image_path and os.path.exists(image_path):
                processed_data = self.process_medical_image(image_path)
                text = processed_data["text"]
                medicine_info = processed_data["medicine_info"]
            else:
                text = additional_notes or "Document uploaded and processed"
                medicine_info = {"medicines": [], "instructions": []}
            
            new_document = {
                "file_name": file_name,
                "description": report_type,
                "uploaded_at": datetime.now().isoformat(),
                "text": text,
                "medicine_info": medicine_info
            }
            
            # Add to beginning of list (newest first)
            self.documents.insert(0, new_document)
            
            # Save to file
            return self.save_documents()
            
        except Exception as e:
            print(f"Error adding new report: {e}")
            return False
    
    def delete_report(self, index: int) -> bool:
        """Delete report by index"""
        try:
            if 0 <= index < len(self.documents):
                self.documents.pop(index)
                return self.save_documents()
            return False
        except Exception as e:
            print(f"Error deleting report: {e}")
            return False
    
    def update_report(self, index: int, updated_data: Dict[str, Any]) -> bool:
        """Update existing report"""
        try:
            if 0 <= index < len(self.documents):
                self.documents[index].update(updated_data)
                return self.save_documents()
            return False
        except Exception as e:
            print(f"Error updating report: {e}")
            return False
    
    def get_report_statistics(self) -> Dict[str, Any]:
        """Get statistics about reports"""
        total_reports = len(self.documents)
        report_types = {}
        
        for doc in self.documents:
            report_type = self.get_report_type(doc['file_name'], doc.get('description'))
            report_types[report_type] = report_types.get(report_type, 0) + 1
        
        return {
            "total_reports": total_reports,
            "report_types": report_types,
            "unique_months": len(self.get_unique_months()),
            "unique_years": len(self.get_unique_years())
        }
    
    def export_to_json(self, output_file: str) -> bool:
        """Export documents to a different JSON file"""
        try:
            with open(output_file, 'w') as f:
                json.dump(self.documents, f, indent=4)
            return True
        except Exception as e:
            print(f"Error exporting to JSON: {e}")
            return False

# Example usage and API endpoints for Flask/FastAPI integration
def create_flask_routes(app, health_manager: HealthTimelineManager):
    """Create Flask routes for the health timeline API"""
    
    @app.route('/api/documents', methods=['GET'])
    def get_documents():
        month = request.args.get('month', type=int)
        year = request.args.get('year', type=int)
        documents = health_manager.filter_documents(month, year)
        return json.dumps(documents)
    
    @app.route('/api/documents', methods=['POST'])
    def add_document():
        data = request.get_json()
        success = health_manager.add_new_report(
            data['file_name'],
            data.get('report_type', 'Medical Report'),
            data.get('additional_notes', ''),
            data.get('image_path')
        )
        return {'success': success}
    
    @app.route('/api/documents/<int:index>', methods=['DELETE'])
    def delete_document(index):
        success = health_manager.delete_report(index)
        return {'success': success}
    
    @app.route('/api/statistics', methods=['GET'])
    def get_statistics():
        stats = health_manager.get_report_statistics()
        return json.dumps(stats)

# Example usage
if __name__ == "__main__":
    # Initialize the health timeline manager
    health_timeline = HealthTimelineManager('documents1.json')
    
    # Example operations
    print("Total documents:", len(health_timeline.get_all_documents()))
    print("Unique years:", health_timeline.get_unique_years())
    print("Unique months:", health_timeline.get_unique_months())
    
    # Add a new report
    success = health_timeline.add_new_report(
        "new_blood_test.pdf",
        "Blood Test Report",
        "Complete blood count test results"
    )
    print("Added new report:", success)
    
    # Get statistics
    stats = health_timeline.get_report_statistics()
    print("Statistics:", stats)