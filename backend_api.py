from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import os
from werkzeug.utils import secure_filename
from datetime import datetime
sys.path.append(os.path.join(os.path.dirname(__file__), 'HealthTimeline'))
from HealthTimeline import HealthTimelineManager

app = Flask(__name__)
CORS(app)

# Configure upload settings
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize the health timeline manager
health_manager = HealthTimelineManager('documents1.json')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/api/documents', methods=['GET'])
def get_documents():
    try:
        month = request.args.get('month', type=int)
        year = request.args.get('year', type=int)
        documents = health_manager.filter_documents(month, year)
        return jsonify({
            'success': True,
            'documents': documents,
            'total': len(documents)
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/upload', methods=['POST'])
def upload_file():
    try:
        if 'file' not in request.files:
            return jsonify({'success': False, 'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'success': False, 'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Invalid file type'}), 400
            
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Get form data
        title = request.form.get('title', filename)
        doc_type = request.form.get('type', 'Medical Report')
        doctor = request.form.get('doctor', '')
        hospital = request.form.get('hospital', '')
        date = request.form.get('date', '')
        tags = request.form.get('tags', '')
        notes = request.form.get('notes', '')
        
        # Create detailed notes
        detailed_notes = f"Title: {title}"
        if doctor: detailed_notes += f". Doctor: {doctor}"
        if hospital: detailed_notes += f". Hospital: {hospital}"
        if date: detailed_notes += f". Date: {date}"
        if tags: detailed_notes += f". Tags: {tags}"
        if notes: detailed_notes += f". Notes: {notes}"
        
        # Process with OCR if it's an image
        image_path = filepath if filename.lower().endswith(('.png', '.jpg', '.jpeg')) else None
        
        # Add to health timeline
        success = health_manager.add_new_report(
            filename,
            doc_type,
            detailed_notes,
            image_path
        )
        
        if success:
            return jsonify({
                'success': True,
                'message': 'File uploaded successfully',
                'filename': filename
            })
        else:
            return jsonify({'success': False, 'error': 'Failed to process document'}), 500
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/filters', methods=['GET'])
def get_filter_options():
    try:
        months = health_manager.get_unique_months()
        years = health_manager.get_unique_years()
        return jsonify({
            'success': True,
            'months': months,
            'years': years
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000, host='0.0.0.0')