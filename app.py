from flask import Flask, render_template, request, jsonify, redirect, url_for, send_file
import os
from pathlib import Path

env_file = Path(__file__).resolve().with_name('.env')
if env_file.is_file():
    for env_line in env_file.read_text(encoding='utf-8').splitlines():
        env_line = env_line.strip()
        if env_line and not env_line.startswith('#') and '=' in env_line:
            env_key, env_value = env_line.split('=', 1)
            os.environ.setdefault(env_key.strip(), env_value.strip().strip('"\''))
from werkzeug.utils import secure_filename
from model import FurVisionModel
from cattle_model import CattleSkinModel
from bird_model import BirdDiseaseModel
from cat_model import CatSkinModel
from features import FurVisionFeatures  # NEW: Import features
from animal_model import AnimalConditionModel
from care_guides import get_scan_guide
from triage import QUESTION_KEYS, assess_urgency, rank_top_three
import tensorflow as tf
import io
import json
from datetime import datetime
import uuid
import re
from PIL import Image, ImageOps, UnidentifiedImageError

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SMARTVET_SECRET_KEY') or os.urandom(32)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif'}

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs('models', exist_ok=True)

# Initialize model and features
furvision_model = FurVisionModel()
furvision_features = FurVisionFeatures()  # NEW: Initialize features
animal_condition_model = None
cattle_skin_model = None
bird_disease_model = None
cat_skin_model = None

def active_cattle_model_path():
    return os.path.join('models', 'cattle_skin_model.keras')

def get_cattle_skin_model():
    """Load the cattle lesion model once after its training artifact exists."""
    global cattle_skin_model
    if cattle_skin_model is None:
        path = active_cattle_model_path()
        if not os.path.exists(path):
            raise RuntimeError('The cattle model is not trained yet. Run train_cattle_model.py first.')
        cattle_skin_model = CattleSkinModel()
        if not cattle_skin_model.load_model(path):
            cattle_skin_model = None
            raise RuntimeError('Could not load models/cattle_skin_model.keras.')
    return cattle_skin_model

def get_bird_disease_model():
    """Load the bird disease classifier once its separate weights exist."""
    global bird_disease_model
    if bird_disease_model is None:
        path = os.path.join('models', 'bird_disease_model.keras')
        if not os.path.exists(path):
            raise RuntimeError('The bird model is not trained yet. Run train_bird_model.py first.')
        bird_disease_model = BirdDiseaseModel()
        if not bird_disease_model.load_model(path):
            bird_disease_model = None
            raise RuntimeError('Could not load models/bird_disease_model.keras.')
    return bird_disease_model

def get_cat_skin_model():
    """Load the expanded experimental cat classifier for the combined scan page."""
    global cat_skin_model
    if cat_skin_model is None:
        path = os.path.join('models', 'cat_skin_five_class_expanded_candidate.keras')
        labels_path = os.path.join('models', 'cat_skin_five_class_expanded_labels.json')
        if not os.path.exists(path) or not os.path.exists(labels_path):
            raise RuntimeError('The expanded cat model or its label file is missing.')
        with open(labels_path, 'r', encoding='utf-8') as label_file:
            labels = json.load(label_file).get('class_order', [])
        if labels != CatSkinModel.CLASS_NAMES:
            raise RuntimeError('The expanded cat model labels do not match the configured cat categories.')
        cat_skin_model = CatSkinModel()
        if not cat_skin_model.load_model(path):
            cat_skin_model = None
            raise RuntimeError('Could not load models/cat_skin_five_class_expanded_candidate.keras.')
    return cat_skin_model

def get_animal_condition_model():
    """Load the tabular similar-case model once, using the bundled CSV."""
    global animal_condition_model
    if animal_condition_model is None:
        data_path = os.path.join(os.path.dirname(__file__), 'data', 'animal_disease_data.csv')
        animal_condition_model = AnimalConditionModel(data_path)
    return animal_condition_model

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def active_model_path():
    """Prefer a newly fine-tuned model while retaining the bundled-model fallback."""
    improved = os.path.join('models', 'furvision_model_improved.keras')
    bundled = os.path.join('models', 'furvision_model.h5')
    return improved if os.path.exists(improved) else bundled

def ensure_model_loaded():
    if furvision_model.model is None:
        path = active_model_path()
        if not os.path.exists(path) or not furvision_model.load_model(path):
            raise RuntimeError('Could not load the FurVision model. Check the model file in the models folder.')

def analyze_image(filepath):
    ensure_model_loaded()
    prediction, confidence, class_scores = furvision_model.predict_all(filepath)
    if prediction == 'Invalid':
        return prediction, confidence, class_scores, None
    heatmap_name = f"gradcam_{uuid.uuid4().hex}.jpg"
    heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_name)
    try:
        furvision_model.generate_gradcam(filepath, heatmap_path)
    except Exception as exc:
        app.logger.warning('Grad-CAM generation failed: %s', exc)
        heatmap_name = None
    return prediction, confidence, class_scores, heatmap_name

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect', methods=['GET', 'POST'])
def detect():
    # Keep old links and bookmarks working while using the combined scan flow.
    return species_scan()

def _get_species_predictor(species):
    if species == 'dog':
        ensure_model_loaded()
        return furvision_model, furvision_model.get_disease_info
    if species == 'cattle':
        predictor = get_cattle_skin_model()
        return predictor, predictor.get_class_info
    if species == 'bird':
        predictor = get_bird_disease_model()
        return predictor, predictor.get_class_info
    predictor = get_cat_skin_model()
    return predictor, predictor.get_class_info

def _validate_scan_image(filepath):
    try:
        with Image.open(filepath) as source_image:
            source_image.verify()
        with Image.open(filepath) as source_image:
            checked_image = ImageOps.exif_transpose(source_image)
            image_width, image_height = checked_image.size
    except (UnidentifiedImageError, OSError, ValueError) as image_error:
        raise ValueError('That file is not a readable image. Please choose another photo.') from image_error
    if image_width < 180 or image_height < 180:
        raise ValueError('The photo is too small. Please use a clear image at least 180 × 180 pixels.')

def _scan_is_uncertain(confidence, scores):
    # These are interface nudges based on raw model scores, not calibrated probabilities.
    top_two_gap = scores[0]['score'] - scores[1]['score'] if len(scores) > 1 else 1.0
    return confidence < 0.50 or top_two_gap < 0.15

@app.route('/species-scan', methods=['GET', 'POST'])
def species_scan():
    cattle_ready = os.path.exists(active_cattle_model_path())
    bird_ready = os.path.exists(os.path.join('models', 'bird_disease_model.keras'))
    cat_model_path = os.path.join('models', 'cat_skin_five_class_expanded_candidate.keras')
    cat_labels_path = os.path.join('models', 'cat_skin_five_class_expanded_labels.json')
    cat_ready = os.path.exists(cat_model_path) and os.path.exists(cat_labels_path)
    species_options = [
        {'id': 'dog', 'name': 'Dog', 'ready': True, 'scope': 'Healthy, Mange, Ringworm, Skin Tumor, Ticks'},
        {'id': 'cattle', 'name': 'Cattle', 'ready': cattle_ready, 'scope': 'Healthy, Foot-and-mouth, Lumpy skin'},
        {'id': 'cat', 'name': 'Cat', 'ready': cat_ready, 'scope': 'Healthy, Dermatitis, Flea allergy, Ringworm, Scabies', 'status': 'Experimental · 66.1% held-out test accuracy' if cat_ready else 'Candidate model files not found'},
        {'id': 'bird', 'name': 'Bird', 'ready': bird_ready, 'scope': 'Healthy, Coccidiosis, Newcastle disease, Salmonellosis'},
    ]
    selected_species = request.form.get('species', 'dog') if request.method == 'POST' else 'dog'
    scan_action = request.form.get('scan_action', 'analyze') if request.method == 'POST' else 'analyze'
    symptom_answers = {
        key: request.form.get(key) == 'yes'
        for key in QUESTION_KEYS
    } if request.method == 'POST' else {key: None for key in QUESTION_KEYS}
    result = None
    error = None

    if request.method == 'POST':
        selected = next((item for item in species_options if item['id'] == selected_species), None)
        if selected is None:
            error = 'Choose a species from the list.'
        elif not selected['ready']:
            error = (
                'The expanded cat model is not available. Check that its candidate model and labels are in the models folder.'
                if selected_species == 'cat'
                else f"The {selected['name'].lower()} image model is still being prepared."
                if selected_species in {'cattle', 'bird'}
                else f"The {selected['name'].lower()} image model needs its own labeled image dataset first."
            )
        elif any(request.form.get(key) not in {'yes', 'no'} for key in QUESTION_KEYS):
            error = 'Answer all four symptom questions so SmartVet can show the safety triage.'
        elif scan_action == 'compare_angles' and request.form.get('angles_confirmed') != 'yes':
            error = 'Please confirm that the added photos show the same animal’s affected skin area.'
        elif scan_action == 'compare_angles' and not re.fullmatch(r'species_[a-f0-9]{32}\.(png|jpg|jpeg|gif)', request.form.get('original_image', ''), re.IGNORECASE):
            error = 'The original scan could not be found. Please start a new scan.'
        elif scan_action == 'compare_angles' and not 1 <= len([f for f in request.files.getlist('angle_files') if f and f.filename]) <= 2:
            error = 'Add one or two clear photos from different angles.'
        elif scan_action != 'compare_angles' and ('file' not in request.files or request.files['file'].filename == ''):
            error = 'Choose a photo to scan.'
        elif scan_action != 'compare_angles' and request.form.get('photo_confirmed') != 'yes':
            error = 'Please check the photo preview and confirm it shows the selected animal’s skin.'
        elif scan_action != 'compare_angles' and not allowed_file(request.files['file'].filename):
            error = 'Choose a JPG, PNG, JPEG, or GIF photo.'
        elif scan_action not in {'analyze', 'compare_angles'}:
            error = 'That scan action is not supported. Please start a new scan.'

        if error is None:
            try:
                image_records = []
                if scan_action == 'compare_angles':
                    original_image = request.form['original_image']
                    original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_image)
                    if not os.path.isfile(original_path):
                        raise ValueError('The original scan photo has expired. Please start a new scan.')
                    _validate_scan_image(original_path)
                    image_records.append({'filename': original_image, 'filepath': original_path})
                    for angle_file in [f for f in request.files.getlist('angle_files') if f and f.filename]:
                        if not allowed_file(angle_file.filename):
                            raise ValueError('Use JPG, PNG, JPEG, or GIF photos for the extra angles.')
                        extension = os.path.splitext(secure_filename(angle_file.filename))[1].lower() or '.jpg'
                        angle_name = f"species_{uuid.uuid4().hex}{extension}"
                        angle_path = os.path.join(app.config['UPLOAD_FOLDER'], angle_name)
                        angle_file.save(angle_path)
                        _validate_scan_image(angle_path)
                        image_records.append({'filename': angle_name, 'filepath': angle_path})
                else:
                    uploaded = request.files['file']
                    extension = os.path.splitext(secure_filename(uploaded.filename))[1].lower() or '.jpg'
                    filename = f"species_{uuid.uuid4().hex}{extension}"
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    uploaded.save(filepath)
                    _validate_scan_image(filepath)
                    image_records.append({'filename': filename, 'filepath': filepath})

                predictor, class_info = _get_species_predictor(selected_species)
                photo_results = []
                for image_record in image_records:
                    image_prediction, image_confidence, class_scores = predictor.predict_all(image_record['filepath'])
                    disease_candidates = [item for item in class_scores if item['name'] != 'Invalid']
                    fusion_scores = rank_top_three(selected_species, disease_candidates, symptom_answers)
                    prediction = 'Invalid' if image_prediction == 'Invalid' else fusion_scores[0]['name']
                    selected_image_score = next(
                        (item['score'] for item in class_scores if item['name'] == prediction),
                        image_confidence,
                    )
                    photo_results.append({
                        'filename': image_record['filename'],
                        'image_prediction': image_prediction,
                        'prediction': prediction,
                        'image_confidence': image_confidence * 100,
                        'confidence': selected_image_score * 100,
                        'class_scores': class_scores,
                        'fusion_scores': fusion_scores if image_prediction != 'Invalid' else [],
                    })

                prediction = photo_results[0]['prediction']
                image_prediction = photo_results[0]['image_prediction']
                confidence = photo_results[0]['confidence'] / 100
                image_confidence = photo_results[0]['image_confidence'] / 100
                class_scores = photo_results[0]['class_scores']
                disease_info = class_info(prediction)
                triage = assess_urgency(
                    selected_species, prediction, image_confidence, symptom_answers,
                    image_invalid=(image_prediction == 'Invalid'),
                )

                heatmap_name = None
                if prediction == image_prediction and prediction != 'Invalid':
                    heatmap_name = f"gradcam_{uuid.uuid4().hex}.jpg"
                    heatmap_path = os.path.join(app.config['UPLOAD_FOLDER'], heatmap_name)
                    try:
                        predictor.generate_gradcam(image_records[0]['filepath'], heatmap_path)
                    except Exception as exc:
                        app.logger.warning('Species scan Grad-CAM failed: %s', exc)
                        heatmap_name = None
                result = {
                    'prediction': prediction,
                    'confidence': confidence * 100,
                    'image_prediction': image_prediction,
                    'image_confidence': image_confidence * 100,
                    'class_scores': class_scores,
                    'fusion_scores': photo_results[0]['fusion_scores'],
                    'disease_info': disease_info,
                    'guide': get_scan_guide(selected_species, prediction),
                    'triage': triage,
                    'symptoms': symptom_answers,
                    'uploaded_image': image_records[0]['filename'],
                    'gradcam_image': heatmap_name,
                    'is_uncertain': scan_action == 'analyze' and _scan_is_uncertain(image_confidence, class_scores) and image_prediction != 'Invalid',
                    'photo_results': photo_results if scan_action == 'compare_angles' else [],
                    'photos_agree': len({photo['prediction'] for photo in photo_results}) == 1,
                }
            except Exception as exc:
                app.logger.exception('Species scan failed')
                error = f'Could not analyze that photo: {exc}'

    return render_template(
        'species_scan.html', species_options=species_options,
        selected_species=selected_species, symptom_answers=symptom_answers,
        result=result, error=error,
    )

# ========== NEW: VET RECOMMENDATIONS ROUTE ==========
@app.route('/find-vets', methods=['GET', 'POST'])
def find_vets():
    if request.method == 'POST':
        location = request.form.get('location', 'Mumbai')
        vets = furvision_features.find_nearby_vets(location)
        return render_template('vets.html', vets=vets, location=location)
    return render_template('vets.html', vets=None)

# ========== NEW: EXPORT PDF ROUTE ==========
@app.route('/export-pdf', methods=['POST'])
def export_pdf():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({'error': 'A scan summary is required.'}), 400

        species_catalog = {
            'dog': ('Dog', 'Healthy, Mange, Ringworm, Skin Tumor, Ticks, Invalid'),
            'cattle': ('Cattle', 'Healthy, Foot-and-mouth, Lumpy skin'),
            'cat': ('Cat', 'Healthy, Dermatitis, Flea allergy, Ringworm, Scabies'),
            'bird': ('Bird', 'Healthy, Coccidiosis, Newcastle disease, Salmonellosis'),
        }
        species_id = str(data.get('species', 'dog')).lower()
        if species_id not in species_catalog:
            return jsonify({'error': 'Choose a supported animal.'}), 400
        try:
            confidence = float(data.get('confidence', 0))
        except (TypeError, ValueError):
            return jsonify({'error': 'The scan score is invalid.'}), 400
        if not 0 <= confidence <= 100:
            return jsonify({'error': 'The scan score is outside the expected range.'}), 400

        image_name = str(data.get('image', ''))
        image_path = None
        if image_name:
            safe_name = secure_filename(image_name)
            if safe_name != image_name or image_name != os.path.basename(image_name):
                return jsonify({'error': 'The scan image name is invalid.'}), 400
            if os.path.splitext(image_name)[1].lower() not in {'.jpg', '.jpeg', '.png', '.gif'}:
                return jsonify({'error': 'The scan image type is not supported.'}), 400
            upload_root = os.path.realpath(app.config['UPLOAD_FOLDER'])
            candidate = os.path.realpath(os.path.join(upload_root, image_name))
            if os.path.commonpath([upload_root, candidate]) != upload_root or not os.path.isfile(candidate):
                return jsonify({'error': 'The scan image could not be found.'}), 404
            image_path = candidate

        species_name, model_scope = species_catalog[species_id]
        model_note = (
            'The dog model has an Invalid category, but its output may still be wrong. A photo result does not confirm a disease.'
            if species_id == 'dog' else
            'This species model has no Invalid photo category and may assign an unrelated image to one of its listed classes. Use only a relevant animal photo.'
        )
        triage_data = data.get('triage', {})
        if not isinstance(triage_data, dict) or triage_data.get('tier') not in {'red', 'yellow', 'green'}:
            return jsonify({'error': 'The urgency summary is invalid.'}), 400
        try:
            urgency_score = float(triage_data.get('score', 0))
        except (TypeError, ValueError):
            return jsonify({'error': 'The urgency score is invalid.'}), 400
        if not 0 <= urgency_score <= 1:
            return jsonify({'error': 'The urgency score is outside the expected range.'}), 400

        fusion_scores = data.get('fusion_scores', [])
        if not isinstance(fusion_scores, list) or len(fusion_scores) > 3:
            return jsonify({'error': 'The hybrid ranking summary is invalid.'}), 400
        allowed_labels = {label.strip() for label in model_scope.split(',')}
        safe_fusion_scores = []
        for item in fusion_scores:
            if not isinstance(item, dict) or str(item.get('name', '')) not in allowed_labels:
                return jsonify({'error': 'A hybrid ranking label is invalid.'}), 400
            try:
                components = [float(item.get(key, 0)) for key in ('image_score', 'symptom_match', 'final_score')]
            except (TypeError, ValueError):
                return jsonify({'error': 'A hybrid ranking score is invalid.'}), 400
            if any(value < 0 or value > 1 for value in components):
                return jsonify({'error': 'A hybrid ranking score is outside the expected range.'}), 400
            safe_fusion_scores.append({'name': str(item['name']), 'image_score': components[0], 'symptom_match': components[1], 'final_score': components[2]})

        symptom_data = data.get('symptoms', {})
        if not isinstance(symptom_data, dict) or any(not isinstance(symptom_data.get(key), bool) for key in QUESTION_KEYS):
            return jsonify({'error': 'The symptom answers are invalid.'}), 400
        symptom_summary = '; '.join(
            f"{key.upper()}: {'Yes' if symptom_data[key] else 'No'}" for key in QUESTION_KEYS
        )

        prediction_data = {
            'species': species_name,
            'prediction': str(data.get('prediction', 'Unknown'))[:80],
            'confidence': confidence,
            'scope': model_scope,
            'model_note': model_note,
            'triage': {
                'tier': triage_data['tier'],
                'score': urgency_score,
                'action': str(triage_data.get('action', 'Contact a veterinarian for advice.'))[:600],
            },
            'fusion_scores': safe_fusion_scores,
            'symptom_summary': symptom_summary,
        }
        pdf_buffer = furvision_features.export_to_pdf(prediction_data, image_path)
        return send_file(
            pdf_buffer,
            as_attachment=True,
            download_name=f"SmartVet_Care_Sheet_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mimetype='application/pdf'
        )
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# ========== NEW: SET REMINDER ROUTE ==========
@app.route('/set-reminder', methods=['GET', 'POST'])
def set_reminder():
    if request.method == 'POST':
        email = request.form.get('email')
        phone = request.form.get('phone')
        pet_name = request.form.get('pet_name')
        disease = request.form.get('disease')
        reminder_date = request.form.get('reminder_date')
        notes = request.form.get('notes')
        
        # For demo, just print
        print(f"\n=== Reminder Set ===")
        print(f"Pet: {pet_name}")
        print(f"Disease: {disease}")
        print(f"Date: {reminder_date}")
        print(f"Email: {email}")
        print(f"Phone: {phone}")
        print(f"Notes: {notes}")
        print("===================\n")
        
        return render_template('reminder_confirmation.html', 
                             pet_name=pet_name, 
                             disease=disease,
                             reminder_date=reminder_date)
    
    # GET request - show the form
    disease = request.args.get('disease', '')
    confidence = request.args.get('confidence', '')
    return render_template('set_reminder.html', 
                         disease=disease, 
                         confidence=confidence)

# ========== NEW: API ENDPOINT FOR VETS ==========
@app.route('/api/vets/<location>', methods=['GET'])
def api_vets(location):
    """API endpoint to get vet recommendations"""
    try:
        vets = furvision_features.find_nearby_vets(location)
        return jsonify({
            'success': True,
            'location': location,
            'vets': vets
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ========== NEW: API ENDPOINT FOR REMINDERS ==========
@app.route('/api/reminder', methods=['POST'])
def api_reminder():
    """API endpoint to set reminders"""
    try:
        data = request.json
        # For demo, just return success
        return jsonify({
            'success': True,
            'message': 'Reminder set successfully',
            'data': data
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/animal-health', methods=['GET', 'POST'])
def animal_health():
    try:
        predictor = get_animal_condition_model()
        options = predictor.form_options()
    except Exception as exc:
        app.logger.exception('Could not load the animal symptom dataset')
        return render_template('animal_health.html', error=f'Could not load the animal dataset: {exc}')

    result = None
    error = None
    form_values = request.form if request.method == 'POST' else {}
    if request.method == 'POST':
        try:
            result = predictor.predict_similar(request.form)
        except ValueError as exc:
            error = str(exc)
    return render_template(
        'animal_health.html',
        options=options,
        result=result,
        error=error,
        form_values=form_values,
    )

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file and allowed_file(file.filename):
        try:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            predicted_disease, confidence, class_scores, heatmap_name = analyze_image(filepath)
            disease_info = furvision_model.get_disease_info(predicted_disease)
            return jsonify({
                'prediction': predicted_disease,
                'confidence': confidence * 100,
                'class_scores': class_scores,
                'disease_info': disease_info,
                'gradcam_image': url_for('static', filename=f"uploads/{heatmap_name}") if heatmap_name else None
            })
                
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

@app.context_processor
def utility_processor():
    supports_invalid_class = (
        furvision_model.model is not None and furvision_model.model.output_shape[-1] == 6
    )
    return {'now': datetime.now, 'supports_invalid_class': supports_invalid_class}

if __name__ == '__main__':
    # Try to load pre-trained model
    model_path = active_model_path()
    if os.path.exists(model_path):
        furvision_model.load_model(model_path)
        print("Model loaded successfully!")
    else:
        print("Pre-trained model not found. Please train the model first.")
    
    # Print available routes for debugging
    print("\n=== FurVision Server Started ===")
    print("Available routes:")
    print("  /            - Home page")
    print("  /detect      - Disease detection")
    print("  /species-scan - Species-specific image screening")
    print("  /animal-health - All-animal symptom checker")
    print("  /find-vets   - Find nearby veterinarians")
    print("  /set-reminder- Set treatment reminders")
    print("  /about       - About page")
    print("  /export-pdf  - Export results as PDF")
    print("  /api/*       - API endpoints")
    print(f"\nServer running at: http://127.0.0.1:5000")
    print("================================\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
