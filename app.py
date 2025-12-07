from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import io
from PIL import Image
import os
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global variables
model = None
class_names = ['PET', 'HDPE', 'PVC', 'PP', 'OTHERS']

def load_plastic_model():
    """Load the trained model"""
    global model
    try:
        # Try to load from models directory
        model_path = 'models/plastic_classifier_final.h5'
        
        if not os.path.exists(model_path):
            # Look for any .h5 file in models directory
            model_files = [f for f in os.listdir('../models') if f.endswith('.h5')]
            if model_files:
                model_path = os.path.join('../models', model_files[0])
                logger.info(f"Using model: {model_path}")
            else:
                logger.error("No model files found!")
                return False
        
        logger.info(f"Loading model from: {model_path}")
        model = load_model(model_path)
        logger.info("✅ Model loaded successfully!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        model = None
        return False

def preprocess_image(img):
    """Preprocess image for model prediction"""
    try:
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize image to match model input
        img = img.resize((224, 224))
        
        # Convert to array and preprocess
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0  # Normalize to [0,1]
        
        return img_array
    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        raise

@app.route('/', methods=['GET'])
def home():
    """Home endpoint with API information"""
    return jsonify({
        'message': 'Plastic Classification API',
        'version': '1.0',
        'endpoints': {
            'GET /health': 'Check API health and model status',
            'POST /predict': 'Upload image for plastic classification',
            'GET /class_info/<plastic_type>': 'Get recycling information'
        },
        'supported_plastic_types': class_names
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    model_status = "loaded" if model is not None else "not loaded"
    return jsonify({
        'status': 'healthy', 
        'model_loaded': model is not None,
        'model_status': model_status,
        'supported_classes': class_names
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint - accepts image and returns plastic type"""
    try:
        # Check if model is loaded
        if model is None:
            logger.error("Model not loaded")
            return jsonify({'error': 'Model not loaded. Please check server logs.'}), 500
        
        # Check if image file is present
        if 'file' not in request.files:
            logger.error("No file provided in request")
            return jsonify({'error': 'No file provided. Please upload an image.'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            logger.error("Empty filename")
            return jsonify({'error': 'No file selected'}), 400
        
        # Validate file type
        allowed_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext not in allowed_extensions:
            logger.error(f"Invalid file type: {file_ext}")
            return jsonify({
                'error': f'Invalid file type. Allowed types: {list(allowed_extensions)}'
            }), 400
        
        logger.info(f"Processing image: {file.filename}")
        
        # Read and preprocess image
        img_bytes = file.read()
        if len(img_bytes) == 0:
            return jsonify({'error': 'Empty file'}), 400
            
        img = Image.open(io.BytesIO(img_bytes))
        processed_image = preprocess_image(img)
        
        # Make prediction
        logger.info("Running model prediction...")
        predictions = model.predict(processed_image)
        predicted_class_idx = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class_idx])
        
        # Get class name
        predicted_class = class_names[predicted_class_idx]
        
        # Prepare detailed response
        response = {
            'plastic_type': predicted_class,
            'confidence': round(confidence, 4),
            'all_predictions': {
                class_names[i]: float(predictions[0][i]) 
                for i in range(len(class_names))
            },
            'message': f'Detected as {predicted_class} with {confidence:.2%} confidence'
        }
        
        logger.info(f"Prediction: {predicted_class} (confidence: {confidence:.4f})")
        return jsonify(response)
    
    except Exception as e:
        logger.error(f"Prediction error: {str(e)}")
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/class_info/<plastic_type>', methods=['GET'])
def get_class_info(plastic_type):
    """Get recycling information for plastic type"""
    plastic_type = plastic_type.upper()
    
    recycling_info = {
        'PET': {
            'name': 'Polyethylene Terephthalate',
            'recycling_code': '1',
            'common_uses': ['Water bottles', 'Soft drink bottles', 'Food containers'],
            'recycling_instructions': 'Rinse thoroughly, remove caps and labels. Flatten to save space.',
            'bin_color': 'Clear or Blue',
            'recycling_centers': ['Local recycling center', 'Supermarket collection points'],
            'environmental_impact': 'Highly recyclable, but avoid single-use when possible'
        },
        'HDPE': {
            'name': 'High-Density Polyethylene',
            'recycling_code': '2', 
            'common_uses': ['Milk jugs', 'Detergent bottles', 'Toys', 'Shopping bags'],
            'recycling_instructions': 'Rinse thoroughly, flatten if possible. Remove pumps from bottles.',
            'bin_color': 'Blue',
            'recycling_centers': ['Curbside recycling', 'Local waste management facilities'],
            'environmental_impact': 'Widely recycled, considered one of the safer plastics'
        },
        'PVC': {
            'name': 'Polyvinyl Chloride',
            'recycling_code': '3',
            'common_uses': ['Pipes', 'Credit cards', 'Blister packs', 'Shrink wrap'],
            'recycling_instructions': 'Check local guidelines - not all centers accept PVC. Do not burn.',
            'bin_color': 'Check locally',
            'recycling_centers': ['Specialized recycling centers only'],
            'environmental_impact': 'Difficult to recycle, can release toxic chemicals when burned'
        },
        'PP': {
            'name': 'Polypropylene',
            'recycling_code': '5',
            'common_uses': ['Yogurt containers', 'Bottle caps', 'Straws', 'Medicine bottles'],
            'recycling_instructions': 'Rinse thoroughly, check local guidelines. Separate caps from bottles.',
            'bin_color': 'Blue',
            'recycling_centers': ['Most recycling centers', 'Curbside pickup'],
            'environmental_impact': 'Recyclable in many areas, but check local facilities'
        },
        'OTHERS': {
            'name': 'Other Plastics',
            'recycling_code': '7',
            'common_uses': ['Various mixed plastics', 'CD cases', 'Sunglasses'],
            'recycling_instructions': 'Check local recycling guidelines carefully. When in doubt, throw it out.',
            'bin_color': 'Varies by location',
            'recycling_centers': ['Specialized facilities', 'Check local guidelines'],
            'environmental_impact': 'Mixed recycling status - check with local authorities'
        }
    }
    
    if plastic_type in recycling_info:
        logger.info(f"Providing info for: {plastic_type}")
        return jsonify(recycling_info[plastic_type])
    else:
        logger.warning(f"Unknown plastic type requested: {plastic_type}")
        return jsonify({
            'error': f'Plastic type "{plastic_type}" not found. Supported types: {class_names}'
        }), 404

if __name__ == '__main__':
    print("🚀 Starting Plastic Classification API...")
    print("📦 Loading plastic classification model...")
    
    # Ensure models directory exists
    os.makedirs('../models', exist_ok=True)
    
    # Load model
    model_loaded = load_plastic_model()
    
    if not model_loaded:
        print("❌ WARNING: Model failed to load. API will start but predictions will fail.")
        print("💡 Train a model first by running the notebooks!")
    
    print("✅ Flask server starting...")
    print("🌐 API available at: http://localhost:5000")
    print("📚 Endpoints:")
    print("   GET  /health - Check API status")
    print("   POST /predict - Classify plastic image")
    print("   GET  /class_info/<type> - Get recycling info")
    
    app.run(host='0.0.0.0', port=5000, debug=True)