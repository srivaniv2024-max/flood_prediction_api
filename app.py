from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os

app = Flask(__name__)
CORS(app)

# Load models
print("Loading models...")
scaler = joblib.load('scaler.pkl')
risk_model = joblib.load('risk_model.pkl')
loss_model = joblib.load('loss_model.pkl')
pop_model = joblib.load('population_model.pkl')
houses_model = joblib.load('houses_model.pkl')
print("Models loaded successfully!")

# State data
current_conditions = {
    'Maharashtra': {'rainfall': 245, 'river_level': 8.5, 'population_density': 3000, 'elevation': 150, 'dam_distance': 45, 'drainage_capacity': 55, 'flood_frequency': 6},
    'Kerala': {'rainfall': 312, 'river_level': 11.2, 'population_density': 2500, 'elevation': 85, 'dam_distance': 22, 'drainage_capacity': 48, 'flood_frequency': 9},
    'Bihar': {'rainfall': 198, 'river_level': 10.5, 'population_density': 2200, 'elevation': 45, 'dam_distance': 30, 'drainage_capacity': 42, 'flood_frequency': 8},
    'Assam': {'rainfall': 278, 'river_level': 12.0, 'population_density': 1800, 'elevation': 60, 'dam_distance': 35, 'drainage_capacity': 45, 'flood_frequency': 9},
    'West Bengal': {'rainfall': 186, 'river_level': 7.8, 'population_density': 2800, 'elevation': 70, 'dam_distance': 50, 'drainage_capacity': 52, 'flood_frequency': 6},
    'Tamil Nadu': {'rainfall': 223, 'river_level': 6.5, 'population_density': 2400, 'elevation': 120, 'dam_distance': 60, 'drainage_capacity': 58, 'flood_frequency': 5},
    'Gujarat': {'rainfall': 167, 'river_level': 5.2, 'population_density': 1900, 'elevation': 200, 'dam_distance': 70, 'drainage_capacity': 65, 'flood_frequency': 4},
    'Uttar Pradesh': {'rainfall': 154, 'river_level': 6.8, 'population_density': 2100, 'elevation': 110, 'dam_distance': 55, 'drainage_capacity': 60, 'flood_frequency': 5},
    'Odisha': {'rainfall': 289, 'river_level': 9.2, 'population_density': 1600, 'elevation': 95, 'dam_distance': 40, 'drainage_capacity': 50, 'flood_frequency': 7},
    'Karnataka': {'rainfall': 201, 'river_level': 7.1, 'population_density': 2000, 'elevation': 180, 'dam_distance': 65, 'drainage_capacity': 62, 'flood_frequency': 4}
}

def predict_flood(rainfall, river_level, pop_density, elevation, dam_dist, drainage, freq):
    X = np.array([[rainfall, river_level, pop_density, elevation, dam_dist, drainage, freq]])
    X_scaled = scaler.transform(X)
    
    risk_score = float(risk_model.predict(X_scaled)[0])
    total_loss = float(loss_model.predict(X_scaled)[0])
    affected_pop = int(pop_model.predict(X_scaled)[0])
    houses = int(houses_model.predict(X_scaled)[0])
    
    if risk_score >= 75: risk_level = "Very High"
    elif risk_score >= 50: risk_level = "High"
    elif risk_score >= 25: risk_level = "Medium"
    else: risk_level = "Low"
    
    return {
        'risk_score': round(risk_score, 2),
        'risk_level': risk_level,
        'total_loss_cr': round(total_loss, 2),
        'residential_loss_cr': round(total_loss * 0.40, 2),
        'agricultural_loss_cr': round(total_loss * 0.30, 2),
        'infrastructure_loss_cr': round(total_loss * 0.20, 2),
        'commercial_loss_cr': round(total_loss * 0.10, 2),
        'affected_population': affected_pop,
        'houses_damaged': houses
    }

@app.route('/')
def home():
    return jsonify({
        'status': 'online',
        'message': 'Flood Prediction API - India',
        'version': '1.0',
        'endpoints': {
            '/health': 'GET - Health check',
            '/predict': 'POST - Custom prediction',
            '/state-data/<state>': 'GET - State data',
            '/all-states': 'GET - All states'
        }
    })

@app.route('/health')
def health():
    return jsonify({'status': 'healthy', 'models_loaded': True})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        result = predict_flood(
            data.get('rainfall'), data.get('river_level'),
            data.get('population_density'), data.get('terrain_elevation'),
            data.get('dam_distance', 50), data.get('drainage_capacity', 60),
            data.get('flood_frequency', 5)
        )
        return jsonify({'success': True, 'predictions': result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/state-data/<state>')
def get_state_data(state):
    try:
        if state not in current_conditions:
            return jsonify({'success': False, 'error': 'State not found'}), 404
        
        c = current_conditions[state]
        pred = predict_flood(c['rainfall'], c['river_level'], c['population_density'],
                           c['elevation'], c['dam_distance'], c['drainage_capacity'], c['flood_frequency'])
        
        return jsonify({'success': True, 'state': state, 'current_conditions': c, 'predictions': pred})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/all-states')
def get_all_states():
    try:
        results = {}
        for state, c in current_conditions.items():
            pred = predict_flood(c['rainfall'], c['river_level'], c['population_density'],
                               c['elevation'], c['dam_distance'], c['drainage_capacity'], c['flood_frequency'])
            results[state] = {
                'rainfall': c['rainfall'],
                'risk_level': pred['risk_level'],
                'risk_score': pred['risk_score'],
                'total_loss_cr': pred['total_loss_cr'],
                'affected_population': pred['affected_population']
            }
        return jsonify({'success': True, 'states': results})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port)
