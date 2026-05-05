from flask import Flask, request, jsonify, render_template_string
import joblib
import numpy as np
import os

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
    return response

# ---------------------------
# Load Models
# ---------------------------
health_model = joblib.load(os.path.join(BASE_DIR, "health_model.pkl"))
health_scaler = joblib.load(os.path.join(BASE_DIR, "health_scaler.pkl"))

risk_model = joblib.load(os.path.join(BASE_DIR, "risk_model.pkl"))

disease_model = joblib.load(os.path.join(BASE_DIR, "disease_model.pkl"))
disease_scaler = joblib.load(os.path.join(BASE_DIR, "disease_scaler.pkl"))
label_mapping = joblib.load(os.path.join(BASE_DIR, "label_mapping.pkl"))
label_mapping.setdefault(-1, "Unknown disease class")

# ---------------------------
# Vet Recommendation Function
# ---------------------------
def get_vets(city):
    vets = {
        "Delhi": ["Paws Pet Clinic", "Dog Care Center", "Happy Pets Vet"],
        "Gurgaon": ["Pet Wellness Clinic", "Animal Care Hub"],
        "Noida": ["Healthy Paws Clinic", "Pet Life Vet"]
    }
    return vets.get(city, ["No nearby vets found"])

# ---------------------------
# Vaccination Check
# ---------------------------
def check_vaccination(vaccinations):
    required = ["rabies", "distemper"]

    missing = []
    for v in required:
        if v not in vaccinations:
            missing.append(v)

    if missing:
        return f"⚠ Missing vaccinations: {', '.join(missing)}"
    else:
        return "✅ All essential vaccinations completed"

# ---------------------------
# Previous Disease Check
# ---------------------------
def analyze_history(history):
    if not history:
        return "No previous disease history"

    return f"Previous issues: {', '.join(history)}"

# ---------------------------
# Home Route / Frontend
# ---------------------------
@app.route("/", methods=["GET"])
def home():
    return render_template_string(r'''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>Pet Health Predictor</title>
    <style>
        body {
            font-family: Inter, system-ui, sans-serif;
            margin: 0;
            padding: 0;
            min-height: 100vh;
            background: radial-gradient(circle at 15% 18%, rgba(255, 205, 186, 0.24), transparent 20%),
                        radial-gradient(circle at 84% 15%, rgba(255, 221, 234, 0.23), transparent 18%),
                        linear-gradient(145deg, #fff5f1 0%, #fff8f0 45%, #f8f0e8 100%);
            color: #3f3540;
            overflow-x: hidden;
        }

        .background-shape {
            position: absolute;
            border-radius: 50%;
            filter: blur(40px);
            opacity: 0.68;
            animation: float 13s ease-in-out infinite;
            pointer-events: none;
        }

        .shape1 {
            width: 280px;
            height: 280px;
            top: -90px;
            left: -80px;
            background: rgba(255, 200, 183, 0.26);
        }

        .shape2 {
            width: 320px;
            height: 320px;
            top: 120px;
            right: -90px;
            background: rgba(255, 219, 229, 0.24);
            animation-delay: 2.5s;
        }

        .shape3 {
            width: 230px;
            height: 230px;
            bottom: -100px;
            left: 18%;
            background: rgba(247, 220, 206, 0.28);
            animation-duration: 14s;
        }

        .container {
            position: relative;
            max-width: 860px;
            margin: 56px auto 70px;
            padding: 48px;
            background: rgba(255, 250, 245, 0.98);
            backdrop-filter: blur(24px);
            border: 1px solid rgba(255, 233, 225, 0.88);
            border-radius: 42px;
            box-shadow: 0 42px 140px rgba(118, 87, 78, 0.14);
            overflow: hidden;
        }

        h1 {
            margin-top: 0;
            font-size: 3rem;
            letter-spacing: -0.05em;
            color: #3f3540;
        }

        h2 {
            margin: 0 0 16px;
            font-size: 1.7rem;
            letter-spacing: -0.03em;
            color: #4a3d4d;
        }

        label {
            display: block;
            margin: 16px 0 10px;
            font-weight: 700;
            color: #5e4b4e;
        }

        input,
        select,
        textarea {
            width: 100%;
            padding: 16px 18px;
            border: 1px solid rgba(188, 156, 143, 0.28);
            border-radius: 24px;
            background: rgba(255, 255, 255, 0.98);
            font-size: 1rem;
            color: #3d3236;
            box-shadow: inset 0 5px 20px rgba(118, 88, 78, 0.05);
            transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        }

        input:focus,
        select:focus,
        textarea:focus {
            outline: none;
            border-color: rgba(150, 120, 255, 0.8);
            transform: translateY(-1px);
            box-shadow: 0 22px 38px rgba(79, 92, 167, 0.14);
        }

        button,
        .secondary-button {
            margin-top: 22px;
            width: 100%;
            padding: 16px 20px;
            border: none;
            border-radius: 22px;
            font-size: 1.05rem;
            font-weight: 700;
            cursor: pointer;
            transition: transform 0.24s ease, box-shadow 0.24s ease, filter 0.24s ease;
        }

        button {
            background: linear-gradient(135deg, #f4b49b 0%, #f9d8e2 100%);
            color: #5d3a3d;
            box-shadow: 0 18px 40px rgba(179, 112, 96, 0.22);
        }

        button:hover {
            transform: translateY(-2px);
            box-shadow: 0 30px 64px rgba(179, 112, 96, 0.28);
            filter: saturate(1.08);
        }

        .secondary-button {
            background: rgba(255, 245, 241, 0.94);
            color: #5f4542;
            border: 1px solid rgba(191, 145, 132, 0.34);
            box-shadow: inset 0 0 0 rgba(191, 145, 132, 0);
        }

        .secondary-button:hover {
            transform: translateY(-1px);
            filter: brightness(1.02);
            box-shadow: inset 0 0 0 1px rgba(191, 145, 132, 0.28);
        }

        .row {
            display: grid;
            gap: 18px;
            grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
        }

        .result,
        #error {
            margin-top: 28px;
            padding: 30px;
            border-radius: 32px;
            background: rgba(255, 247, 243, 0.95);
            box-shadow: 0 28px 64px rgba(95, 71, 63, 0.1);
            border: 1px solid rgba(237, 200, 186, 0.54);
            animation: fadeIn 0.32s ease both;
            line-height: 1.75;
        }

        .result h2,
        .result p,
        .result ul {
            margin: 0;
        }

        .result ul {
            margin-top: 12px;
            padding-left: 20px;
        }

        .result li {
            margin-bottom: 8px;
        }

        #error {
            background: rgba(255, 244, 246, 0.96);
            color: #8b1f2d;
            border: 1px solid rgba(255, 120, 140, 0.18);
        }

        .hidden {
            display: none;
        }

        .note {
            color: #63494c;
            font-size: 1rem;
            margin-top: 10px;
            max-width: 700px;
        }

        @media (max-width: 640px) {
            .container {
                margin: 36px 16px 40px;
                padding: 28px 20px;
            }

            h1 {
                font-size: 2.3rem;
            }
        }

        @keyframes float {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-16px); }
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(14px); }
            to { opacity: 1; transform: translateY(0); }
        }
    </style>
</head>
<body>
    <div class="background-shape shape1"></div>
    <div class="background-shape shape2"></div>
    <div class="background-shape shape3"></div>
    <div class="container">
        <h1>Pet Health Predictor</h1>
        <p class="note">A gentle pet wellness studio for every furry friend — smart predictions with a soft, elegant feel. 🌸</p>
        <form id="predict-form">
            <label for="pet_name">Pet Name</label>
            <input id="pet_name" name="pet_name" placeholder="Buddy" required />

            <label for="pet_type">Pet Type</label>
            <select id="pet_type" name="pet_type">
                <option value="dog">Dog</option>
                <option value="cat">Cat</option>
            </select>

            <div class="row">
                <div>
                    <label for="age">Age (years)</label>
                    <input id="age" name="age" type="number" min="0" step="0.1" value="3" required />
                </div>
                <div>
                    <label for="weight">Weight (kg)</label>
                    <input id="weight" name="weight" type="number" min="0" step="0.1" value="10" required />
                </div>
                <div>
                    <label for="activity">Activity Level (1-10)</label>
                    <input id="activity" name="activity" type="number" min="1" max="10" value="5" required />
                </div>
            </div>

            <label for="city">City</label>
            <select id="city" name="city">
                <option value="Delhi">Delhi</option>
                <option value="Gurgaon">Gurgaon</option>
                <option value="Noida">Noida</option>
                <option value="Other">Other</option>
            </select>

            <label>Vaccinations</label>
            <div style="display: grid; gap: 8px;">
                <label><input type="checkbox" name="vaccinations" value="rabies" checked /> Rabies</label>
                <label><input type="checkbox" name="vaccinations" value="distemper" checked /> Distemper</label>
                <label><input type="checkbox" name="vaccinations" value="parvo" /> Parvo</label>
            </div>

            <label for="history">Previous Illnesses (comma-separated)</label>
            <textarea id="history" name="history" rows="3" placeholder="e.g. fleas, ear infection"></textarea>

            <button type="submit">Predict Health 🚀</button>
        </form>

        <div id="result" class="result hidden"></div>
        <div id="error" class="result hidden"></div>
        <button id="reset-button" class="secondary-button hidden" type="button">Check for another pet</button>
    </div>

    <script>
        const form = document.getElementById('predict-form');
        const result = document.getElementById('result');
        const error = document.getElementById('error');
        const resetButton = document.getElementById('reset-button');

        function resetForm() {
            form.reset();
            result.classList.add('hidden');
            error.classList.add('hidden');
            resetButton.classList.add('hidden');
            window.scrollTo({ top: 0, behavior: 'smooth' });
        }

        resetButton.addEventListener('click', resetForm);

        form.addEventListener('submit', async (event) => {
            event.preventDefault();
            result.classList.add('hidden');
            error.classList.add('hidden');
            resetButton.classList.add('hidden');

            const formData = new FormData(form);
            const vaccinations = [];
            formData.getAll('vaccinations').forEach(item => vaccinations.push(item));

            const historyValue = document.getElementById('history').value
                .split(',')
                .map(item => item.trim())
                .filter(Boolean);

            const payload = {
                pet_name: formData.get('pet_name'),
                pet_type: formData.get('pet_type'),
                age: Number(formData.get('age')),
                weight: Number(formData.get('weight')),
                activity: Number(formData.get('activity')),
                city: formData.get('city'),
                vaccinations,
                previous_sickness: historyValue
            };

            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                if (!response.ok) {
                    let errorMessage;
                    const contentType = response.headers.get('Content-Type') || '';
                    if (contentType.includes('application/json')) {
                        const errorBody = await response.json();
                        errorMessage = errorBody.error || JSON.stringify(errorBody);
                    } else {
                        errorMessage = await response.text();
                    }
                    throw new Error(errorMessage || 'Prediction failed');
                }

                const data = await response.json();
                result.innerHTML = `
                    <h2>Prediction Result ✨</h2>
                    <p><strong>Pet Name:</strong> ${data.pet_name}</p>
                    <p><strong>Health Score:</strong> ${data.health_score} / 100</p>
                    <p><strong>Risk Level:</strong> ${data.risk_level} (${(data.risk_confidence * 100).toFixed(1)}% confidence)</p>
                    <p><strong>Predicted Disease:</strong> ${data.predicted_disease}</p>
                    <p><strong>Vaccination Status:</strong> ${data.vaccination_status}</p>
                    <p><strong>Previous History:</strong> ${data.previous_history}</p>
                    <p><strong>Recommended Vets:</strong> ${data.recommended_vets.join(', ')}</p>
                    <h3>Top Predictions</h3>
                    <ul>${data.top_disease_predictions.map(item => `<li>💡 ${item.disease}: ${(item.probability * 100).toFixed(1)}%</li>`).join('')}</ul>
                `;
                result.classList.remove('hidden');
                resetButton.classList.remove('hidden');
                resetButton.textContent = 'Check for another pet';
                resetButton.scrollIntoView({ behavior: 'smooth', block: 'center' });
            } catch (err) {
                let message = err.message;
                if (err instanceof SyntaxError) {
                    message = 'Invalid JSON response from server.';
                }
                error.textContent = '⚠️ Error: ' + message;
                error.classList.remove('hidden');
            }
        });
    </script>
</body>
</html>
    ''')


# ---------------------------
# MAIN API
# ---------------------------
@app.route("/predict", methods=["POST", "OPTIONS"])
def predict():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"}), 200

    data = request.json
    if data is None:
        return jsonify({"error": "Request body must be JSON."}), 400

    # ---------------------------
    # Extract Inputs
    # ---------------------------
    pet_name = data.get("pet_name", "Unknown")
    pet_type = data.get("pet_type", "dog")

    age = data["age"]
    weight = data["weight"]
    activity = data["activity"]

    city = data.get("city", "Delhi")
    vaccinations = data.get("vaccinations", [])
    history = data.get("previous_sickness", [])

    input_data = np.array([[age, weight, activity]])

    # ---------------------------
    # Health Score
    # ---------------------------
    health_score = health_model.predict(
        health_scaler.transform(input_data)
    )[0]

    # ---------------------------
    # Risk Prediction
    # ---------------------------
    risk = risk_model.predict(input_data)[0]
    risk_prob = max(risk_model.predict_proba(input_data)[0])

    # ---------------------------
    # Disease Prediction
    # ---------------------------
    disease_class = disease_model.predict(
        disease_scaler.transform(input_data)
    )[0]

    disease_prob = disease_model.predict_proba(
        disease_scaler.transform(input_data)
    )[0]

    disease_classes = disease_model.classes_
    disease_name = label_mapping.get(
        int(disease_class),
        f"Unknown disease class: {int(disease_class)}"
    )

    # Top 2 diseases
    top_indices = np.argsort(disease_prob)[-2:]
    top_diseases = [
        {
            "disease": label_mapping.get(
                int(disease_classes[i]),
                f"Unknown disease class: {int(disease_classes[i])}"
            ),
            "probability": float(disease_prob[i])
        }
        for i in reversed(top_indices)
    ]

    # ---------------------------
    # Additional Insights
    # ---------------------------
    vaccination_status = check_vaccination(vaccinations)
    history_analysis = analyze_history(history)
    vets = get_vets(city)

    # ---------------------------
    # Final Response
    # ---------------------------
    return jsonify({
        "pet_name": pet_name,
        "pet_type": pet_type,

        "health_score": float(health_score),

        "risk_level": str(risk),
        "risk_confidence": float(risk_prob),

        "predicted_disease": disease_name,
        "top_disease_predictions": top_diseases,

        "vaccination_status": vaccination_status,
        "previous_history": history_analysis,

        "recommended_vets": vets
    })


# ---------------------------
# Run Server
# ---------------------------
if __name__ == "__main__":
    app.run(debug=True)