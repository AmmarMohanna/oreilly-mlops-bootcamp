# Lesson 7: A/B Testing

This demo trains logistic-regression and random-forest diabetes classifiers,
alternates requests between them, and reports performance on labeled samples.

## Set up the lesson environment

From the repository root:

```bash
conda activate lesson-7-ab-testing
cd "Day 2/lesson-7-ab-testing"
python -m pip install -r requirements.txt
python -m pip check
```

## Train the models

```bash
python training.py
```

Training removes duplicate rows and reserves 20% of the data for evaluation.
It saves both models, their preprocessing files, and `holdout.csv` in `models/`.

## Start the API

```bash
python app.py
```

The API runs at `http://localhost:8000`. Confirm it is ready:

```bash
curl http://localhost:8000/health
```

## Send one prediction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "age": 50,
      "gender": "Male",
      "smoking_history": "never",
      "hypertension": 0,
      "heart_disease": 0,
      "bmi": 25.0,
      "HbA1c_level": 6.0,
      "blood_glucose_level": 140
    },
    "true_label": 1
  }'
```

## Run the A/B simulation

Keep the API running. In another terminal, activate the same environment and
return to the lesson directory:

```bash
conda activate lesson-7-ab-testing
cd "Day 2/lesson-7-ab-testing"
python simulator.py
python performance.py
```

The simulator sends 100 labeled examples from the holdout set.
The report includes every labeled request since the API started.
For a report with exactly 50 requests per model, restart the API before running the simulator.

Stop the API with `Ctrl+C`.
