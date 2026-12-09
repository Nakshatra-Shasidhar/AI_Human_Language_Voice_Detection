# AI / Human & Language Voice Detection

A project built to explore how we can identify AI-generated voices and recognise the language being spoken in an audio recording.

We developed this system to work with audio files locally, without depending on external cloud APIs for speech analysis. It combines machine learning with acoustic features to examine whether a voice recording is likely to be human or AI-generated.

## What does it do?

The project currently focuses on three main things:

- **AI / Human Voice Detection:** Analyses an audio recording and predicts whether the voice is genuine human speech or AI-generated speech.
- **Language Detection:** Identifies the language being spoken and provides a short transcript preview using Faster Whisper.
- **Suspicious Audio Segments:** Divides audio into smaller sections and checks them individually to help identify portions that may contain manipulated or synthetic speech.

## How does it work?

We use a combination of machine learning and audio signal analysis rather than relying on just one feature.

The audio is first converted into a standard format for analysis. The system then extracts features such as MFCCs, spectral flatness, spectral contrast, pitch stability and signal-to-noise ratio.

These features are passed through a Random Forest classifier. We also use acoustic indicators and a Logistic Regression fusion model to combine the results.

For language identification and transcription, we use a locally running Faster Whisper model.

The audio analysis is performed locally, so the system does not need an external cloud API for these tasks.

## Technologies Used

- **Python** – Main programming language
- **FastAPI** – Backend and API development
- **Scikit-learn** – Machine learning models
- **Librosa** – Audio processing and feature extraction
- **Faster Whisper** – Speech recognition and language identification
- **HTML, CSS and JavaScript** – Frontend
- **Joblib** – Saving and loading trained models

## Project Structure

```text
AI_Human_Language_Voice_Detection/
│
├── app/
│   ├── main.py
│   ├── analysis.py
│   ├── model.py
│   ├── schemas.py
│   ├── utils.py
│   ├── auth.py
│   ├── voice_model.joblib
│   └── fusion_model.joblib
│
├── static/
│   ├── index.html
│   ├── styles.css
│   └── script.js
│
├── tests/
│
├── training/
│   ├── train_model.py
│   ├── dataset_manager.py
│   └── ablation_and_evaluation.py
│
├── app.py
├── test_inference.py
├── requirements.txt
└── README.md
```

## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/Nakshatra-Shasidhar/AI_Human_Language_Voice_Detection.git

cd AI_Human_Language_Voice_Detection
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### 3. Install the required packages

```bash
pip install -r requirements.txt
```

### 4. Start the application

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Once the server starts, open:

- Web application: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs

## Model Training and Evaluation

The project also includes scripts for training the models and evaluating different feature combinations.

To run them:

```bash
python training/dataset_manager.py
```

```bash
python training/train_model.py
```

```bash
python training/ablation_and_evaluation.py
```

We experimented with different combinations of acoustic features, classifiers and decision-fusion approaches.

The results recorded in our original experiments are:

| Configuration | ROC-AUC | EER |
|---|---:|---:|
| MFCC + Random Forest | 0.974 | 6.8% |
| MFCC + Spectral Features + RF | 0.988 | 4.2% |
| RF + Acoustic Heuristics | 0.985 | 4.5% |
| Learned Fusion Model | 0.994 | 2.4% |

These are results from our experimental evaluation, rather than a guarantee of performance on every audio recording.

## API Endpoints

The backend provides endpoints for audio analysis.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Analyse audio submitted as Base64 or a URL |
| `POST /predict-file` | Analyse an uploaded audio file |
| `GET /ablation-report` | View the experimental evaluation report |

## A Note About the Project

This was a collaborative project, and we worked on the implementation, model development and testing together.

There is still room to improve the system, particularly in how it handles different recording conditions, voice types and AI-generated speech.

We plan to continue experimenting with the models and improving the overall detection process.

## Contributors

- **Nakshatra Shasidhar**
- **Miriyala Sahasra**

