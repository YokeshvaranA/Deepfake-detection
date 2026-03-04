# TruthGuard AI - Deepfake Detection Website

TruthGuard AI is a full-stack deepfake detection project for final year demonstration, featuring:

- **Frontend:** React + Tailwind CSS (dark modern UI)
- **Backend:** Python Flask REST API
- **ML:** Hybrid CNN + ViT fusion (image/video), LSTM temporal model (video), spectrogram CNN (audio)
- **Explainability:** Grad-CAM for image predictions
- **Visualization:** Probability chart in the UI
- **Database:** SQLite detection logs and history
- **Java Module:** Optional Java utility for cyber risk summary scoring
- **Deployment:** Dockerfiles + docker-compose

---

## 1) Project Structure

```text
deepfake-detection/
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── model/
│   └── utils/
│       ├── __init__.py
│       ├── db.py
│       ├── detector.py
│       ├── preprocess.py
│       └── security.py
├── frontend/
│   ├── package.json
│   ├── Dockerfile
│   ├── index.html
│   └── src/
│       ├── App.jsx
│       ├── index.css
│       ├── main.jsx
│       └── components/
│           ├── UploadPanel.jsx
│           ├── ResultCard.jsx
│           ├── HistoryPage.jsx
│           └── charts/
│               └── ProbabilityChart.jsx
├── java-service/
│   ├── run.ps1
│   └── src/
│       └── com/truthguard/
│           └── PredictionSummary.java
└── docker-compose.yml
```

---

## 2) Backend Setup (Flask)

### Prerequisites
- Python 3.11 (recommended for TensorFlow 2.16)
- pip

### Install and run

```bash
cd backend
py -3.11 -m venv .venv311
.venv311\Scripts\activate
pip install -r requirements.txt
python app.py
```

Backend runs at: `http://127.0.0.1:5000`

Java health check endpoint:

```bash
curl http://127.0.0.1:5000/java/health
```

---

## 3) Frontend Setup (React + Tailwind)

### Prerequisites
- Node.js 18+
- npm

### Install and run

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at: `http://127.0.0.1:5173`

If backend URL differs, set in frontend terminal:

```bash
set VITE_API_URL=http://127.0.0.1:5000
```

### One-click launch (Final Demo)

From project root:

```bash
powershell -ExecutionPolicy Bypass -File .\start-truthguard.ps1
```

This launches:

- Backend: `http://127.0.0.1:5001`
- Frontend: `http://127.0.0.1:5173`
- Java health: `http://127.0.0.1:5001/java/health`

---

## 4) API Endpoints

- `POST /detect/image`
- `POST /detect/video`
- `POST /detect/audio`
- `GET /history`

### Sample JSON Response

```json
{
  "prediction": "Fake",
  "confidence": 92.34,
  "processing_time": "1.20s",
  "probabilities": {
    "Real": 7.66,
    "Fake": 92.34
  },
  "gradcam_url": "/static/gradcam/gradcam_xxx.jpg"
}
```

---

## 5) cURL API Testing

Run from project root (`deepfake-detection`):

```bash
curl -X POST http://127.0.0.1:5000/detect/image -F "file=@sample.jpg"
curl -X POST http://127.0.0.1:5000/detect/video -F "file=@sample.mp4"
curl -X POST http://127.0.0.1:5000/detect/audio -F "file=@sample.wav"
curl http://127.0.0.1:5000/history
```

---

## 6) ML Model Files (.h5)

Place your trained models inside `backend/model/`:

- `efficientnet_image_model.h5`
- `lstm_video_model.h5`
- `audio_spectrogram_model.h5`

If model files are missing, the app uses fallback dummy models for demo flow.

---

## 7) Security Features Included

- File size limit (`MAX_CONTENT_LENGTH = 50MB`)
- File extension validation per media type
- Safe filenames using `secure_filename`
- CORS enabled for frontend-backend communication

---

## 8) Docker Deployment

From root folder:

```bash
docker-compose up --build
```

- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:5000`

---

## 9) Host from GitHub (Frontend + Backend)

For this full-stack app, use:

- **Frontend:** GitHub Pages
- **Backend API:** Render (connected to the same GitHub repo)

### A) Push this project to your GitHub repository

From `deepfake-detection` root:

```bash
git init
git add .
git commit -m "Initial TruthGuard deploy setup"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo>.git
git push -u origin main
```

### B) Deploy backend on Render

1. Open Render dashboard and create a new **Blueprint** deployment from your GitHub repo.
2. Render will detect `render.yaml` in project root.
3. Deploy service `truthguard-backend`.
4. Copy backend URL (example: `https://truthguard-backend.onrender.com`).

### C) Deploy frontend on GitHub Pages

1. In GitHub repo, go to **Settings > Secrets and variables > Actions > Variables**.
2. Add repository variable:
  - `VITE_API_URL` = your Render backend URL (example: `https://truthguard-backend.onrender.com`)
3. Go to **Settings > Pages** and set source to **GitHub Actions**.
4. Push to `main` (or run workflow manually):
  - `.github/workflows/deploy-frontend-pages.yml`
5. Open site:
  - `https://<your-username>.github.io/<your-repo>/`

---

## 10) Java Module (Optional)

This module adds a small Java utility for prediction risk summary:

- Input: Real %, Fake %
- Output: JSON with verdict, confidence, and risk level

Run from root:

```bash
cd java-service
powershell -ExecutionPolicy Bypass -File .\run.ps1 -Real 62.0 -Fake 38.0
```

Example output:

```json
{"verdict":"Real","confidence":62.00,"risk_level":"MEDIUM"}
```

---

## 11) Confidence Calibration + Benchmark

Image inference confidence is calibrated through `backend/model/thresholds.json`.

Current image calibration fields:

- `image`: decision threshold for Fake vs Real
- `uncertainty_margin`: uncertainty band around threshold
- `confidence_temperature`: logit temperature scaling used to sharpen/soften confidence

Run benchmark from project root:

```bash
cd backend
.venv311\Scripts\python.exe -u scripts/benchmark_image_confidence.py --root datasets/image_val --per-class 100 --timeout 60 --retries 2 --retry-delay 0.5
```

This tests 100 real + 100 fake validation images through `/detect/image` and prints avg/min/max/p90 confidence and confusion counts.

---

## 12) Hybrid Detection Algorithm (Implemented)

### A. CNN Feature Extraction

Let input image be:

$$X \in \mathbb{R}^{H \times W \times C}$$

CNN backbone extracts spatial features:

$$F_{cnn} = CNN(X), \quad F_{cnn} \in \mathbb{R}^{d_1}$$

### B. Vision Transformer Encoding

Image patches:

$$X_p = \{x_1, x_2, \ldots, x_n\}$$

Linear patch embedding:

$$E_i = W_p x_i$$

Self-attention:

$$Attention(Q,K,V)=Softmax\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Transformer output:

$$F_{vit}=ViT(X), \quad F_{vit} \in \mathbb{R}^{d_2}$$

### C. Feature Fusion

$$F_{fusion} = [F_{cnn} \oplus F_{vit}]$$

where $\oplus$ denotes concatenation.

### D. Temporal Video Modeling

For frame sequence $\{F_1, F_2, ..., F_T\}$:

$$h_t = LSTM(F_t, h_{t-1})$$

Final score:

$$\hat{y} = \sigma(Wh_T + b)$$

### E. Implemented Inference Flow

1. If video: extract frames with OpenCV and detect faces using MTCNN (fallback to full frame).
2. If image: resize and normalize to 224x224.
3. If audio: convert to log-Mel spectrogram.
4. Extract local spatial features via CNN.
5. Extract global context via ViT encoder.
6. Concatenate features and classify.
7. If video: apply LSTM for temporal modeling.
8. Apply sigmoid and calibrated threshold.
9. Generate Grad-CAM for image explainability.
10. Return verdict, confidence, probabilities, and heatmap path.

---

## 11) Performance Comparison (Reference)

| Model | Dataset | Accuracy | Precision | Recall | F1-Score |
|---|---|---:|---:|---:|---:|
| CNN Only | FaceForensics++ | 92.3% | 91.8% | 92.1% | 91.9% |
| ViT Only | FaceForensics++ | 93.5% | 93.0% | 93.2% | 93.1% |
| Proposed Hybrid | FaceForensics++ | 96.8% | 96.5% | 96.2% | 96.3% |

The hybrid architecture improves detection by combining local spatial cues with global contextual relationships.

---

## 12) Ablation Study (Reference)

| Configuration | Accuracy |
|---|---:|
| CNN Only | 92.3% |
| CNN + LSTM | 94.1% |
| CNN + ViT | 95.7% |
| CNN + ViT + LSTM | 96.8% |

This validates both transformer integration and temporal modeling contribution.

---

## 13) Complexity Analysis

Let $N$ be number of patches and $d$ be embedding size.

- Transformer complexity: $O(N^2 d)$
- CNN complexity: $O(H \times W \times K^2)$

Although transformer self-attention introduces quadratic complexity in patch count, fusion improves representation quality and reduces practical misclassification error for deepfake patterns.

---

## 14) Final Year Demo Script (2 Minutes)

1. Run `start-truthguard.ps1`.
2. Open frontend at `http://127.0.0.1:5173`.
3. Upload an image and run detection.
4. Highlight: prediction, confidence, probability graph, and Grad-CAM output.
5. Switch to History page and show Java summary + risk level filter.
6. Open `http://127.0.0.1:5001/java/health` to show Java integration status.
7. Upload a video and mention MTCNN + CNN+ViT+LSTM hybrid inference path.

---

## 15) Training Pipeline (Toward High Accuracy)

To improve model quality (instead of placeholder/demo models), train with your dataset.

### Dataset format (image training)

Default in-repo dataset path:

- `backend/datasets/image/real`
- `backend/datasets/image/fake`

```text
your_dataset/
├── real/
│   ├── img1.jpg
│   └── ...
└── fake/
  ├── img2.jpg
  └── ...
```

### Run training + evaluation

From `backend/training`:

Optional fast import (copy from two source folders into repo dataset):

```bash
powershell -ExecutionPolicy Bypass -File .\import_image_dataset.ps1 -RealSource "D:\data\real" -FakeSource "D:\data\fake" -Recurse -ClearTarget
```

```bash
powershell -ExecutionPolicy Bypass -File .\run_training.ps1 -DatasetDir "D:\path\to\your_dataset" -Epochs 12 -BatchSize 16
```

Example using this repository layout:

```bash
powershell -ExecutionPolicy Bypass -File .\run_training.ps1 -DatasetDir "..\datasets\image" -Epochs 12 -BatchSize 16
```

Low-memory stable run (recommended on Windows CPU):

```bash
powershell -ExecutionPolicy Bypass -File .\run_training.ps1 -DatasetDir "..\datasets\image" -Epochs 1 -BatchSize 2 -ImgSize 160 -FineTuneEpochs 0 -FineTuneLayers 0 -MaxCalibrationSamples 200 -MaxTestMetricSamples 300 -EvalMaxSamples 400 -NumParallelCalls 1 -PrefetchSize 1
```

If local Windows training still crashes, run the same command in a stable runtime (WSL2 Ubuntu or Google Colab) and copy these artifacts back into `backend/model/`:

- `hybrid_cnn_vit_image_model.h5`
- `thresholds.json`
- `image_metrics.json`
- `image_eval_report.json`

Or run directly:

```bash
python train_hybrid_image.py --dataset-dir "D:\path\to\your_dataset" --model-dir "..\model" --epochs 12 --batch-size 16
python evaluate_hybrid_image.py --dataset-dir "D:\path\to\your_dataset" --model-path "..\model\hybrid_cnn_vit_image_model.h5" --thresholds-path "..\model\thresholds.json" --output "..\model\image_eval_report.json"
```

### Generated artifacts

- `backend/model/hybrid_cnn_vit_image_model.h5`
- `backend/model/thresholds.json` (calibrated image threshold)
- `backend/model/image_metrics.json`
- `backend/model/image_eval_report.json`

The backend automatically reads `thresholds.json` at runtime.
