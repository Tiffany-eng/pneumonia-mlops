# Pneumonia Detection from Chest X-rays: End-to-End ML Pipeline

Binary image classifier (NORMAL vs PNEUMONIA) with an API, UI, bulk-upload retraining, Docker scaling and a Locust flood test.

- **Video demo (YouTube):** [Demo Video](https://youtu.be/HYkiCuAdrFQ)
- **Live URL:** [http://13.60.196.126:8501](http://13.60.196.126:8501) (UI) | [http://13.60.196.126:8080/docs](http://13.60.196.126:8080/docs) (API Docs)
- **GitHub:** [https://github.com/Tiffany-eng/pneumonia-mlops](https://github.com/Tiffany-eng/pneumonia-mlops)

## Project description
Chest X-rays are classified with a MobileNetV2 transfer-learning model. The system covers data acquisition, preprocessing, training, testing, retraining on user-uploaded data (manual button + automatic threshold trigger), a FastAPI service, a Streamlit dashboard (prediction, data insights, upload/retrain, uptime monitoring) and cloud deployment behind an nginx load balancer.

> Educational project, not a medical device.

## Features
- **Single and batch prediction** (`/predict`, `/predict/batch`)
- **Data insights**: sample X-rays per class and 3+ feature charts with interpretations
- **Bulk upload** of a zip (folders `NORMAL/` and `PNEUMONIA/`) or loose images, validated and saved to SQLite + disk
- **Train from scratch** and **retrain** from the UI or API; retraining needs at least 20 new images and starts from the saved model
- **Automatic retrain trigger** at 50 pending images
- **Monitoring**: uptime, request count, latency, test metrics, training history
- **Docker + nginx** so the API can run as several containers; **Locust** flood test; optional **ONNX** export

## Repo structure
```
notebook/pneumonia-mlops.ipynb   preprocessing, training, evaluation
src/
  preprocessing.py   dataset pipeline (small single-purpose functions)
  model.py           build / train / evaluate
  prediction.py      PneumoniaClassifier class (single + batch, auto-reloads new model)
  retrain.py         train_from_scratch() and retrain() with promotion rule
  database.py        SQLite (uploads, training history)
  insights.py        dataset statistics for the UI
  onnx_export.py     optional ONNX conversion + speed benchmark
  utils/             config, data_acquisition, validation, image_io, archive (zip ingest)
api/main.py          FastAPI service
ui/app.py            Streamlit UI (one function per page)
locust/              locustfile.py + summarize.py
deploy/terraform/    AWS infrastructure as code
DEPLOYMENT.md        cloud setup steps
data/train, data/test    class folders NORMAL / PNEUMONIA
models/pneumonia_model.h5   trained model
```

## API
| Endpoint | Purpose |
|---|---|
| `POST /predict` | one image |
| `POST /predict/batch` | up to 32 images |
| `POST /upload/zip` | zip of labelled folders, for retraining |
| `POST /upload` | loose images with one label |
| `POST /train` | train from scratch on `data/train` |
| `POST /retrain` | fine-tune the saved model on uploaded data |
| `GET /retrain/status`, `/health`, `/metrics`, `/insights`, `/samples` | status, uptime, metrics, data views |

## Setup
```bash
git clone <repo-url> && cd pneumonia-mlops
pip install -r requirements.txt
# 1. get data + train (notebook does both)
jupyter notebook notebook/pneumonia-mlops.ipynb
# 2a. run locally
uvicorn api.main:app --port 8000
API_URL=http://localhost:8000 streamlit run ui/app.py
# 2b. or with Docker (API behind nginx on :8080, UI on :8501)
docker compose up --build --scale api=1
```
API docs: `http://localhost:8080/docs`

## Retraining
1. **Upload** a zip of labelled folders (UI → Upload, train & retrain). Every file is validated, saved to `data/uploads/<label>/` and registered in SQLite. At least 20 new images are required.
2. **Preprocess**: same resize/scale/augmentation pipeline as training.
3. **Retrain**: `src/retrain.py` loads `models/pneumonia_model.h5` (the custom pre-trained model), fine-tunes on uploads + original data, evaluates on the test set and promotes the new model only if recall does not drop.
Triggers: the **Trigger retraining** button, or automatically once `AUTO_RETRAIN_THRESHOLD` (default 50) new images are pending.

## Flood-request simulation (Locust)
```bash
docker compose down
docker compose up --build -d --scale api=N          # N = 1, 2, 4
locust -f locust/locustfile.py --host http://localhost:8080 --headless -u 100 -r 10 -t 2m --csv results_N
python locust/summarize.py results_1 results_2 results_4   # prints the table below
```
For the "1000 requests at once" case also run `-u 1000 -r 100 -t 2m`. If failures appear, report where the system starts to break.

| API containers | Users | Total Requests | Failures | Requests/s | Median latency (ms) | Avg latency (ms) | 95th pct (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 100 | 1,983 | 0 (0.00%) | 16.6 | 5,500 | 5,327 | 6,200 |
| 2 | 100 | 3,257 | 0 (0.00%) | 28.3 | 3,100 | 3,056 | 4,700 |
| 4 | 100 | 4,097 | 0 (0.00%) | 34.4 | 2,400 | 2,466 | 5,400 |
| 4 | 1000 | 80,644 | 78,299 (97.10%) | 675.7 | 35* | 1,071 | 4,900 |

Scaling from 1 to 4 API containers improved throughput by more than 2x (from 16.6 to 34.4 req/s) and reduced median response latency from 5,500 ms down to 2,400 ms with zero failures under 100 concurrent users. Because all Docker replicas run locally on a single host sharing the same CPU cores, the performance gain naturally tapers between 2 and 4 containers due to CPU contention during deep-learning inference. Under the 1,000-user flood test, the single-machine system reached its breaking point around ~60–70 req/s, causing connection queue saturation and dropped socket handshakes (`RemoteDisconnected`) as traffic exceeded local hardware capacity (*the 35 ms median reflects fast connection drops).

## Cloud deployment

**Live endpoints** (AWS EC2 `eu-north-1`, running until project grading):

| Service | URL |
|---|---|
| Streamlit UI | http://13.60.196.126:8501 |
| FastAPI / Swagger | http://13.60.196.126:8080/docs |
| Health check | http://13.60.196.126:8080/health |

Infrastructure-as-code: [`deploy/terraform/main.tf`](deploy/terraform/main.tf).

### Why we made these deployment choices

#### 1. EC2 VM over serverless (Lambda / Cloud Run)
We chose a persistent virtual machine rather than a serverless function because our retraining workflow writes a new `pneumonia_model.h5` to disk and requires 6–8 GB of RAM during TensorFlow training. AWS Lambda limits memory to 10 GB but has no writable persistent filesystem and cold-start latency would destroy the interactive demo. A VM gives us full control over storage, memory, and long-running processes.

#### 2. `m7i-flex.large` (8 GB RAM) over `t3.small` (2 GB)
TensorFlow inference alone needs ≥ 4 GB; adding a full retraining run pushes peak usage to 6–7 GB. `t3.small` crashed with an OOM kill during our first attempt. `m7i-flex.large` provides 8 GB RAM and Intel Ice Lake cores (high single-thread performance for CPU-only inference) at a reasonable hourly rate.

#### 3. `eu-north-1` (Stockholm)
Stockholm is consistently the cheapest AWS region in Europe for general-purpose instances and offers full support for the `m7i-flex` family. Using an EU region also keeps data residency within GDPR jurisdiction.

#### 4. Docker Compose for orchestration
Docker Compose makes the entire stack reproducible with a single command (`docker compose up --build -d`). Every service — API, UI, Nginx — is pinned to a known environment via its `Dockerfile`. Horizontal scaling is a one-flag operation: `--scale api=N`. The same `docker-compose.yml` runs identically on a developer laptop and on the EC2 host, eliminating "works on my machine" issues.

#### 5. Nginx as reverse proxy and load balancer
Nginx sits in front of all API replicas and:
- **Distributes requests** across `api-1 … api-N` containers using round-robin, so a single slow inference job does not block other users.
- **Enforces `client_max_body_size 20M`** — without this, large X-ray uploads would be silently rejected at the network layer before reaching FastAPI.
- **Decouples the public entry point** from container lifecycle: containers can restart or be scaled without changing the public IP/port.
- We used Docker's internal DNS resolver (`resolver 127.0.0.11`) with a dynamic `$api_backend` variable so Nginx starts successfully even when the `api` container is briefly offline.

#### 6. Separate API and UI containers
Splitting the API (FastAPI + TensorFlow) and the UI (Streamlit) into independent containers means:
- The API can be scaled horizontally (`--scale api=4`) without touching the UI container.
- Dependency sets are isolated: TensorFlow + OpenCV vs. Streamlit + Pandas. This keeps image build times short and avoids version conflicts.
- If the UI crashes, the API (and therefore programmatic access) keeps running.

#### 7. MobileNetV2 as the base model
We selected MobileNetV2 (pre-trained on ImageNet) because:
- It is **lightweight** (~23 MB saved weights) — fast to load, fast to run on CPU, and fits comfortably in an 8 GB VM.
- **No GPU required**: depthwise-separable convolutions are efficient on CPU, giving < 2 s per-image inference latency.
- Strong **transfer learning**: ImageNet features (edges, textures, shapes) transfer well to chest X-ray classification without training from scratch on a small medical dataset.
- We fine-tuned with a **two-phase strategy**: Phase 1 (5 epochs, frozen base, LR = 1e-3) trains just the classification head quickly; Phase 2 (8 epochs, top 30 layers unfrozen, LR = 1e-5) adapts radiological features without overwriting low-level ImageNet weights. This achieved AUC = 0.9624 and Recall = 99.49%.

#### 8. FastAPI + Uvicorn + `run_in_threadpool`
FastAPI provides:
- **Async request handling** via Uvicorn, so the server can accept new connections while existing ones are being processed.
- **Auto-generated Swagger UI** at `/docs` — zero extra code for interactive API documentation.
- **Background tasks** for the retraining endpoint (triggers without blocking the HTTP response).

TensorFlow's `model.predict()` is a blocking CPU-bound call. Calling it directly in an `async def` endpoint would stall the entire asyncio event loop. We wrapped it with `run_in_threadpool` from `starlette.concurrency` so predictions execute in a worker thread, keeping `/health` and other endpoints responsive under concurrent load.

#### 9. Streamlit for the interactive UI
Streamlit was chosen for the front-end because:
- It converts Python scripts into interactive web apps with minimal boilerplate — no HTML/CSS/JS required.
- Built-in widgets (file uploader, charts, session state) cover all our demo requirements out of the box.
- Instant iteration: changing one Python line rebuilds the page on save, ideal for an educational prototype.

#### 10. SQLite for metadata storage
SQLite stores upload history and retraining run metadata. For a single-VM deployment with one or a handful of concurrent users, SQLite's zero-config embedded model is sufficient and eliminates the operational overhead of running a separate database container. If the system were to scale to multiple VMs or many concurrent writers, we would migrate to PostgreSQL.

#### 11. Class-weighted training to handle imbalance
The training set is imbalanced (~74% Pneumonia). Rather than under-sample or over-sample, we applied inverse-frequency class weights (NORMAL: 1.94, PNEUMONIA: 0.67). This penalizes the model more heavily for missing a Normal case, reducing false positives while preserving the high recall (99.49%) critical in a medical screening context.

## Optional: ONNX
`pip install -r requirements-onnx.txt && python -m src.onnx_export` converts the model and prints Keras vs ONNX Runtime latency. Run the API with `USE_ONNX=1` to use it.

## Data insights & feature interpretations
Exploratory Data Analysis (EDA) on the chest X-ray dataset revealed three key feature signals:

1. **Class Balance**:
   - *Distribution*: Training set contains **3,883 PNEUMONIA** vs **1,349 NORMAL** (~74.2% pneumonia, a 2.88:1 ratio); test set contains **390 PNEUMONIA** vs **234 NORMAL** (~62.5% pneumonia).
   - *Interpretation*: A naive classifier predicting all pneumonia would score ~74% accuracy. To prevent majority-class bias, we employ inverse-frequency class weights (NORMAL: 1.94, PNEUMONIA: 0.67) and prioritize Recall, Precision, F1-score, and AUC-ROC over raw accuracy.
2. **Brightness & Contrast**:
   - *Measurements*: Mean pixel brightness is nearly identical (NORMAL: 123.3 vs PNEUMONIA: 122.8), but contrast exhibits a distinct gap (NORMAL: 61.7 vs PNEUMONIA: 56.7).
   - *Interpretation*: Healthy air-filled lungs yield sharp contrast against bright ribs and mediastinum. Pneumonia produces fluid infiltrates and consolidation that cause diffuse pulmonary haziness (opacification), noticeably lowering overall contrast.
3. **Image Dimensions**:
   - *Measurements*: Scan dimensions vary widely across acquisition machines (NORMAL: 1,672.0 × 1,387.2 px vs PNEUMONIA: 1,216.4 × 846.3 px).
   - *Interpretation*: Standardizing all images to a uniform 224 × 224 RGB tensor normalizes dimensional variation and aspect ratios, enabling efficient batch processing in MobileNetV2 while preserving diagnostic thoracic features.

## Model results
Evaluated on the held-out test set (624 images: 234 Normal, 390 Pneumonia):

| Metric | Score | Note |
|---|---|---|
| **Accuracy** | 80.45% | Overall correct classifications (502 / 624) |
| **Loss** | 0.6493 | Binary crossentropy loss on test set |
| **Recall (Sensitivity)** | **99.49%** | 388 / 390 pneumonia cases detected (2 missed) |
| **Precision** | 76.38% | 388 true positives vs 120 false positives |
| **F1-Score** | 0.8641 | Harmonic mean of precision and recall for Pneumonia |
| **AUC-ROC** | **0.9624** | Area under the ROC curve |

```text
Confusion Matrix:
               Predicted Normal    Predicted Pneumonia
Actual Normal        114                  120
Actual Pneumonia       2                  388
```
