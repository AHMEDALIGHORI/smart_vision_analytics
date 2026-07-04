<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=28&duration=3000&pause=1000&color=00D4FF&center=true&vCenter=true&multiline=true&repeat=true&width=800&height=100&lines=%F0%9F%91%81%EF%B8%8F+Smart+Vision+Analytics+Platform;Real-time+AI-Powered+Video+Surveillance" alt="Typing SVG" />
</p>

<p align="center">
  <a href="#"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white&labelColor=1a1a2e" alt="Python"></a>
  <a href="#"><img src="https://img.shields.io/badge/FastAPI-0.104%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=1a1a2e" alt="FastAPI"></a>
  <a href="#"><img src="https://img.shields.io/badge/YOLOv8-Ultralytics-FF6F00?style=for-the-badge&logo=yolo&logoColor=white&labelColor=1a1a2e" alt="YOLOv8"></a>
  <a href="#"><img src="https://img.shields.io/badge/OpenCV-4.8%2B-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white&labelColor=1a1a2e" alt="OpenCV"></a>
  <a href="#"><img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white&labelColor=1a1a2e" alt="PyTorch"></a>
  <a href="#"><img src="https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white&labelColor=1a1a2e" alt="Docker"></a>
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=14&duration=2500&pause=800&color=58A6FF&center=true&vCenter=true&repeat=true&width=600&lines=Object+Detection+%E2%9C%A6+Multi-Object+Tracking+%E2%9C%A6+Face+Recognition;Pose+Estimation+%E2%9C%A6+OCR+%E2%9C%A6+Anomaly+Detection;Zone+Intrusion+%E2%9C%A6+Behavior+Analysis+%E2%9C%A6+Real-time+Alerts" alt="Features" />
</p>

---

<div align="center">

### 🏗️ Architecture Overview

```mermaid
graph TB
    subgraph Input["📹 Video Sources"]
        A1[USB Webcam]
        A2[IP Camera / RTSP]
        A3[Video File]
    end

    subgraph Engine["⚙️ Analytics Engine"]
        B[Multi-Camera Capture] --> C[Processing Pipeline]
        C --> D1[🎯 YOLOv8 Detection]
        C --> D2[🔗 DeepSORT Tracking]
        C --> D3[🖼️ Instance Segmentation]
        C --> D4[👤 Face Analysis]
        C --> D5[🤸 Pose Estimation]
        C --> D6[📝 OCR / Text Recognition]
        C --> D7[🚨 Anomaly Detection]
    end

    subgraph Output["📊 Output"]
        E1[REST API]
        E2[Live Dashboard]
        E3[MJPEG Stream]
        E4[Alert System]
        E5[Prometheus Metrics]
    end

    Input --> Engine
    Engine --> Output

    style Input fill:#1a1a2e,stroke:#00d4ff,color:#fff
    style Engine fill:#16213e,stroke:#e94560,color:#fff
    style Output fill:#0f3460,stroke:#00d4ff,color:#fff
```

</div>

---

## ✨ Features at a Glance

<table>
<tr>
<td width="50%">

### 🎯 7 AI Modules
| Module | Technology |
|--------|-----------|
| Object Detection | YOLOv8 (Nano → XL) |
| Multi-Object Tracking | DeepSORT + MobileNet |
| Instance Segmentation | YOLOv8-seg |
| Face Analysis | InsightFace (ArcFace) |
| Pose Estimation | Google MediaPipe |
| OCR | EasyOCR (multi-lang) |
| Anomaly Detection | Zone + Behavior ML |

</td>
<td width="50%">

### 🚀 Production Ready
| Feature | Detail |
|---------|--------|
| REST API | FastAPI + Swagger docs |
| Live Dashboard | Real-time web UI |
| Video Streaming | MJPEG feeds |
| Alert System | Email, Webhook, DB |
| Multi-Camera | USB, RTSP, Files |
| Monitoring | Prometheus metrics |
| Containerized | Docker + Compose |

</td>
</tr>
</table>

---

## 🚀 Quick Start

### Prerequisites

```
Python 3.10+  •  pip  •  Webcam (optional)  •  CUDA GPU (optional, for speed)
```

### ⚡ Installation

```bash
# 1️⃣  Clone the repository
git clone https://github.com/AHMEDALIGHORI/smart_vision_analytics.git
cd smart_vision_analytics

# 2️⃣  Create virtual environment
python -m venv venv

# 3️⃣  Activate it
# Windows:
.\venv\Scripts\Activate.ps1
# Linux/Mac:
source venv/bin/activate

# 4️⃣  Install dependencies
pip install -r requirements.txt
```

### ▶️ Run the Project

```bash
# 🌐 API Server (recommended — access from browser)
python main.py --mode api --port 8000

# 🖥️ Interactive Mode (OpenCV window with webcam)
python main.py --mode interactive

# 🔇 Headless Mode (background processing, no GUI)
python main.py --mode headless
```

---

## 🌐 How to Use in the Browser — Step by Step

<div align="center">

```
🟢 Make sure the server is running:  python main.py --mode api --port 8000
```

</div>

### Step 1️⃣ — Open the Swagger API Docs

> Navigate to **http://localhost:8000/docs** in your browser

```
┌──────────────────────────────────────────────────────────────────┐
│  🌐 Browser → http://localhost:8000/docs                         │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ╔══════════════════════════════════════════════════════════╗   │
│   ║  🟢 Smart Vision Analytics Platform — Swagger UI         ║   │
│   ╠══════════════════════════════════════════════════════════╣   │
│   ║                                                          ║   │
│   ║  GET   /api/v1/status          → System Health           ║   │
│   ║  GET   /api/v1/cameras         → List Cameras            ║   │
│   ║  GET   /api/v1/cameras/{id}/feed → Live Video Stream     ║   │
│   ║  POST  /api/v1/analyze         → Upload & Detect ⭐      ║   │
│   ║  GET   /api/v1/detections/{id} → Detection Results       ║   │
│   ║  GET   /api/v1/alerts          → Security Alerts         ║   │
│   ║  GET   /api/v1/zones           → Detection Zones         ║   │
│   ║  POST  /api/v1/engine/start    → Start Processing        ║   │
│   ║  POST  /api/v1/engine/stop     → Stop Processing         ║   │
│   ║                                                          ║   │
│   ╚══════════════════════════════════════════════════════════╝   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

### Step 2️⃣ — Check System Status

> Click **GET /api/v1/status** → **Try it out** → **Execute**

```
┌──────────────────────────────────────────────────────────────────┐
│  📡 GET http://localhost:8000/api/v1/status                      │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   Response 200 ✅                                                │
│   ┌──────────────────────────────────────────────────────────┐  │
│   │ {                                                        │  │
│   │   "status": "running",                                   │  │
│   │   "uptime_seconds": 142.5,                               │  │
│   │   "active_cameras": 1,                                   │  │
│   │   "total_frames_processed": 4280,                        │  │
│   │   "total_alerts": 3                                      │  │
│   │ }                                                        │  │
│   └──────────────────────────────────────────────────────────┘  │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

### Step 3️⃣ — Upload an Image for Detection ⭐

> Click **POST /api/v1/analyze** → **Try it out** → **Choose File** → **Execute**

```
┌──────────────────────────────────────────────────────────────────┐
│  📤 POST http://localhost:8000/api/v1/analyze                    │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌─────────────────────────────────────┐                       │
│   │  📁 Choose File: [my_photo.jpg]     │                       │
│   │  Confidence:     [0.45         ]     │                       │
│   │                                     │                       │
│   │       [ 🚀 Execute ]               │                       │
│   └─────────────────────────────────────┘                       │
│                                                                  │
│   Response 200 ✅                                                │
│   ┌──────────────────────────────────────────────────────────┐  │
│   │ {                                                        │  │
│   │   "camera_id": "upload",                                 │  │
│   │   "detections": [                                        │  │
│   │     {                                                    │  │
│   │       "class_name": "person",                            │  │
│   │       "confidence": 0.92,                                │  │
│   │       "bbox": [120, 45, 380, 520],                       │  │
│   │       "track_id": null                                   │  │
│   │     },                                                   │  │
│   │     {                                                    │  │
│   │       "class_name": "car",                               │  │
│   │       "confidence": 0.87,                                │  │
│   │       "bbox": [400, 200, 700, 450],                      │  │
│   │       "track_id": null                                   │  │
│   │     }                                                    │  │
│   │   ],                                                     │  │
│   │   "total_processing_time": 0.114                         │  │
│   │ }                                                        │  │
│   └──────────────────────────────────────────────────────────┘  │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

### Step 4️⃣ — Open the Live Dashboard

> Navigate to **http://localhost:8000/dashboard**

```
┌──────────────────────────────────────────────────────────────────┐
│  🌐 Browser → http://localhost:8000/dashboard                    │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   🔵 SVAP — Smart Vision Analytics Platform           🌙 📖     │
│  ┌────────────┬────────────┬────────────┬────────────────┐      │
│  │ 📹 Cameras │ 🎯 Det/sec │ ⚡ Avg FPS │ ⚠️ Alerts      │      │
│  │     1      │    12.4    │   8.3     │      3         │      │
│  └────────────┴────────────┴────────────┴────────────────┘      │
│                                                                  │
│  ┌─────────────────────────────┐  ┌──────────────────────┐      │
│  │        Live Feeds           │  │  Detection Summary   │      │
│  │  ┌───────────────────────┐  │  │                      │      │
│  │  │                       │  │  │  person ████████ 24  │      │
│  │  │   📹 cam_01           │  │  │  car    █████    15  │      │
│  │  │   Main Entrance       │  │  │  truck  ██        6  │      │
│  │  │   [Live MJPEG Feed]   │  │  │                      │      │
│  │  │                       │  │  ├──────────────────────┤      │
│  │  │   🟢 Connected 8 FPS  │  │  │  Recent Alerts       │      │
│  │  └───────────────────────┘  │  │                      │      │
│  │                             │  │  🔴 Zone Intrusion   │      │
│  └─────────────────────────────┘  │  🟡 Loitering        │      │
│                                   └──────────────────────┘      │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

### Step 5️⃣ — View Live Camera Feed

> Navigate to **http://localhost:8000/api/v1/cameras/cam_01/feed**

```
┌──────────────────────────────────────────────────────────────────┐
│  🌐 Browser → http://localhost:8000/api/v1/cameras/cam_01/feed   │
├──────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌──────────────────────────────────────────────────────────┐  │
│   │                                                          │  │
│   │         🎥  Live MJPEG Video Stream                      │  │
│   │                                                          │  │
│   │    ┌──────────┐                                          │  │
│   │    │ 🟢person │  ← Bounding box + label                 │  │
│   │    │ 0.94     │                                          │  │
│   │    └──────────┘         ┌──────┐                         │  │
│   │                         │ 🚗   │                         │  │
│   │                         │ 0.87 │                         │  │
│   │                         └──────┘                         │  │
│   │                                                          │  │
│   │    FPS: 8.3  |  Detections: 5  |  Tracks: 3             │  │
│   │                                                          │  │
│   └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│   💡 Embed in HTML: <img src="/api/v1/cameras/cam_01/feed">     │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

### Step 6️⃣ — Start / Stop Camera Processing

> On CPU mode, camera processing doesn't auto-start. Control it via API:

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                  │
│   ▶️  Start Processing                                           │
│   POST http://localhost:8000/api/v1/engine/start                 │
│   Response: { "status": "started" }                              │
│                                                                  │
│   ⏹️  Stop Processing                                            │
│   POST http://localhost:8000/api/v1/engine/stop                  │
│   Response: { "status": "stopped" }                              │
│                                                                  │
│   💡 On GPU mode, processing starts automatically!               │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

### Step 7️⃣ — View Alerts & Zones

```
┌──────────────────────────────────────────────────────────────────┐
│                                                                  │
│  📋 GET /api/v1/alerts                                           │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ [                                                        │   │
│  │   {                                                      │   │
│  │     "alert_type": "zone_intrusion",                      │   │
│  │     "severity": "high",                                  │   │
│  │     "zone_id": "restricted_1",                           │   │
│  │     "description": "Person entered Restricted Area 1"    │   │
│  │   }                                                      │   │
│  │ ]                                                        │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  🗺️ GET /api/v1/zones                                            │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │ {                                                        │   │
│  │   "zones": [                                             │   │
│  │     { "id": "restricted_1", "name": "Restricted Area" }, │   │
│  │     { "id": "monitoring_1", "name": "Monitoring Zone" }  │   │
│  │   ]                                                      │   │
│  │ }                                                        │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
smart_vision_analytics/
├── 📄 main.py                    # Entry point (3 modes)
├── 📄 requirements.txt           # Python dependencies
├── 🐳 Dockerfile                 # Container build
├── 🐳 docker-compose.yaml        # Multi-service orchestration
├── 🧠 yolov8n.pt                 # YOLOv8 Nano model weights
│
├── ⚙️ configs/
│   ├── pipeline_config.yaml      # Main pipeline configuration
│   ├── alert_config.yaml         # Alert rules & channels
│   ├── model_config.yaml         # Model-specific settings
│   └── zones.json                # Detection zone polygons
│
├── 🧩 src/
│   ├── api/
│   │   ├── server.py             # FastAPI application
│   │   ├── routes.py             # REST API endpoints
│   │   └── schemas.py            # Pydantic models
│   │
│   ├── core/
│   │   ├── engine.py             # Main analytics orchestrator
│   │   ├── pipeline.py           # Processing pipeline framework
│   │   └── video_capture.py      # Multi-camera capture manager
│   │
│   ├── modules/
│   │   ├── detection/            # 🎯 YOLOv8 object detection
│   │   ├── tracking/             # 🔗 DeepSORT multi-object tracking
│   │   ├── segmentation/         # 🖼️ Instance segmentation
│   │   ├── face_analysis/        # 👤 Face detect + recognize + emotion
│   │   ├── pose_estimation/      # 🤸 MediaPipe 33-landmark pose
│   │   ├── ocr/                  # 📝 EasyOCR text recognition
│   │   └── anomaly_detection/    # 🚨 Zone monitor + behavior analyzer
│   │
│   ├── dashboard/
│   │   ├── templates/index.html  # Live monitoring web UI
│   │   └── static/               # CSS + JavaScript
│   │
│   └── utils/
│       ├── alerts.py             # Multi-channel alert system
│       ├── drawing.py            # Visualization / overlays
│       ├── metrics.py            # Performance metrics collector
│       └── logger.py             # Loguru logging setup
│
├── 🧪 tests/                     # Pytest test suite
├── 📂 data/input/                # Input videos / images
├── 📂 data/output/               # Results, recordings, alerts DB
└── 📂 logs/                      # Application logs
```

---

## 🔌 API Endpoints Reference

<details>
<summary><b>📡 Click to expand full API reference</b></summary>

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/v1/status` | System health & uptime |
| `GET` | `/api/v1/cameras` | List all cameras & status |
| `GET` | `/api/v1/cameras/{id}/feed` | Live MJPEG video stream |
| `GET` | `/api/v1/cameras/{id}/snapshot` | Single JPEG snapshot |
| `GET` | `/api/v1/detections/{id}` | Latest detections for camera |
| `GET` | `/api/v1/analytics` | Analytics summary (all cameras) |
| `GET` | `/api/v1/metrics/{id}` | Per-camera performance metrics |
| `GET` | `/api/v1/alerts` | Recent security alerts |
| `GET` | `/api/v1/alerts/stats` | Alert statistics |
| `GET` | `/api/v1/zones` | List detection zones |
| `POST` | `/api/v1/zones` | Add a new detection zone |
| `POST` | `/api/v1/analyze` | Upload image for detection |
| `POST` | `/api/v1/engine/start` | Start camera processing |
| `POST` | `/api/v1/engine/stop` | Stop camera processing |

</details>

---

## ⚙️ Configuration

Edit `configs/pipeline_config.yaml` to customize:

```yaml
# Enable/disable AI modules per camera
cameras:
  - id: "cam_01"
    source: 0                    # 0 = webcam, or RTSP URL, or file path
    pipeline:
      - detection                # 🎯 Object detection
      - tracking                 # 🔗 Multi-object tracking
      - anomaly_detection        # 🚨 Zone & behavior monitoring

# Tune each module
pipeline:
  detection:
    model: "yolov8n"             # n (fast) → x (accurate)
    confidence_threshold: 0.45
    input_size: 320              # 320 (fast CPU) or 640 (GPU)
  
  face_analysis:
    enabled: true                # Toggle on/off
    enable_emotion: true
    enable_age_gender: true
```

---

## 🐳 Docker

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or standalone
docker build -t svap .
docker run -p 8000:8000 --gpus all svap
```

---

## 🧪 Testing

```bash
# Run the test suite
pytest tests/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

---

## 💡 Tips

| Scenario | Recommendation |
|----------|---------------|
| **No GPU (CPU only)** | Use `input_size: 320`, start engine on-demand via `/api/v1/engine/start` |
| **Have NVIDIA GPU** | Set `gpu_enabled: true` in config, use `input_size: 640` |
| **Just want to test** | Upload images via `/api/v1/analyze` — works without webcam! |
| **Multiple cameras** | Add entries to `cameras:` in config with RTSP URLs |
| **Custom alerts** | Edit `configs/alert_config.yaml` for email/webhook/Slack |

---

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=16&duration=3000&pause=2000&color=00D4FF&center=true&vCenter=true&repeat=true&width=400&lines=Built+with+%E2%9D%A4%EF%B8%8F+by+Ahmed+Ali+Ghori;Star+%E2%AD%90+if+you+find+it+useful!" alt="Footer" />
</p>

<p align="center">
  <a href="https://github.com/AHMEDALIGHORI/smart_vision_analytics/issues">Report Bug</a> •
  <a href="https://github.com/AHMEDALIGHORI/smart_vision_analytics/issues">Request Feature</a>
</p>


## Suggested GitHub Topics

~~~text
python machine-learning ai html css javascript responsive-design frontend computer-vision opencv
~~~

## License

This project is available under the MIT License. See [LICENSE](LICENSE).
