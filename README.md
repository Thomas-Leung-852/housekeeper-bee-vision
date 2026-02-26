# 🐝 Housekeeper Bee Vision Service

> AI-powered OCR and Object Detection microservice for intelligent home inventory management

[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](Dockerfile)
[![Python](https://img.shields.io/badge/python-3.9-blue.svg)](requirements.txt)
[![FastAPI](https://img.shields.io/badge/FastAPI-latest-009688.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Housekeeper Bee Vision Service** is a production-ready AI microservice that provides **Optical Character Recognition (OCR)** and **Object Detection** capabilities. Built with Python FastAPI and optimized for mobile devices, it serves as the "eyes" for the Housekeeper Bee Household and Inventory Management ecosystem.

---

## 📋 Table of Contents

- [Features](#-features)
- [System Architecture](#-system-architecture)
- [Prerequisites](#-prerequisites)
- [Quick Start](#-quick-start)
- [Usage](#-usage)
- [API Integration](#-api-integration)
- [Training Custom Models](#-training-custom-models)
- [Configuration](#-configuration)
- [Troubleshooting](#-troubleshooting)
- [Tech Stack](#-tech-stack)
- [Contributing](#-contributing)

---

## ✨ Features

### 📸 OCR Scanner (EasyOCR)
* **Mobile-Optimized Interface:** Touch-friendly book scanning on iPhone Safari
* **Batch Processing:** Scan multiple books/labels in one session with custom ROI selection
* **Multi-Language Support:** Traditional Chinese and English
* **High Accuracy:** 80-95% recognition rate for Asian languages
* **Real-time Preview:** Live camera feed with freeze-frame capture and inline editing

### 🔍 Object Detection (YOLOv8)
* **Real-time Recognition:** Fast object detection using YOLOv8n
* **Smart Counting:** Automatically groups and counts unique items
* **Customizable Confidence:** Filter results by confidence threshold (default 65%)
* **Batch Detection:** Process multiple images with accumulated results
* **Custom Training:** Train your own models for specific object classes

### 🔐 Management Dashboard
* **API Key Management:** Generate keys with family codes and usage quotas
* **Job History:** Complete audit trail with 30-day auto-cleanup
* **User Management:** Multi-user support with secure authentication
* **Session Security:** 24-hour automatic session expiry
* **Test Drive UI:** Built-in camera testing for OCR and detection

### 🐳 Production-Ready
* **Single Container:** Simplified Python-only architecture 
* **Automatic SSL:** Self-signed certificates generated on first run
* **Persistent Storage:** Model caching across container restarts
* **Health Monitoring:** Startup scripts and autostart capability
* **Resource Efficient:** Runs on 2GB RAM with optimized performance

---

## 🏗️ System Architecture

```mermaid
graph TD
    subgraph Clients
        iPhone[📱 iPhone Safari<br/>Mobile Scanner]
        Web[💻 Web Browser<br/>Admin Dashboard]
        API_Client[🔌 External Apps<br/>Java/Python/etc]
    end

    subgraph Docker["🐳 Docker Container - housekeeper-bee-vision"]
        FastAPI[Python FastAPI<br/>Port 8000 HTTPS]
        
        subgraph AI["🤖 AI Engines"]
            EasyOCR[EasyOCR Engine<br/>Multi-language OCR<br/>English and Traditional Chinese]
            YOLO[YOLOv8 Detection<br/>Custom trained models<br/>Real-time inference]
        end
        
        DB[(SQLite Database<br/>Users • API Keys • Job Logs)]
        UI[Web UI<br/>Management Dashboard<br/>Test Drive Interface]
    end

    iPhone -->|HTTPS REST API| FastAPI
    Web -->|Admin Interface| UI
    API_Client -->|REST API Calls| FastAPI
    
    UI --> FastAPI
    FastAPI --> DB
    FastAPI --> EasyOCR
    FastAPI --> YOLO
    
    style EasyOCR fill:#4CAF50
    style YOLO fill:#FF9800
    style FastAPI fill:#2196F3
```

## Technology Stack Diagram

```mermaid
graph TB
    subgraph "Vision Service Tech Stack"
        Python["Python 3.9"]
        
        subgraph "Web Framework"
            FastAPI_["FastAPI"]
            Uvicorn["Uvicorn ASGI"]
        end
        
        subgraph "AI/ML"
            Easy["EasyOCR<br/>80-95% accuracy"]
            YOLO_["YOLOv8<br/>Ultralytics"]
            OpenCV["OpenCV"]
        end
        
        subgraph "Data"
            SQLAlchemy["SQLAlchemy ORM"]
            SQLite_["SQLite Database"]
        end
        
        subgraph "Infrastructure"
            Docker_["Docker Container"]
            SSL["Self-signed SSL"]
            Volume["Named Volumes"]
        end
        
        Python --> FastAPI_
        Python --> Easy
        Python --> YOLO_
        FastAPI_ --> Uvicorn
        FastAPI_ --> SQLAlchemy
        SQLAlchemy --> SQLite_
        
        Docker_ --> Volume
        Docker_ --> SSL
    end
    
    style Python fill:#3776AB,color:#fff
    style FastAPI_ fill:#009688,color:#fff
    style Easy fill:#4CAF50,color:#fff
    style YOLO_ fill:#FF9800,color:#fff
```

---

## 📋 Prerequisites

* **Operating System:** Linux (Ubuntu 24.04+ run on rpi 5 4GB)
* **Docker:** 20.10 or higher
* **Docker Compose:** 2.0 or higher
* **Hardware:**
  - RAM: 4GB recommended
  - Storage: 2GB for Docker images + models
* **Network:** Port 8000 must be available
* **Browser:** For mobile scanning, iOS Safari 14+ or Chrome 90+

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/Thomas-Leung-852/housekeeper-bee-vision.git
cd housekeeper-bee-vision
```

### 2. Goto Setup folder and run the setup.sh . It creates docker image and container and desktop startup program

```bash
cd setup
chmod +x *.sh
./setup.sh
```

### 3. Reboot

```bash
sudo reboot
```

**First startup will:**
- Generate self-signed SSL certificates automatically
- Initialize the SQLite database
- Create default admin user

### 4. Access the Service

Open your browser and navigate to:

```
https://localhost:8000/login
```

⚠️ **SSL Warning:** You'll see a security warning (normal for self-signed certificates). Click "Advanced" → "Proceed to localhost"

**Default Credentials:**
- Username: `admin`
- Password: `pwd`

### 6. Test the Features

* **OCR Scanner:** Navigate to `/ocr-view`
* **Object Detection:** Navigate to `/od-view`
* **API Keys:** Create your first API key at `/api-keys`

---

## 💻 Usage

### Mobile OCR Scanning (No Coding Required!)

The service includes a **built-in mobile-friendly web interface**:

1. Open `https://your-server-ip:8000/ocr-view` on your iPhone
2. Allow camera access when prompted
3. Select language (Traditional Chinese, English, etc.)
4. Click "Start Camera"
5. Position book/label in view
6. Click "Take Snapshot"
7. Draw ROI boxes around text to recognize
8. Click "OCR" to process
9. Edit results inline if needed
10. Click "Continue" for next item or "Finish" when done
11. Copy results as comma-separated text

### Object Detection

1. Navigate to `/od-view`
2. Start camera
3. Capture image
4. View detected objects with bounding boxes
5. Results automatically grouped by unique items
6. Export as comma-separated list

---

## 🔌 API Integration

### Generate an API Key

1. Log into the dashboard: `https://your-server:8000/login`
2. Go to **API Keys** page
3. Enter a **Family Code** (e.g., `FAM_001`) and **Quota** (e.g., `1000`)
4. Click **Generate**
5. Copy the generated key (starts with `sk_...`)

⚠️ **Important:** Save the API key immediately - it cannot be retrieved later!

---

### OCR API Endpoint

**POST** `/api/ocr`

#### Request (Form Data)
```bash
curl -X POST https://your-server:8000/api/ocr \
  -F "file=@image.jpg" \
  -F "api_key=sk_your_api_key_here" \
  -F "family_code=FAM_001" \
  -F "language=eng" \
  -F 'regions=[{"x":100,"y":100,"w":200,"h":50}]'
```

#### Parameters
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` | File | Yes | Image file (JPEG, PNG) |
| `api_key` | String | Yes | Your API key |
| `family_code` | String | Yes | Family identifier |
| `language` | String | No | OCR language: `eng`, `chi_tra` (default: `eng`) |
| `regions` | JSON Array | Yes | ROI regions as JSON: `[{"x":0,"y":0,"w":100,"h":50}]` |

#### Response
```json
{
  "status": "success",
  "family_code": "FAM_001",
  "job_id": "550e8400-e29b-41d4-a716-446655440000",
  "results": ["recognized text from region 1", "text from region 2"],
  "language": "eng",
  "engine": "easyocr"
}
```

---

### Object Detection API Endpoint

**POST** `/api/detect`

#### Request
```bash
curl -X POST https://your-server:8000/api/detect \
  -F "file=@image.jpg" \
  -F "api_key=sk_your_api_key_here" \
  -F "family_code=FAM_001"
```

#### Response
```json
{
  "status": "success",
  "family_code": "FAM_001",
  "job_id": "660e8400-e29b-41d4-a716-446655440001",
  "detections": [
    {
      "class": "book",
      "confidence": 0.95,
      "x": 120,
      "y": 80,
      "w": 150,
      "h": 200
    }
  ]
}
```

---

### Integration Examples

#### Python
```python
import requests

url = "https://your-server:8000/api/ocr"
files = {'file': open('image.jpg', 'rb')}
data = {
    'api_key': 'sk_your_key_here',
    'family_code': 'FAM_001',
    'language': 'eng',
    'regions': '[{"x":0,"y":0,"w":200,"h":50}]'
}

response = requests.post(url, files=files, data=data, verify=False)
print(response.json())
```

#### Java Spring Boot - Housekeeper Bee Household and Inventory management App 

Get it from https://github.com/Thomas-Leung-852/HousekeeperBeeWebApp

```java
// Add to application.properties
vision.api.url=https://192.168.50.102:8000
vision.api.key=sk_your_generated_key_here

```

Reboot and then log into the Housekeeper Bee. In storage management page will show "OCR Scanner" and "Object Detection" buttons.


#### JavaScript (Fetch)
```javascript
const formData = new FormData();
formData.append('file', fileInput.files[0]);
formData.append('api_key', 'sk_your_key_here');
formData.append('family_code', 'FAM_001');
formData.append('language', 'chi_tra');
formData.append('regions', JSON.stringify([{x:0, y:0, w:200, h:50}]));

fetch('https://your-server:8000/api/ocr', {
    method: 'POST',
    body: formData
})
.then(res => res.json())
.then(data => console.log(data));
```

---

## 🎓 Training Custom Models

The service includes a comprehensive **YOLO training module** for creating custom object detection models.

📂 **Training materials are in the `/training` folder**

### Training Guides Available:

#### 🟢 Beginner Guide
Perfect if you're new to YOLO or object detection.

**Location:** `/training/beginner/`

**Covers:**
- Setting up your training environment
- Collecting and labeling training images
- Organizing datasets in YOLO format
- Running your first training session
- Deploying the trained model to the service

**Sample datasets included** to get you started immediately.

👉 [Start with Beginner Guide](/training/beginner/README.md)

---

#### 🔵 Advanced User Guide
For experienced users who want to optimize their datasets.

**Location:** `/training/advance user/`

**Two methods included:**

**Method 1 - Data Augmentation**
- Expand small datasets automatically
- Generate multiple variations per image
- Preserve bounding box labels
- Script: `data-augmentation-yolo.py`

**Method 2 - Incremental Class Expansion**
- Add new classes to existing models
- Train on top of previous checkpoints
- Prevent model forgetting with class retention
- Progressive model improvement

👉 [Go to Advanced Guide](/training/advance%20user/README.md)

---

### Quick Training Overview

```bash
# 1. Prepare your dataset (YOLO format)
training/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/

# 2. Run training
python train.py --data custom.yaml --epochs 100

# 3. Deploy best.pt to the service
cp runs/train/exp/weights/best.pt backend/models/

# 4. Update detector.py to use new model
```

**Full instructions in `/training` folder.**

---

## ⚙️ Configuration

### Environment Variables

Configure in `compose.yaml`:

```yaml
environment:
  - DATABASE_URL=sqlite:////app/data/housekeeper-bee-vision.db
  - TEMPLATE_DIR=/app/frontend/templates
  - SECRET_KEY=change-me-in-production-to-random-string
  - YOLO_CONFIG_DIR=/tmp/Ultralytics
  - HTTPS_ONLY=true  # Set to false for HTTP-only (not recommended)
```

### Ports

Default: `8000` (HTTPS)

To change port, edit `compose.yaml`:
```yaml
ports:
  - "8000:8000"  # External:Internal
```

### Session & Log Settings

**Session Expiry:** 24 hours (hardcoded in `main.py`)
**Log Retention:** 30 days automatic cleanup

To adjust, modify `main.py`:
```python
# Session expiry
max_age=86400,  # 24 hours in seconds

# Log cleanup
timedelta(days=30)  # Retention period
```

---

## 🔄 Autostart Configuration

### Option 1: Linux Desktop (GUI) 🖥️

For Ubuntu/Linux Mint desktop users:

```bash
# Setup script creates ~/.config/autostart/housekeeper.desktop
./setup.sh

# To disable:
mv ~/.config/autostart/housekeeper.desktop \
   ~/.config/autostart/housekeeper.desktop.disabled

# To re-enable:
mv ~/.config/autostart/housekeeper.desktop.disabled \
   ~/.config/autostart/housekeeper.desktop
```

---

### Option 2: Docker Restart Policy (Server) 🖥️

For servers or headless systems:

```yaml
# In compose.yaml
services:
  api:
    restart: no # must set to no, you can use Housekeeper Bee Administration Page to enable/ disable the service 
```


---

## 🔧 Troubleshooting

### SSL Certificate Errors

**Issue:** Browser shows "Not Secure" or "Your connection is not private"

**Solution:** This is **normal** for self-signed certificates.
- Click "Advanced" or "Details"
- Click "Proceed to localhost" or "Accept the Risk"
- This warning appears because the certificate isn't from a trusted authority

**For production:** Use Let's Encrypt or a paid SSL certificate.

---

### EasyOCR Models Not Downloading

**Issue:** First OCR request takes 5+ minutes or appears to hang

**Solution:** This is **expected behavior!**
- EasyOCR downloads ~150MB of model files on first use
- Models are cached in Docker volume `easyocr-models`
- Subsequent requests are fast
- Check logs: `docker logs housekeeper-bee-vision -f`

IMPORTANT - first run will take a few minutes to download the models. it depends on your Internet speed.

---

### Camera Not Working on iPhone

**Issue:** Black screen or "Camera not available"

**Solutions:**
1. **Enable camera permissions:**
   - Settings → Safari → Camera → Allow
2. **Must use HTTPS:** Camera APIs require secure context
3. **Tap to focus:** Tap the text area on screen before taking snapshot
4. **Check iOS version:** Requires iOS 14.3 or higher

---

### Port 8000 Already in Use

**Issue:** 
```
Error: bind: address already in use
```

**Solutions:**

**Option A - Find what's using the port:**
```bash
sudo lsof -i :8000
# Kill the process:
sudo kill -9 <PID>
```

**Option B - Change port in compose.yaml:**
```yaml
ports:
  - "9000:8000"  # Use port 8000 instead
```

```bash
sudo ufw allow 9000
```

**Option C - allow IPv4 and IPv6 to use port 8000**
```bash
sudo ufw allow 8000
```
---

### Container Exits Immediately

**Issue:** `docker compose up` starts but container exits

**Solution:** Check logs for errors:
```bash
docker logs housekeeper-bee-vision -f

# Common causes:
# 1. Missing directories → Create: mkdir -p data ssl frontend
# 2. Permission denied → Fix: sudo chown -R $USER:$USER .
# 3. Port conflict → Change port in compose.yaml
```

---

### Low OCR Accuracy (Traditional Chinese)

**Issue:** Getting gibberish or wrong characters

**Solutions:**
1. **Tap to focus** on iPhone before taking snapshot
2. **Better lighting:** Use bright, even lighting
3. **Get closer:** Fill more of the screen with text
4. **Draw larger ROI:** Boxes should be at least 400x40 pixels
5. **Higher contrast:** Black text on white background works best
6. **Check language:** Ensure "Traditional Chinese" is selected

---

### Database is Locked

**Issue:** `database is locked` error

**Solution:**
```bash
# Stop the service
docker compose down

# Remove stale locks
rm data/*.db-shm data/*.db-wal

# Restart
sudo reboot
```

---

### Docker Build Fails

**Issue:** Build fails with package errors

**Solutions:**
1. **Clean build:**
   ```bash
   docker compose build --no-cache
   ```

2. **Check disk space:**
   ```bash
   df -h  # Need at least 2GB free
   ```

3. **Update Docker:**
   ```bash
   sudo apt update
   sudo apt install docker-ce docker-compose-plugin
   ```

---

## 💻 Tech Stack

### Backend
* **Framework:** Python 3.9 + FastAPI
* **OCR Engine:** EasyOCR (80-95% accuracy for Asian languages)
* **Object Detection:** YOLOv8 (Ultralytics)
* **Database:** SQLite with SQLAlchemy ORM
* **Image Processing:** Pillow, OpenCV, NumPy, Sharp

### Infrastructure
* **Containerization:** Docker + Docker Compose
* **Base Image:** `python:3.9-slim` (Debian-based)
* **Networking:** Internal Docker network with SSL/TLS
* **Storage:** Named volumes for persistent data and model caching
* **Process Management:** Uvicorn ASGI server

### Frontend
* **UI Framework:** Bootstrap 5 + Custom CSS (Housekeeper Bee theme)
* **Template Engine:** Jinja2
* **Mobile Optimization:** Touch events, responsive canvas, iOS Safari tested
* **JavaScript:** Vanilla JS (no framework dependencies)

### Security
* **Authentication:** Session-based with 24-hour expiry
* **API Keys:** Hashed storage, usage quotas, family-based access control
* **Password Hashing:** bcrypt with salt rounds
* **SSL/TLS:** Auto-generated self-signed certificates (upgradeable to CA-signed)
* **CORS:** Configurable cross-origin policies

### AI/ML
* **EasyOCR:** Deep learning-based OCR (LSTM + attention mechanism)
* **YOLO:** Real-time object detection (CNN-based)
* **Model Storage:** Persistent volumes with lazy-loading
* **Training:** Transfer learning from YOLOv8n pretrained weights

---

### Project Structure
```
.
├── setup                     # shell script to create docker image, docker container and desktop startup program
├── training/                 # Model training guides & scripts
│   ├── beginner/
│   ├── advance user/
|   └── README.md
└──src
    ├── backend/
    │   ├── main.py              # FastAPI application & routes
    │   ├── database.py          # SQLAlchemy models & DB setup
    │   ├── detector.py          # YOLO wrapper class
    │   ├── requirements.txt     # Python dependencies
    │   └── Dockerfile           # Container build instructions
    ├── frontend/
    │   ├── static               # css  
    │   └── templates/           # Jinja2 HTML templates
    │       ├── base.html
    │       ├── login.html
    │       ├── ocr-view.html
    │       └── od-view.html
    ├── data/                    # SQLite database (auto-created)
    ├── ssl/                     # SSL certificates (auto-generated)
    └── compose.yaml             # Docker Compose configuration

```

---

## UI

![](https://static.wixstatic.com/media/0d7edc_7aadf374e125491cab443bb8a239aa1d~mv2.png)
![](https://static.wixstatic.com/media/0d7edc_9cc73be105f5428bbabe1f9bcc4b9da0~mv2.png)
![](https://static.wixstatic.com/media/0d7edc_d19be7f1772c48b8a678e59db19cc9e7~mv2.png)



## 📄 License

This project is licensed under the AGPL-3.0 License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

* **EasyOCR** - https://github.com/JaidedAI/EasyOCR
* **Ultralytics YOLOv8** - https://github.com/ultralytics/ultralytics
* **FastAPI** - https://fastapi.tiangolo.com/

---

Made with ❤️ for the Housekeeper Bee ecosystem
