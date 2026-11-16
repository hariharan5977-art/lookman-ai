# 🛡️ Lookman AI — Dedicated Conversational AI Platform (CCTV & Physical Security)

**Lookman AI** is an independent, dedicated AI foundation and conversational intelligence system—engineered in the vein of **Grok, ChatGPT, and Gemini**—uniquely specialized in the **CCTV, Video Surveillance, Computer Vision, and Physical Security** domain.

---

## 🌟 What is Lookman AI?

Lookman AI is **not a VMS** (Video Management System). It is a **dedicated Conversational AI and Multimodal LLM platform**:
1. **Chat UI (ChatGPT & Grok Experience)**:
   - Modern conversation interface with multi-session history, model switcher, and code formatting.
   - **Multimodal CCTV Vision**: Attach snapshots, blueprints, and CCTV frames directly into the chat for automated forensic threat analysis.
   - **CCTV Engineering Calculators**: Storage, bandwidth, and DORI lens distance calculators built directly into the UI.
2. **OpenAI-Compatible Foundation API (`/v1/chat/completions`)**:
   - Acts as a drop-in AI model backend for external apps, Python scripts, NVR integrations, and security automation pipelines.
3. **Deep CCTV Domain Expertise**:
   - Hardware engineering (Sensors, Lux, WDR, PoE, Starlight, Focal Lengths, DORI EN 62676-4 standards).
   - Streaming protocols (RTSP over TCP/UDP, ONVIF Profile S/G/T/M, H.264/H.265/H.265+, WebRTC).
   - Video Analytics & Computer Vision (YOLOv8-v11, ByteTrack, OpenCV pipelines, ANPR/ALPR, intrusion zones).
   - Forensics, chain of custody, and NDAA compliance.

---

## 🚀 Available Models

| Model ID | Name | Role & Capabilities |
| :--- | :--- | :--- |
| `lookman-1.0-ultra` | **Lookman AI 1.0 Ultra** | Flagship general CCTV & security intelligence model. Sizing, architecture, troubleshooting, and forensics. |
| `lookman-1.0-vision` | **Lookman AI 1.0 Vision** | Multimodal vision model for CCTV snapshot inspection, anomaly detection, and visual scene threat analysis. |
| `lookman-1.0-code` | **Lookman AI Code & Vision Engineer** | Specialized in writing production Python, OpenCV, RTSP ingestion pipelines, and ONVIF automation. |

---

## 🛠️ Quick Start

### 1. Launch Lookman AI Server
```bash
# Navigate to the workspace
cd "d:\New folder (5)"

# Start Lookman AI
npm start
```
The server will boot at:
* **Web Chat Interface**: `http://localhost:3000`
* **OpenAI-Compatible API**: `http://localhost:3000/v1/chat/completions`

### 2. (Optional) Enable Cloud Multimodal Vision (Gemini Engine)
Open `.env` and provide your Gemini API key:
```ini
PORT=3000
GEMINI_API_KEY=your_gemini_api_key_here
```
*(Note: If no API key is provided, Lookman AI runs autonomously in high-precision offline domain intelligence mode).*

---

## 🔌 API Usage Examples

### Python (using standard `openai` library with Lookman AI as drop-in)
```python
from openai import OpenAI

# Point client to Lookman AI's local server
client = OpenAI(
    base_url="http://localhost:3000/v1",
    api_key="lookman-sovereign-key" # Any dummy key
)

response = client.chat.completions.create(
    model="lookman-1.0-ultra",
    messages=[
        {"role": "user", "content": "Calculate 30-day storage for 64 4K cameras with H.265"}
    ]
)

print(response.choices[0].message.content)
```

### cURL Request
```bash
curl http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lookman-1.0-ultra",
    "messages": [
      {"role": "user", "content": "How do I fix RTSP stream dropping every 10 seconds on Dahua NVR?"}
    ]
  }'
```

---

## 🛡️ License
Proprietary to **Lookman Security Technologies**. All rights reserved.
