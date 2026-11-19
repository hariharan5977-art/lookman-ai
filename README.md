# 🛡️ Lookman AI — Dedicated Conversational AI Platform (CCTV & Physical Security)

**Lookman AI** is an independent, mobile-responsive conversational AI platform—built in the style of **Grok, ChatGPT, and Gemini**—specialized in **CCTV, Video Surveillance, Computer Vision, and Physical Security**.

Engineered with a clean **MVC (Model-View-Controller)** architecture and an **OpenAI-compatible REST & streaming API**.

---

## 🌟 Highlights

- **Mobile-First & Responsive Chat Experience**:
  - Slide-out navigation drawer with backdrop overlay on phones & tablets (`<= 768px`).
  - Dynamic viewport (`100dvh`) with safe-area support for iOS/Android mobile browsers and virtual keyboards.
  - Horizontally scrollable Markdown tables and syntax-highlighted code blocks that never break mobile layouts.
  - Real-time SSE typewriter streaming, conversation history, multimodal CCTV snapshot uploads, and interactive Storage & DORI calculators.
- **Clean MVC Architecture**:
  - Strict separation across `config/`, `models/`, `views/`, `controllers/`, `routes/`, and `public/`.
- **OpenAI-Compatible API (`/v1/chat/completions`)**:
  - Works out-of-the-box with official OpenAI SDKs, LangChain, and `curl`.

---

## 📁 MVC Project Structure

```text
lookman-ai/
├── config/
│   └── appConfig.js            # Centralized environment & runtime config
├── models/
│   ├── CctvKnowledgeModel.js   # Storage, bandwidth, RAID & EN 62676-4 DORI math
│   └── LookmanModel.js         # AI model registry, Gemini neural backend & offline core
├── controllers/
│   ├── chatController.js       # /v1/models, /v1/chat/completions, /api/chat/stream
│   ├── toolsController.js      # /api/tools/calculate-storage, /api/tools/calculate-dori
│   ├── healthController.js     # /api/health
│   └── viewController.js       # Renders views/index.html
├── routes/
│   ├── index.js                # Master MVC route aggregator
│   ├── viewRoutes.js           # Frontend page routes (/)
│   ├── v1Routes.js             # OpenAI-compatible routes (/v1/*)
│   └── apiRoutes.js            # Internal web app API routes (/api/*)
├── views/
│   └── index.html              # Mobile-responsive HTML view
├── public/
│   ├── css/
│   │   └── chat.css            # Responsive desktop, tablet & mobile stylesheet
│   └── js/
│       └── chat.js             # Frontend controller (SSE streaming, drawer, calculators)
├── server.js                   # Express MVC bootstrap entry point
├── package.json
├── .env.example
└── README.md
```

---

## 🚀 Available Models

| Model ID | Name | Role & Capabilities |
| :--- | :--- | :--- |
| `lookman-1.0-ultra` | **Lookman AI 1.0 Ultra** | Flagship general CCTV & security intelligence model. Sizing, architecture, troubleshooting, and forensics. |
| `lookman-1.0-vision` | **Lookman AI 1.0 Vision** | Multimodal vision model for CCTV snapshot inspection and visual scene threat analysis. |
| `lookman-1.0-code` | **Lookman AI Code & Vision Engineer** | Specialized in production Python, OpenCV, YOLOv8/v11, RTSP pipelines, and ONVIF automation. |

---

## 🛠️ Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/hariharan5977-art/lookman-ai.git
cd lookman-ai
npm install
```

### 2. Configure Environment (Optional)
```bash
cp .env.example .env
```
Set `GEMINI_API_KEY` in `.env` to activate cloud multimodal vision reasoning. Without a key, Lookman AI runs autonomously in standalone domain intelligence mode.

### 3. Run Server
```bash
npm start
```
- **Web Chat UI (Desktop & Mobile)**: `http://localhost:3000`
- **OpenAI-Compatible API**: `http://localhost:3000/v1/chat/completions`

---

## 🔌 API Usage Examples

### Python (`openai` SDK drop-in)
```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:3000/v1",
    api_key="lookman-sovereign-key"
)

response = client.chat.completions.create(
    model="lookman-1.0-ultra",
    messages=[
        {"role": "user", "content": "Calculate 30-day storage for 64 4K cameras with H.265"}
    ]
)

print(response.choices[0].message.content)
```

### cURL
```bash
curl http://localhost:3000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "lookman-1.0-ultra",
    "messages": [
      {"role": "user", "content": "Explain DORI distances for an 8mm lens on a 1/2.8 4MP sensor"}
    ]
  }'
```

---

## 🛡️ License
Proprietary to **Lookman Security Technologies**. All rights reserved.
