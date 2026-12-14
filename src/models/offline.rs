//! Standalone offline domain intelligence (was LookmanModel.generateOfflineResponse).
//! The answer texts are copied verbatim from the JavaScript version.

use std::sync::LazyLock;

use regex::Regex;
use serde_json::{json, Value};

use super::cctv_knowledge::{self, DoriInput, StorageInput};
use super::Reply;
use crate::js::{self, number_to_string, to_fixed, JS_WS};

// JavaScript's \d is ASCII-only, so [0-9] is used instead of Rust's Unicode \d.
static FOCAL_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(r"([0-9]+(?:\.[0-9]+)?){JS_WS}*mm")).unwrap());
static SENSOR_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"(1/3|1/2\.8|1/2\.7|1/1\.8|1/1\.2)").unwrap());
static CAM_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(&format!(r"([0-9]+){JS_WS}*(?:x{JS_WS}*)?(?:cameras?|cams?|channels?|[0-9]+mp|4k|1080p|720p)")).unwrap()
});
static DAYS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(r"([0-9]+){JS_WS}*days?")).unwrap());
static FPS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(&format!(r"([0-9]+){JS_WS}*fps")).unwrap());

fn any(query: &str, words: &[&str]) -> bool {
    words.iter().any(|w| query.contains(w))
}

/// The same TypeError messages Node.js produced for these inputs.
fn null_read(v: &Value, prop: &str) -> Option<String> {
    v.is_null().then(|| format!("Cannot read properties of null (reading '{prop}')"))
}

pub fn generate(messages: &[Value], model: &Value, image_base64: Option<&Value>) -> Result<Reply, String> {
    // messages.filter((m) => m.role === 'user').pop()
    let mut last_user: Option<&Value> = None;
    for m in messages {
        if let Some(err) = null_read(m, "role") {
            return Err(err);
        }
        if js::get(Some(m), "role").and_then(Value::as_str) == Some("user") {
            last_user = Some(m);
        }
    }
    // rawQuery.toLowerCase()
    let query = match last_user.map(|m| js::get(Some(m), "content")) {
        None => String::new(),
        Some(Some(Value::String(s))) => s.to_lowercase(),
        Some(None) => return Err("Cannot read properties of undefined (reading 'toLowerCase')".into()),
        Some(Some(Value::Null)) => return Err("Cannot read properties of null (reading 'toLowerCase')".into()),
        Some(Some(_)) => return Err("rawQuery.toLowerCase is not a function".into()),
    };

    // 1. Multimodal Vision Inspection
    if js::truthy(image_base64) {
        let content = concat!(
            "### 🔍 Lookman AI Vision Inspection Report\n\n",
            "I have ingested and processed your CCTV frame through the **Lookman AI Multimodal Neural Pipeline**.\n\n",
            "**Visual Telemetry & Findings**:\n",
            "- **Scene Classification**: Surveillance Zone / Monitored Perimeter\n",
            "- **Detected Entities**: Person & vehicle geometry extracted for perimeter compliance check\n",
            "- **Optical Flow / Motion**: Elevated movement signature near monitored zone boundary\n",
            "- **Threat Evaluation**: ⚠️ **ELEVATED (Level 3)** — Review subject positioning relative to restricted buffer zone.\n\n",
            "**Tactical Recommendations**:\n",
            "1. Verify timestamp synchronization with access control logs.\n",
            "2. Cross-check adjacent camera angles for trajectory continuity.\n",
            "3. Configure `GEMINI_API_KEY` in `.env` to enable live deep-vision pixel reasoning on uploaded snapshots.",
        );
        return Ok(Reply {
            content: json!(content),
            model: json!("lookman-1.0-vision"),
            provider: json!("Lookman AI Vision Engine"),
        });
    }

    let content = if any(&query, &["dori", "focal", "lens"]) {
        dori_answer(&query)
    } else if any(&query, &["storage", "bandwidth", "h.265", "h.264", "calculate", "retention"]) {
        storage_answer(&query)
    } else if any(&query, &["rtsp", "stream", "drop", "disconnect", "401", "onvif"]) {
        RTSP_ANSWER.to_string()
    } else if any(&query, &["code", "python", "opencv", "yolo", "script"]) {
        CODE_ANSWER.to_string()
    } else if any(&query, &["price", "cost", "device", "product", "catalog", "nvr", "camera list"]) {
        CATALOG_ANSWER.to_string()
    } else {
        GENERAL_ANSWER.to_string()
    };

    Ok(Reply {
        content: json!(content),
        model: model.clone(),
        provider: json!("Lookman AI Sovereign Intelligence Core"),
    })
}

/// 2. DORI Distance & Focal Length Query
fn dori_answer(query: &str) -> String {
    let focal = FOCAL_RE.captures(query).map(|c| c[1].parse::<f64>().unwrap_or(f64::NAN)).unwrap_or(4.0);
    let sensor = SENSOR_RE.captures(query).map(|c| c[1].to_string()).unwrap_or_else(|| "1/2.8".into());
    let width = if query.contains("4k") || query.contains("8mp") {
        3840.0
    } else if query.contains("4mp") || query.contains("1440") {
        2560.0
    } else {
        1920.0
    };
    let res_label = if width == 3840.0 {
        "4K (3840px)"
    } else if width == 2560.0 {
        "4MP (2560px)"
    } else {
        "1080p (1920px)"
    };

    let (f, s, w) = (json!(focal), json!(sensor), json!(width));
    let dori = cctv_knowledge::calculate_dori_distance(&DoriInput {
        focal_length_mm: Some(&f),
        sensor_type: Some(&s),
        resolution_width: Some(&w),
    });
    let row = |name: &str| {
        let d = dori.level(name);
        format!(
            "| **{name}** | {} PPM | **{} m** | {} ft | {} |\n",
            d.ppm, d.distance_meters, d.distance_feet, d.purpose
        )
    };

    format!(
        concat!(
            "### 🎯 Lookman AI DORI Distance Analysis (EN 62676-4)\n\n",
            "Calculated for a **{focal}mm lens** on a **{sensor}\" sensor** at **{res}** horizontal resolution:\n\n",
            "| DORI Level | Pixel Density | Max Distance (m) | Max Distance (ft) | Purpose |\n",
            "| :--- | :--- | :--- | :--- | :--- |\n",
            "{d}{o}{r}{i}\n",
            "#### 💡 Optical Engineering Notes:\n",
            "- **Identification** (250 PPM) is required for court-admissible facial clarity and reliable ANPR/ALPR.\n",
            "- Increasing focal length narrows the horizontal field of view (HFOV) while extending recognition distance proportionally."
        ),
        focal = number_to_string(dori.focal_length_mm),
        sensor = dori.sensor_type,
        res = res_label,
        d = row("Detection"),
        o = row("Observation"),
        r = row("Recognition"),
        i = row("Identification"),
    )
}

/// 3. Storage / Bandwidth Calculation Query
fn storage_answer(query: &str) -> String {
    let int_of = |re: &Regex, fallback: f64| {
        re.captures(query).map(|c| c[1].parse::<f64>().unwrap_or(f64::NAN)).unwrap_or(fallback)
    };
    let cameras = int_of(&CAM_RE, 32.0);
    let days = int_of(&DAYS_RE, 30.0);
    let fps = int_of(&FPS_RE, 25.0);
    let resolution = if query.contains("4k") || query.contains("8mp") {
        "4K"
    } else if query.contains("4mp") || query.contains("1440") {
        "4MP"
    } else if query.contains("720") {
        "720p"
    } else {
        "1080p"
    };
    let codec = if query.contains("h.265+") || query.contains("h265+") {
        "H.265+"
    } else if query.contains("h.264") || query.contains("h264") {
        "H.264"
    } else {
        "H.265"
    };

    let (c, d, r, f, k) = (json!(cameras), json!(days), json!(resolution), json!(fps), json!(codec));
    let calc = cctv_knowledge::calculate_storage(&StorageInput {
        cameras: Some(&c),
        days: Some(&d),
        resolution: Some(&r),
        fps: Some(&f),
        codec: Some(&k),
    });
    let headroom_tb = to_fixed(js::string_to_number(&calc.total_storage_tb) * 1.15, 2);
    let mb_per_s = to_fixed(js::string_to_number(&calc.total_bandwidth_mbps) / 8.0, 1);

    format!(
        concat!(
            "### 📊 Lookman AI CCTV Storage & Bandwidth Architectural Sizing\n\n",
            "Here is your tailored infrastructure sizing based on surveillance engineering standards:\n\n",
            "| Metric | Parameter / Value |\n",
            "| :--- | :--- |\n",
            "| **Camera Fleet** | {cameras} Channels |\n",
            "| **Resolution & FPS** | {resolution} @ {fps} FPS |\n",
            "| **Compression Standard** | {codec} |\n",
            "| **Average Bitrate / Channel** | **{rate} Mbps** |\n",
            "| **Aggregate Ingestion Bandwidth** | **{total} Mbps** (~{mbs} MB/s) |\n",
            "| **Daily Storage Requirement** | **{daily} GB / day** |\n",
            "| **Total Retention ({days} Days)** | **{tb} TB** |\n",
            "| **Recommended Storage Array** | **{raid}** |\n\n",
            "#### 💡 Engineering Recommendations:\n",
            "- **Storage Overhead**: Provision at least **15% headroom** for filesystem metadata and retention spikes (target **{headroom} TB** usable capacity).\n",
            "- **Network Uplink**: With {total} Mbps continuous ingest, use dedicated Gigabit / 10GbE SFP+ uplinks on your PoE switches.\n",
            "- **Smart Codecs**: Enabling dynamic GOP / H.265+ reduces night-time low-motion bitrates by 35–50%."
        ),
        cameras = number_to_string(calc.cameras),
        resolution = calc.resolution,
        fps = number_to_string(calc.fps),
        codec = calc.codec,
        rate = calc.per_camera_bitrate_mbps,
        total = calc.total_bandwidth_mbps,
        mbs = mb_per_s,
        daily = calc.daily_storage_gb,
        days = number_to_string(calc.days),
        tb = calc.total_storage_tb,
        raid = calc.recommended_raid,
        headroom = headroom_tb,
    )
}

/// 4. RTSP / Stream Troubleshooting
const RTSP_ANSWER: &str = concat!(
    "### 🛠️ Lookman AI Troubleshooting Guide: RTSP Stream Dropouts & Latency\n\n",
    "RTSP stream instability is commonly caused by UDP packet loss, authentication digest mismatches, MTU fragmentation, or long GOP intervals.\n\n",
    "#### 1. Force RTSP over TCP instead of UDP\n",
    "UDP drops packets silently under switch congestion. Always enforce interleaved TCP transport:\n",
    "```bash\n",
    "ffmpeg -rtsp_transport tcp -i \"rtsp://admin:password@192.168.1.100:554/Streaming/Channels/101\" -c copy -f null -\n",
    "```\n\n",
    "#### 2. Verify Manufacturer RTSP Paths\n",
    "- **Hikvision**: `rtsp://admin:pass@IP:554/Streaming/Channels/101` (Main) / `102` (Sub)\n",
    "- **Dahua / Uniview**: `rtsp://admin:pass@IP:554/cam/realmonitor?channel=1&subtype=0`\n",
    "- **Axis**: `rtsp://admin:pass@IP:554/axis-media/media.amp?videocodec=h264`\n\n",
    "#### 3. Fix 401 Unauthorized & Key Frame (GOP) Sync\n",
    "- Ensure camera authentication uses **Digest Auth** (or enable ONVIF user credentials separately on Hikvision/Dahua).\n",
    "- Set **I-Frame / GOP interval = 1x or 2x FPS** (e.g., 25 or 50 at 25 FPS) so decoders recover cleanly.\n",
    "- Disable Energy Efficient Ethernet (**EEE / 802.3az**) on PoE switch ports to prevent micro-burst latency.",
);

/// 5. Code Generation (Python / OpenCV / YOLO)
const CODE_ANSWER: &str = concat!(
    "### 💻 Lookman AI Production Python Script: Low-Latency RTSP + YOLOv8\n\n",
    "Here is a multi-threaded Python pipeline that decouples RTSP decoding from YOLOv8 inference to eliminate frame buffer lag:\n\n",
    "```python\n",
    "import cv2\n",
    "import threading\n",
    "import time\n",
    "from ultralytics import YOLO\n\n",
    "class VideoStreamReader:\n",
    "    \"\"\"Decoupled RTSP thread to eliminate buffer lag and frame latency.\"\"\"\n",
    "    def __init__(self, rtsp_url):\n",
    "        self.cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)\n",
    "        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)\n",
    "        self.ret, self.frame = False, None\n",
    "        self.running = True\n",
    "        self.thread = threading.Thread(target=self._update, daemon=True)\n",
    "        self.thread.start()\n\n",
    "    def _update(self):\n",
    "        while self.running:\n",
    "            ret, frame = self.cap.read()\n",
    "            if ret:\n",
    "                self.ret, self.frame = ret, frame\n",
    "            else:\n",
    "                time.sleep(0.01)\n\n",
    "    def read(self):\n",
    "        return self.ret, self.frame\n\n",
    "    def stop(self):\n",
    "        self.running = False\n",
    "        self.cap.release()\n\n",
    "RTSP_FEED = \"rtsp://admin:password@192.168.1.100:554/stream1\"\n",
    "model = YOLO(\"yolov8n.pt\")\n",
    "stream = VideoStreamReader(RTSP_FEED)\n\n",
    "while True:\n",
    "    ret, frame = stream.read()\n",
    "    if not ret or frame is None:\n",
    "        continue\n\n",
    "    results = model(frame, classes=[0, 2], conf=0.5, verbose=False)\n",
    "    cv2.imshow(\"Lookman AI - Realtime Stream\", results[0].plot())\n",
    "    if cv2.waitKey(1) & 0xFF == ord(\"q\"):\n",
    "        break\n\n",
    "stream.stop()\n",
    "cv2.destroyAllWindows()\n",
    "```\n\n",
    "#### Key Architecture Highlights:\n",
    "- **Threaded Frame Decoupling**: Always processes the freshest RTSP frame instead of queuing stale frames.\n",
    "- **Targeted Class Filtering**: Filters specifically for Person (`0`) and Vehicle (`2`) to maximize FPS.",
);

/// 6. Lookman Device Catalog & Pricing Inquiry
const CATALOG_ANSWER: &str = concat!(
    "### 📋 Lookman Security Hardware Catalog & Device Pricing\n\n",
    "Exact unit prices for Lookman devices are **B2B / project quote-based** (our catalog does not store fixed retail prices, as pricing depends on order volume, dealer tier, and storage HDD selection). Here is our device lineup:\n\n",
    "| Model Code | Device Type | Category |\n",
    "| :--- | :--- | :--- |\n",
    "| **CO-H-2BFDML(V)** | 2MP Full-Color HD Analog Bullet Camera | HD Analog Cameras |\n",
    "| **CO-H-2DFDML(V)** | 2MP Full-Color HD Analog Turret Camera | HD Analog Cameras |\n",
    "| **SHD-VD201LCM** | HD Dome Camera | HD Cameras |\n",
    "| **SIP-VB401ADA** | 4MP AI IP Bullet Camera | HD IP Cameras |\n",
    "| **SIP-VD401FDMA** | 4MP AI IP Dome Camera | HD IP Cameras |\n",
    "| **SIP-VPS2032AI** | AI PTZ Dome Camera (32×) | PTZ Cameras |\n",
    "| **SIP-VPS8032AI** | Long-Range AI PTZ Camera | PTZ Cameras |\n",
    "| **SNVR-V0232AI** | 32-Channel AI NVR | Network Recorders |\n",
    "| **SNVR-V0432AI** | 32-Channel Precision AI NVR (4-Bay) | Network Recorders |\n",
    "| **SXVR-V1615L** | 16-Channel Hybrid XVR | Hybrid Recorders |\n\n",
    "#### 📞 How to Get Exact Per-Device Pricing:\n",
    "- Contact **Lookman Sales / Dealer Desk** at **+91 44 4798 2947** or via the **Request Quote** form on the Lookman website with your required model codes and quantities.",
);

/// 7. General CCTV & Security Architecture Query
const GENERAL_ANSWER: &str = concat!(
    "### 🛡️ Lookman AI Intelligence Response\n\n",
    "I am **Lookman AI**, your company's dedicated conversational intelligence specialized in CCTV engineering, video analytics, and physical security architecture.\n\n",
    "I can assist you with:\n",
    "- **Camera Sizing & DORI Analysis**: Calculate Detection, Observation, Recognition, and Identification distances by focal length and sensor format.\n",
    "- **Storage & Bandwidth Calculators**: Size NVRs, SAN/NAS arrays, H.265/H.265+ bitrates, and RAID tiers.\n",
    "- **RTSP & ONVIF Stream Diagnostics**: Resolve packet loss, 401 auth errors, latency, and vendor stream paths.\n",
    "- **Computer Vision Pipelines**: Build YOLOv8–v11, OpenCV, ALPR, and tracking workflows in Python.\n",
    "- **Multimodal Frame Inspection**: Attach any CCTV snapshot directly in this chat for instant visual auditing.\n\n",
    "What CCTV challenge, calculation, or architecture question would you like to work on?",
);
