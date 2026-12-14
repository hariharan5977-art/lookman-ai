//! CCTV Knowledge Model (was models/CctvKnowledgeModel.js).
//! Domain calculations for CCTV storage, bandwidth, RAID sizing, and EN 62676-4 DORI lens distances.

use serde_json::{json, Map, Value};

use crate::js::{self, num_value, to_fixed};

pub struct DoriLevel {
    pub name: &'static str,
    pub ppm: u32,
    pub description: &'static str,
}

pub const DORI: [DoriLevel; 4] = [
    DoriLevel { name: "Detection", ppm: 25, description: "Determine whether a person or vehicle is present." },
    DoriLevel {
        name: "Observation",
        ppm: 62,
        description: "See characteristic details such as clothing color or vehicle type.",
    },
    DoriLevel {
        name: "Recognition",
        ppm: 125,
        description: "Recognize with high confidence whether an individual was seen before.",
    },
    DoriLevel {
        name: "Identification",
        ppm: 250,
        description: "Identify beyond a reasonable doubt (court-admissible facial clarity).",
    },
];

/// Average bitrates (Mbps) by resolution and codec.
fn bitrate_mbps(resolution: &str, codec: &str) -> Option<f64> {
    let row: &[(&str, f64)] = match resolution {
        "720p" => &[("H.264", 2.0), ("H.265", 1.0), ("H.265+", 0.6)],
        "1080p" => &[("H.264", 4.0), ("H.265", 2.0), ("H.265+", 1.2)],
        "4MP" => &[("H.264", 8.0), ("H.265", 4.0), ("H.265+", 2.4)],
        "4K" => &[("H.264", 16.0), ("H.265", 8.0), ("H.265+", 4.5)],
        _ => return None,
    };
    row.iter().find(|(c, _)| *c == codec).map(|(_, r)| *r)
}

fn sensor_width_mm(sensor: &str) -> Option<f64> {
    match sensor {
        "1/3" => Some(4.8),
        "1/2.8" => Some(5.18),
        "1/2.7" => Some(5.37),
        "1/1.8" => Some(7.18),
        "1/1.2" => Some(10.67),
        _ => None,
    }
}

/// Object keys are strings in JavaScript: `TABLE[value]` looks up `String(value)`.
fn key_of(v: Option<&Value>) -> Option<String> {
    v.map(js::to_js_string)
}

/// Inputs as JSON values, exactly as received (missing = `undefined`).
#[derive(Default)]
pub struct StorageInput<'a> {
    pub cameras: Option<&'a Value>,
    pub days: Option<&'a Value>,
    pub resolution: Option<&'a Value>,
    pub fps: Option<&'a Value>,
    pub codec: Option<&'a Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct StorageResult {
    pub cameras: f64,
    pub days: f64,
    pub resolution: String,
    pub fps: f64,
    pub codec: String,
    pub per_camera_bitrate_mbps: String,
    pub total_bandwidth_mbps: String,
    pub daily_storage_gb: String,
    pub total_storage_tb: String,
    pub recommended_raid: &'static str,
}

impl StorageResult {
    pub fn to_json(&self) -> Value {
        json!({
            "cameras": num_value(self.cameras),
            "days": num_value(self.days),
            "resolution": self.resolution,
            "fps": num_value(self.fps),
            "codec": self.codec,
            "perCameraBitrateMbps": self.per_camera_bitrate_mbps,
            "totalBandwidthMbps": self.total_bandwidth_mbps,
            "dailyStorageGB": self.daily_storage_gb,
            "totalStorageTB": self.total_storage_tb,
            "recommendedRAID": self.recommended_raid,
        })
    }
}

/// Calculate CCTV retention storage & network bandwidth requirements.
pub fn calculate_storage(input: &StorageInput) -> StorageResult {
    // Defaults apply to undefined; Number(x) || default handles the rest.
    let safe_cameras = js::number_or(input.cameras, 16.0).max(1.0);
    let safe_days = js::number_or(input.days, 30.0).max(1.0);
    let safe_fps = js::number_or(input.fps, 25.0).max(1.0);

    let resolution = key_of(input.resolution).unwrap_or_else(|| "1080p".into());
    let normalized_res = if bitrate_mbps(&resolution, "H.265").is_some() { resolution } else { "1080p".into() };
    let codec = key_of(input.codec).unwrap_or_else(|| "H.265".into());
    let normalized_codec = if bitrate_mbps(&normalized_res, &codec).is_some() { codec } else { "H.265".into() };

    let rate_mbps = bitrate_mbps(&normalized_res, &normalized_codec).unwrap() * (safe_fps / 25.0);
    let total_mbps = safe_cameras * rate_mbps;

    // Megabits per second -> Gigabytes per day: (Mbps * 86400) / 8000
    let gb_per_day = (total_mbps * 86400.0) / 8000.0;
    let total_gb = gb_per_day * safe_days;
    let total_tb = js::string_to_number(&to_fixed(total_gb / 1024.0, 2));

    StorageResult {
        cameras: safe_cameras,
        days: safe_days,
        resolution: normalized_res,
        fps: safe_fps,
        codec: normalized_codec,
        per_camera_bitrate_mbps: to_fixed(rate_mbps, 2),
        total_bandwidth_mbps: to_fixed(total_mbps, 2),
        daily_storage_gb: to_fixed(gb_per_day, 1),
        total_storage_tb: to_fixed(total_tb, 2),
        recommended_raid: if total_tb > 20.0 { "RAID 6 (Dual parity with hot spare)" } else { "RAID 5" },
    }
}

#[derive(Default)]
pub struct DoriInput<'a> {
    pub focal_length_mm: Option<&'a Value>,
    pub sensor_type: Option<&'a Value>,
    pub resolution_width: Option<&'a Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DoriDistance {
    pub level: &'static str,
    pub distance_meters: String,
    pub distance_feet: String,
    pub ppm: u32,
    pub purpose: &'static str,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DoriResult {
    pub focal_length_mm: f64,
    pub sensor_type: String,
    pub resolution_width: f64,
    /// In DORI order: Detection, Observation, Recognition, Identification.
    pub distances: Vec<DoriDistance>,
}

impl DoriResult {
    pub fn level(&self, name: &str) -> &DoriDistance {
        self.distances.iter().find(|d| d.level == name).expect("all four DORI levels are always present")
    }

    pub fn to_json(&self) -> Value {
        let mut distances = Map::new();
        for d in &self.distances {
            distances.insert(
                d.level.to_string(),
                json!({
                    "distanceMeters": d.distance_meters,
                    "distanceFeet": d.distance_feet,
                    "ppm": d.ppm,
                    "purpose": d.purpose,
                }),
            );
        }
        json!({
            "focalLengthMm": num_value(self.focal_length_mm),
            "sensorType": self.sensor_type,
            "resolutionWidth": num_value(self.resolution_width),
            "distances": distances,
        })
    }
}

/// EN 62676-4 DORI distances. Formula: distanceMeters = (resolutionWidth * focalLengthMm) / (PPM * sensorWidthMm)
pub fn calculate_dori_distance(input: &DoriInput) -> DoriResult {
    let safe_focal = js::number_or(input.focal_length_mm, 4.0).max(1.0);
    let safe_width = js::number_or(input.resolution_width, 1920.0).max(640.0);
    let sensor = key_of(input.sensor_type).unwrap_or_else(|| "1/2.8".into());
    let known = sensor_width_mm(&sensor);
    let sensor_width = known.unwrap_or(5.18);

    let distances = DORI
        .iter()
        .map(|level| {
            let distance = (safe_width * safe_focal) / (f64::from(level.ppm) * sensor_width);
            DoriDistance {
                level: level.name,
                distance_meters: to_fixed(distance, 1),
                distance_feet: to_fixed(distance * 3.28084, 1),
                ppm: level.ppm,
                purpose: level.description,
            }
        })
        .collect();

    DoriResult {
        focal_length_mm: safe_focal,
        sensor_type: if known.is_some() { sensor } else { "1/2.8".into() },
        resolution_width: safe_width,
        distances,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_matches_the_javascript_results() {
        let v = |x: serde_json::Value| x;
        let (c, d) = (v(json!(16)), v(json!(30)));
        let r = calculate_storage(&StorageInput { cameras: Some(&c), days: Some(&d), ..Default::default() });
        assert_eq!(r.per_camera_bitrate_mbps, "2.00");
        assert_eq!(r.total_bandwidth_mbps, "32.00");
        assert_eq!(r.daily_storage_gb, "345.6");
        assert_eq!(r.total_storage_tb, "10.13");
        assert_eq!(r.recommended_raid, "RAID 5");

        // The case lookman-ai-v1 got wrong: 16 cameras at 4 Mbps (1080p H.264) for 30 days is about 20 TB.
        let codec = json!("H.264");
        let r = calculate_storage(&StorageInput {
            cameras: Some(&c),
            days: Some(&d),
            codec: Some(&codec),
            ..Default::default()
        });
        assert_eq!(r.total_bandwidth_mbps, "64.00");
        assert_eq!(r.total_storage_tb, "20.25");
        assert_eq!(r.recommended_raid, "RAID 6 (Dual parity with hot spare)");
    }

    #[test]
    fn storage_falls_back_like_javascript() {
        let bad = json!("abc");
        let res = json!("8K");
        let zero = json!(0);
        let r = calculate_storage(&StorageInput {
            cameras: Some(&bad),
            resolution: Some(&res),
            fps: Some(&zero),
            ..Default::default()
        });
        assert_eq!((r.cameras, r.fps, r.resolution.as_str(), r.codec.as_str()), (16.0, 25.0, "1080p", "H.265"));
        let neg = json!(-5);
        let r = calculate_storage(&StorageInput { cameras: Some(&neg), ..Default::default() });
        assert_eq!(r.cameras, 1.0);
    }

    #[test]
    fn dori_matches_the_javascript_results() {
        let r = calculate_dori_distance(&DoriInput::default());
        assert_eq!(r.sensor_type, "1/2.8");
        assert_eq!(r.level("Detection").distance_meters, "59.3");
        assert_eq!(r.level("Identification").distance_meters, "5.9");
        assert_eq!(r.level("Detection").distance_feet, "194.6");
    }
}
