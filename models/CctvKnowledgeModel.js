/**
 * Lookman AI - CCTV Knowledge Model (MVC Model Layer)
 * Domain calculations for CCTV storage, bandwidth, RAID sizing, and DORI lens distances.
 */

class CctvKnowledgeModel {
  static DORI = {
    Detection: {
      ppm: 25,
      description: 'Determine whether a person or vehicle is present.'
    },
    Observation: {
      ppm: 62,
      description: 'See characteristic details such as clothing color or vehicle type.'
    },
    Recognition: {
      ppm: 125,
      description: 'Recognize with high confidence whether an individual was seen before.'
    },
    Identification: {
      ppm: 250,
      description: 'Identify beyond a reasonable doubt (court-admissible facial clarity).'
    }
  };

  static BITRATES_MBPS = {
    '720p': { 'H.264': 2.0, 'H.265': 1.0, 'H.265+': 0.6 },
    '1080p': { 'H.264': 4.0, 'H.265': 2.0, 'H.265+': 1.2 },
    '4MP': { 'H.264': 8.0, 'H.265': 4.0, 'H.265+': 2.4 },
    '4K': { 'H.264': 16.0, 'H.265': 8.0, 'H.265+': 4.5 }
  };

  static SENSOR_WIDTHS_MM = {
    '1/3': 4.8,
    '1/2.8': 5.18,
    '1/2.7': 5.37,
    '1/1.8': 7.18,
    '1/1.2': 10.67
  };

  /**
   * Calculate CCTV retention storage & network bandwidth requirements.
   */
  static calculateStorage({
    cameras = 16,
    days = 30,
    resolution = '1080p',
    fps = 25,
    codec = 'H.265'
  } = {}) {
    const safeCameras = Math.max(1, Number(cameras) || 16);
    const safeDays = Math.max(1, Number(days) || 30);
    const safeFps = Math.max(1, Number(fps) || 25);
    const normalizedRes = this.BITRATES_MBPS[resolution] ? resolution : '1080p';
    const normalizedCodec = this.BITRATES_MBPS[normalizedRes][codec] ? codec : 'H.265';

    const rateMbps = this.BITRATES_MBPS[normalizedRes][normalizedCodec] * (safeFps / 25);
    const totalMbps = safeCameras * rateMbps;

    // Megabits per second -> Gigabytes per day: (Mbps * 86400) / 8000
    const gbPerDay = (totalMbps * 86400) / 8000;
    const totalGB = gbPerDay * safeDays;
    const totalTB = Number((totalGB / 1024).toFixed(2));

    return {
      cameras: safeCameras,
      days: safeDays,
      resolution: normalizedRes,
      fps: safeFps,
      codec: normalizedCodec,
      perCameraBitrateMbps: rateMbps.toFixed(2),
      totalBandwidthMbps: totalMbps.toFixed(2),
      dailyStorageGB: gbPerDay.toFixed(1),
      totalStorageTB: totalTB.toFixed(2),
      recommendedRAID: totalTB > 20 ? 'RAID 6 (Dual parity with hot spare)' : 'RAID 5'
    };
  }

  /**
   * Calculate EN 62676-4 DORI distances for a given lens focal length, sensor size, and resolution width.
   * Formula: distanceMeters = (resolutionWidth * focalLengthMm) / (PPM * sensorWidthMm)
   */
  static calculateDoriDistance({
    focalLengthMm = 4.0,
    sensorType = '1/2.8',
    resolutionWidth = 1920
  } = {}) {
    const safeFocal = Math.max(1.0, Number(focalLengthMm) || 4.0);
    const safeWidth = Math.max(640, Number(resolutionWidth) || 1920);
    const sensorWidthMm = this.SENSOR_WIDTHS_MM[sensorType] || this.SENSOR_WIDTHS_MM['1/2.8'];

    const distances = {};
    for (const [level, data] of Object.entries(this.DORI)) {
      const distance = (safeWidth * safeFocal) / (data.ppm * sensorWidthMm);
      distances[level] = {
        distanceMeters: distance.toFixed(1),
        distanceFeet: (distance * 3.28084).toFixed(1),
        ppm: data.ppm,
        purpose: data.description
      };
    }

    return {
      focalLengthMm: safeFocal,
      sensorType: this.SENSOR_WIDTHS_MM[sensorType] ? sensorType : '1/2.8',
      resolutionWidth: safeWidth,
      distances
    };
  }
}

module.exports = CctvKnowledgeModel;
