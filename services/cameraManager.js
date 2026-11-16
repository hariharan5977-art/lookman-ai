/**
 * Lookman AI - Camera & Video Stream Manager
 * Handles camera profiles, zone restrictions, stream feeds, and detection telemetry.
 */

class CameraManager {
  constructor(alertManager) {
    this.alertManager = alertManager;
    this.cameras = [
      {
        id: 'cam-01',
        name: 'Main Gate & Entry Barrier',
        location: 'Zone 1 - Main North Entrance',
        status: 'ONLINE',
        fps: 30,
        resolution: '1920x1080',
        rtspUrl: 'rtsp://admin:lookman2026@192.168.1.101:554/stream1',
        analytics: ['Person Detection', 'License Plate (ANPR)', 'Barrier Breach'],
        zone: {
          name: 'Access Control Zone',
          polygon: [[0.15, 0.55], [0.85, 0.55], [0.95, 0.95], [0.05, 0.95]]
        },
        objectsDetected: 2,
        threatLevel: 'NORMAL'
      },
      {
        id: 'cam-02',
        name: 'Warehouse Perimeter Fence',
        location: 'Zone 2 - West Warehouse Boundary',
        status: 'ONLINE',
        fps: 25,
        resolution: '1920x1080',
        rtspUrl: 'rtsp://admin:lookman2026@192.168.1.102:554/stream1',
        analytics: ['Perimeter Fence Crossing', 'Loitering Alert', 'Thermal Motion'],
        zone: {
          name: 'Restricted Fence Buffer',
          polygon: [[0.10, 0.30], [0.90, 0.30], [0.95, 0.75], [0.05, 0.75]]
        },
        objectsDetected: 1,
        threatLevel: 'WARNING'
      },
      {
        id: 'cam-03',
        name: 'High-Security Server Room',
        location: 'Zone 3 - Datacenter Vault Level -1',
        status: 'ONLINE',
        fps: 30,
        resolution: '2560x1440',
        rtspUrl: 'rtsp://admin:lookman2026@192.168.1.103:554/stream1',
        analytics: ['Tailgating Detection', 'Unauthorized Personnel', 'Unattended Bag'],
        zone: {
          name: 'Strict Vault Perimeter',
          polygon: [[0.25, 0.40], [0.75, 0.40], [0.85, 0.85], [0.15, 0.85]]
        },
        objectsDetected: 1,
        threatLevel: 'NORMAL'
      },
      {
        id: 'cam-04',
        name: 'Logistics & Loading Dock',
        location: 'Zone 4 - South Bay Logistics',
        status: 'ONLINE',
        fps: 25,
        resolution: '1920x1080',
        rtspUrl: 'rtsp://admin:lookman2026@192.168.1.104:554/stream1',
        analytics: ['Vehicle Type Classification', 'Dock Occupancy', 'Forklift Safety'],
        zone: {
          name: 'Loading Bay Danger Zone',
          polygon: [[0.20, 0.50], [0.80, 0.50], [0.90, 0.90], [0.10, 0.90]]
        },
        objectsDetected: 3,
        threatLevel: 'NORMAL'
      }
    ];

    this.simulatedScenarioIndex = 0;
    this.startSimulationEngine();
  }

  getAllCameras() {
    return this.cameras.map(c => ({
      ...c,
      lastHeartbeat: new Date().toISOString()
    }));
  }

  getCameraById(id) {
    return this.cameras.find(c => c.id === id);
  }

  updateCameraThreat(id, level, count) {
    const cam = this.getCameraById(id);
    if (cam) {
      cam.threatLevel = level;
      if (typeof count === 'number') cam.objectsDetected = count;
    }
  }

  registerExternalDetection(detectionData) {
    const { cameraId, eventType, label, confidence, threatLevel, details } = detectionData;
    const cam = this.getCameraById(cameraId) || this.cameras[0];

    const incident = {
      id: `INC-${Date.now().toString().slice(-6)}`,
      cameraId: cam.id,
      cameraName: cam.name,
      location: cam.location,
      timestamp: new Date().toISOString(),
      type: eventType || 'ZONE_INTRUSION',
      label: label || 'Person',
      confidence: confidence || 0.94,
      threatLevel: threatLevel || 'HIGH',
      details: details || `Lookman AI detected ${label} violating safety policy in ${cam.name}`
    };

    this.updateCameraThreat(cam.id, incident.threatLevel);
    if (this.alertManager) {
      this.alertManager.broadcastAlert(incident);
    }
    return incident;
  }

  startSimulationEngine() {
    const scenarios = [
      {
        camId: 'cam-02',
        type: 'PERIMETER_BREACH',
        label: 'Person Crossing Fence',
        confidence: 0.96,
        threatLevel: 'CRITICAL',
        details: 'Lookman AI detected a person scaling the west perimeter security buffer.'
      },
      {
        camId: 'cam-03',
        type: 'UNAUTHORIZED_ENTRY',
        label: 'Unrecognized Person (No Badge)',
        confidence: 0.92,
        threatLevel: 'HIGH',
        details: 'Lookman AI detected individual without valid biometric credential near Rack Row B.'
      },
      {
        camId: 'cam-01',
        type: 'VEHICLE_LOITERING',
        label: 'Unregistered Black Sedan',
        confidence: 0.89,
        threatLevel: 'MEDIUM',
        details: 'Vehicle stationary at barrier entrance exceeding permitted dwell threshold (300s).'
      },
      {
        camId: 'cam-04',
        type: 'SAFETY_VIOLATION',
        label: 'No Hi-Vis PPE Vest',
        confidence: 0.94,
        threatLevel: 'LOW',
        details: 'Lookman AI flagged ground personnel without high-visibility safety vest in loading dock.'
      }
    ];

    // Trigger an intelligent simulation alert periodically
    setInterval(() => {
      const scenario = scenarios[this.simulatedScenarioIndex % scenarios.length];
      this.simulatedScenarioIndex++;
      this.registerExternalDetection({
        cameraId: scenario.camId,
        eventType: scenario.type,
        label: scenario.label,
        confidence: scenario.confidence,
        threatLevel: scenario.threatLevel,
        details: scenario.details
      });
    }, 28000);
  }
}

module.exports = CameraManager;

