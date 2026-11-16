/**
 * Lookman AI - Security Incident & Alert Manager
 * Manages incident logs, threshold alerts, WebSockets dispatch, and external webhooks.
 */

class AlertManager {
  constructor() {
    this.incidents = [];
    this.wsClients = new Set();
    this.webhookUrl = process.env.ALERT_WEBHOOK_URL || null;

    // Seed initial historical incidents for immediate SOC overview
    this.seedInitialIncidents();
  }

  seedInitialIncidents() {
    const now = Date.now();
    this.incidents = [
      {
        id: 'INC-902184',
        cameraId: 'cam-02',
        cameraName: 'Warehouse Perimeter Fence',
        location: 'Zone 2 - West Warehouse Boundary',
        timestamp: new Date(now - 1000 * 60 * 12).toISOString(),
        type: 'LOITERING_WARNING',
        label: 'Suspicious Individual',
        confidence: 0.91,
        threatLevel: 'HIGH',
        status: 'INVESTIGATING',
        details: 'Subject lingered within 2 meters of boundary fence for 180 seconds.'
      },
      {
        id: 'INC-902179',
        cameraId: 'cam-01',
        cameraName: 'Main Gate & Entry Barrier',
        location: 'Zone 1 - Main North Entrance',
        timestamp: new Date(now - 1000 * 60 * 45).toISOString(),
        type: 'ANPR_FLAG',
        label: 'Unregistered Commercial Van',
        confidence: 0.95,
        threatLevel: 'MEDIUM',
        status: 'RESOLVED',
        details: 'Plate [MH-04-AB-9921] flagged: no delivery permit registered on dispatch manifest.'
      },
      {
        id: 'INC-902155',
        cameraId: 'cam-03',
        cameraName: 'High-Security Server Room',
        location: 'Zone 3 - Datacenter Vault Level -1',
        timestamp: new Date(now - 1000 * 60 * 110).toISOString(),
        type: 'ACCESS_AFTER_HOURS',
        label: 'Badge Swipe #8841',
        confidence: 0.98,
        threatLevel: 'LOW',
        status: 'RESOLVED',
        details: 'Scheduled systems administrator routine check validated.'
      }
    ];
  }

  registerWsClient(ws) {
    this.wsClients.add(ws);
    ws.on('close', () => this.wsClients.delete(ws));
  }

  broadcastAlert(incident) {
    incident.status = 'ACTIVE';
    this.incidents.unshift(incident);
    if (this.incidents.length > 200) {
      this.incidents.pop();
    }

    const payload = JSON.stringify({
      event: 'SECURITY_ALERT',
      data: incident
    });

    for (const client of this.wsClients) {
      if (client.readyState === 1) { // OPEN
        try {
          client.send(payload);
        } catch (err) {
          console.error('[Lookman AI Alert] Error dispatching to client:', err.message);
        }
      }
    }

    this.sendWebhook(incident);
  }

  async sendWebhook(incident) {
    if (!this.webhookUrl) return;
    try {
      await fetch(this.webhookUrl, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source: 'Lookman AI CCTV Intelligence',
          timestamp: incident.timestamp,
          alert: incident
        })
      });
    } catch (e) {
      console.warn('[Lookman AI] Webhook dispatch error:', e.message);
    }
  }

  getIncidents(filter = {}) {
    let list = [...this.incidents];
    if (filter.threatLevel) {
      list = list.filter(i => i.threatLevel.toUpperCase() === filter.threatLevel.toUpperCase());
    }
    if (filter.cameraId) {
      list = list.filter(i => i.cameraId === filter.cameraId);
    }
    if (filter.status) {
      list = list.filter(i => i.status.toUpperCase() === filter.status.toUpperCase());
    }
    return list;
  }

  updateIncidentStatus(incidentId, status) {
    const inc = this.incidents.find(i => i.id === incidentId);
    if (inc) {
      inc.status = status;
      return inc;
    }
    return null;
  }
}

module.exports = AlertManager;

