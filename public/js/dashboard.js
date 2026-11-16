/**
 * Lookman AI - Security Operations Center Dashboard Logic
 * Coordinates WebSockets, camera renderers, incident stream, and Lookman AI copilot.
 */

const state = {
  cameras: [],
  renderers: {},
  focusedCameraId: null,
  socket: null,
  incidents: [],
  thermalGlobal: false
};

document.addEventListener('DOMContentLoaded', () => {
  initWebSocket();
  setupUIHandlers();
  startClock();
});

function startClock() {
  const clockEl = document.getElementById('live-clock');
  setInterval(() => {
    const d = new Date();
    clockEl.textContent = d.toISOString().replace('T', ' ').substring(0, 19) + ' UTC';
  }, 1000);
}

function initWebSocket() {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const wsUrl = `${protocol}//${window.location.host}`;
  state.socket = new WebSocket(wsUrl);

  state.socket.onopen = () => {
    console.log('[Lookman AI] Connected to Security Core via WebSocket');
    updateConnectionBadge(true);
  };

  state.socket.onclose = () => {
    console.warn('[Lookman AI] WebSocket connection lost. Reconnecting in 3s...');
    updateConnectionBadge(false);
    setTimeout(initWebSocket, 3000);
  };

  state.socket.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      if (msg.event === 'INIT_STATE') {
        handleInitState(msg.data);
      } else if (msg.event === 'SECURITY_ALERT') {
        handleNewIncident(msg.data);
      } else if (msg.event === 'AGENT_RESPONSE') {
        renderAgentReply(msg.data);
      }
    } catch (err) {
      console.error('[Lookman AI] WS parsing error:', err);
    }
  };
}

function updateConnectionBadge(online) {
  const badge = document.getElementById('soc-status-badge');
  if (online) {
    badge.className = 'status-pill online';
    badge.innerHTML = '<span class="pulse-dot"></span> LIVE SOC ACTIVE';
  } else {
    badge.className = 'status-pill offline';
    badge.innerHTML = '<span class="pulse-dot red"></span> RECONNECTING...';
  }
}

function handleInitState(data) {
  state.cameras = data.cameras;
  state.incidents = data.recentIncidents || [];

  updateTelemetryCards(data.summary);
  renderIncidentsList();
  initCameraGrid();
}

function initCameraGrid() {
  const grid = document.getElementById('cameras-grid');
  grid.innerHTML = '';

  state.cameras.forEach(cam => {
    const card = document.createElement('div');
    card.className = `camera-feed-card ${cam.threatLevel.toLowerCase()}`;
    card.id = `card-${cam.id}`;

    card.innerHTML = `
      <div class="camera-header">
        <div class="cam-title">
          <span class="cam-id">${cam.id.toUpperCase()}</span>
          <span class="cam-name">${cam.name}</span>
        </div>
        <div class="cam-badges">
          <span class="badge ${cam.threatLevel.toLowerCase()}" id="threat-${cam.id}">${cam.threatLevel}</span>
          <button class="cam-btn" onclick="focusCamera('${cam.id}')" title="Maximize Feed">⛶</button>
          <button class="cam-btn" onclick="runAiInspection('${cam.id}')" title="Lookman AI Frame Audit">⚡ AI AUDIT</button>
        </div>
      </div>
      <div class="camera-canvas-wrapper">
        <canvas id="canvas-${cam.id}"></canvas>
      </div>
      <div class="camera-footer">
        <span class="cam-loc"><i class="icon">📍</i> ${cam.location}</span>
        <span class="cam-tags">${cam.analytics.join(' • ')}</span>
      </div>
    `;

    grid.appendChild(card);

    // Initialize renderer
    setTimeout(() => {
      state.renderers[cam.id] = new CameraCanvasRenderer(`canvas-${cam.id}`, cam);
    }, 50);
  });
}

function handleNewIncident(incident) {
  state.incidents.unshift(incident);
  renderIncidentsList();

  // Flash UI Alert
  showNotificationBanner(incident);

  // Update camera threat badge
  const threatBadge = document.getElementById(`threat-${incident.cameraId}`);
  if (threatBadge) {
    threatBadge.className = `badge ${incident.threatLevel.toLowerCase()}`;
    threatBadge.textContent = incident.threatLevel;
  }

  // Update card border
  const card = document.getElementById(`card-${incident.cameraId}`);
  if (card) {
    card.className = `camera-feed-card ${incident.threatLevel.toLowerCase()}`;
  }

  // Refresh stats
  updateStatsCounter();
}

function renderIncidentsList() {
  const container = document.getElementById('incidents-stream');
  if (!container) return;

  if (state.incidents.length === 0) {
    container.innerHTML = '<div class="empty-state">No active security alerts recorded.</div>';
    return;
  }

  container.innerHTML = state.incidents.map(inc => {
    const timeFormatted = new Date(inc.timestamp).toLocaleTimeString();
    return `
      <div class="incident-card ${inc.threatLevel.toLowerCase()}">
        <div class="incident-top">
          <span class="badge ${inc.threatLevel.toLowerCase()}">${inc.threatLevel}</span>
          <span class="inc-type">${inc.type}</span>
          <span class="inc-time">${timeFormatted}</span>
        </div>
        <div class="incident-desc">${inc.details}</div>
        <div class="incident-meta">
          <span>📹 ${inc.cameraName || inc.cameraId}</span>
          <span class="inc-status">${inc.status || 'ACTIVE'}</span>
        </div>
        <div class="incident-actions">
          <button class="btn-sm" onclick="askAiAboutIncident('${inc.id}', '${inc.details.replace(/'/g, "\\'")}')">Ask Lookman AI</button>
          <button class="btn-sm-secondary" onclick="resolveIncident('${inc.id}')">Acknowledge</button>
        </div>
      </div>
    `;
  }).join('');
}

function showNotificationBanner(incident) {
  const banner = document.getElementById('alert-banner');
  if (!banner) return;

  banner.className = `alert-banner show ${incident.threatLevel.toLowerCase()}`;
  banner.innerHTML = `
    <div class="banner-content">
      <span class="banner-icon">⚠</span>
      <strong>[LOOKMAN AI ALERT] ${incident.threatLevel} BREACH</strong>: ${incident.details} (${incident.location})
    </div>
    <button class="banner-close" onclick="closeBanner()">✕</button>
  `;

  setTimeout(() => closeBanner(), 9000);
}

function closeBanner() {
  const banner = document.getElementById('alert-banner');
  if (banner) banner.className = 'alert-banner';
}

function updateTelemetryCards(summary) {
  if (!summary) return;
  document.getElementById('stat-total-cams').textContent = summary.totalCameras || 4;
  document.getElementById('stat-active-incidents').textContent = summary.activeIncidents || 0;
  document.getElementById('stat-critical-alerts').textContent = summary.criticalAlerts || 0;
  
  const postureEl = document.getElementById('stat-posture');
  postureEl.textContent = summary.overallPosture || 'SECURE';
  postureEl.className = `stat-value ${(summary.overallPosture || '').toLowerCase().replace(' ', '-')}`;
}

function updateStatsCounter() {
  const criticals = state.incidents.filter(i => i.threatLevel === 'CRITICAL').length;
  const highs = state.incidents.filter(i => i.threatLevel === 'HIGH').length;
  const active = state.incidents.filter(i => i.status !== 'RESOLVED').length;

  document.getElementById('stat-active-incidents').textContent = active;
  document.getElementById('stat-critical-alerts').textContent = criticals;
  const posture = criticals > 0 ? 'CRITICAL ALERT' : (highs > 0 ? 'ELEVATED' : 'SECURE');
  const postureEl = document.getElementById('stat-posture');
  postureEl.textContent = posture;
  postureEl.className = `stat-value ${posture.toLowerCase().replace(' ', '-')}`;
}

// AI Copilot Interactions
async function sendCopilotQuery(queryText) {
  const input = document.getElementById('chat-input');
  const query = queryText || input.value.trim();
  if (!query) return;

  if (input) input.value = '';

  // Append user message to chat UI
  appendChatMessage('user', query);
  showChatLoading();

  try {
    const res = await fetch('/api/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query })
    });
    const data = await res.json();
    hideChatLoading();
    if (data.reply) {
      appendChatMessage('agent', data.reply, data.provider);
    } else {
      appendChatMessage('agent', 'No analysis returned from intelligence core.');
    }
  } catch (err) {
    hideChatLoading();
    appendChatMessage('agent', 'Error connecting to Lookman AI inference engine: ' + err.message);
  }
}

function appendChatMessage(sender, text, provider) {
  const chatMessages = document.getElementById('chat-messages');
  const msgEl = document.createElement('div');
  msgEl.className = `chat-msg ${sender}`;

  const time = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

  // Simple Markdown parse for bold and bullet lists
  const formatted = text
    .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
    .replace(/^• (.*$)/gim, '<li>$1</li>')
    .replace(/^- (.*$)/gim, '<li>$1</li>')
    .replace(/\n\n/g, '<br><br>');

  msgEl.innerHTML = `
    <div class="msg-header">
      <span class="sender-name">${sender === 'user' ? 'Operator' : 'LOOKMAN AI COPILOT'}</span>
      <span class="msg-time">${time}</span>
    </div>
    <div class="msg-body">${formatted}</div>
    ${provider ? `<div class="msg-provider">Engine: ${provider}</div>` : ''}
  `;

  chatMessages.appendChild(msgEl);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function showChatLoading() {
  const chatMessages = document.getElementById('chat-messages');
  const loading = document.createElement('div');
  loading.id = 'chat-loading-indicator';
  loading.className = 'chat-msg agent loading';
  loading.innerHTML = '<span class="typing-indicator"><span></span><span></span><span></span></span> Lookman AI is analyzing security feeds...';
  chatMessages.appendChild(loading);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function hideChatLoading() {
  const el = document.getElementById('chat-loading-indicator');
  if (el) el.remove();
}

// AI Frame Audit
async function runAiInspection(cameraId) {
  const renderer = state.renderers[cameraId];
  if (!renderer) return;

  const snapshot = renderer.getSnapshotBase64();
  appendChatMessage('user', `⚡ Initiated Real-Time AI Visual Audit for Camera [${cameraId.toUpperCase()}]`);
  showChatLoading();

  try {
    const res = await fetch('/api/inspect-frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ imageBase64: snapshot, cameraId })
    });
    const data = await res.json();
    hideChatLoading();

    const analysis = data.result?.analysis || 'Inspection complete.';
    const threat = data.result?.threatLevel || 'NORMAL';
    appendChatMessage('agent', `**Frame Audit Results [${cameraId.toUpperCase()}]**:\n\n• **Threat Assessment**: ${threat}\n• **Findings**: ${analysis}`, data.result?.provider);
  } catch (err) {
    hideChatLoading();
    appendChatMessage('agent', 'Failed to complete visual frame inspection: ' + err.message);
  }
}

function askAiAboutIncident(id, details) {
  const query = `Investigate Incident [${id}]: "${details}". What are the risks and what security procedures should be executed?`;
  sendCopilotQuery(query);
}

async function resolveIncident(id) {
  try {
    await fetch(`/api/incidents/${id}/status`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ status: 'RESOLVED' })
    });

    const inc = state.incidents.find(i => i.id === id);
    if (inc) inc.status = 'RESOLVED';
    renderIncidentsList();
    updateStatsCounter();
  } catch (e) {
    console.error('Error resolving incident:', e);
  }
}

function simulateCustomBreach() {
  fetch('/api/external/detection', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      cameraId: 'cam-02',
      eventType: 'PERIMETER_FORCE_ENTRY',
      label: 'Intruder Detected',
      confidence: 0.98,
      threatLevel: 'CRITICAL',
      details: 'Lookman AI caught unauthorized individual forcing open emergency exit gate.'
    })
  });
}

function toggleThermalGlobal() {
  state.thermalGlobal = !state.thermalGlobal;
  Object.values(state.renderers).forEach(r => r.toggleThermal());
  const btn = document.getElementById('thermal-toggle-btn');
  if (btn) {
    btn.textContent = state.thermalGlobal ? 'NORMAL SPECTRUM' : 'THERMAL / FLIR';
    btn.className = state.thermalGlobal ? 'btn active-thermal' : 'btn';
  }
}

function setupUIHandlers() {
  const input = document.getElementById('chat-input');
  if (input) {
    input.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') sendCopilotQuery();
    });
  }

  // Quick Chips
  document.querySelectorAll('.chip-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      sendCopilotQuery(btn.dataset.query);
    });
  });
}

