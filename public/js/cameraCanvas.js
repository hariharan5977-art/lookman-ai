/**
 * Lookman AI - Real-time Synthetic CCTV Feed Renderer
 * Renders realistic multi-zone surveillance scenes with dynamic object tracking,
 * intrusion polygon calculations, scanlines, and camera OSD.
 */

class CameraCanvasRenderer {
  constructor(canvasId, cameraData) {
    this.canvas = document.getElementById(canvasId);
    if (!this.canvas) return;
    this.ctx = this.canvas.getContext('2d');
    this.camera = cameraData;
    this.entities = [];
    this.thermalMode = false;
    this.animationId = null;
    this.lastFrameTime = performance.now();

    this.initEntities();
    this.resizeCanvas();
    window.addEventListener('resize', () => this.resizeCanvas());
    this.startLoop();
  }

  resizeCanvas() {
    const rect = this.canvas.parentElement.getBoundingClientRect();
    this.canvas.width = rect.width || 480;
    this.canvas.height = Math.round((rect.width || 480) * 0.5625); // 16:9
  }

  initEntities() {
    // Populate entities based on camera type
    if (this.camera.id === 'cam-01') {
      // Main Entrance Gate
      this.entities = [
        { type: 'person', x: 0.25, y: 0.65, vx: 0.0004, vy: 0, label: 'Guard #12', color: '#00f3ff', threat: 'NORMAL' },
        { type: 'car', x: 0.55, y: 0.70, vx: -0.0006, vy: 0, label: 'Sedan [MH-04]', color: '#00f3ff', threat: 'NORMAL' }
      ];
    } else if (this.camera.id === 'cam-02') {
      // Warehouse Perimeter Fence
      this.entities = [
        { type: 'person', x: 0.15, y: 0.45, vx: 0.0005, vy: 0.0002, label: 'Subject 04', color: '#ff3366', threat: 'CRITICAL', inZone: true }
      ];
    } else if (this.camera.id === 'cam-03') {
      // Datacenter Server Room
      this.entities = [
        { type: 'person', x: 0.45, y: 0.55, vx: 0.0003, vy: -0.0001, label: 'Tech #08', color: '#00f3ff', threat: 'NORMAL' }
      ];
    } else if (this.camera.id === 'cam-04') {
      // Logistics Bay
      this.entities = [
        { type: 'forklift', x: 0.35, y: 0.60, vx: 0.0007, vy: 0, label: 'Forklift #3', color: '#ffb703', threat: 'NORMAL' },
        { type: 'person', x: 0.75, y: 0.65, vx: -0.0004, vy: 0, label: 'Worker (No Vest)', color: '#ff8800', threat: 'WARNING', inZone: true }
      ];
    }
  }

  toggleThermal() {
    this.thermalMode = !this.thermalMode;
  }

  updateEntities(dt) {
    const w = this.canvas.width;
    const h = this.canvas.height;

    for (const entity of this.entities) {
      entity.x += entity.vx * (dt / 16);
      entity.y += entity.vy * (dt / 16);

      // Bounce horizontally
      if (entity.x < 0.10 || entity.x > 0.85) {
        entity.vx *= -1;
      }
      if (entity.y < 0.35 || entity.y > 0.80) {
        entity.vy *= -1;
      }
    }
  }

  drawBackground() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;

    if (this.thermalMode) {
      // Thermal infrared palette (deep blue to magenta/yellow)
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, '#020024');
      grad.addColorStop(0.6, '#090979');
      grad.addColorStop(1, '#001a33');
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
      return;
    }

    // Standard CCTV Low-Light / Surveillance Look
    ctx.fillStyle = '#0a1017';
    ctx.fillRect(0, 0, w, h);

    // Grid floor perspective
    ctx.strokeStyle = 'rgba(25, 45, 65, 0.4)';
    ctx.lineWidth = 1;
    const horizon = h * 0.40;

    // Horizon line
    ctx.beginPath();
    ctx.moveTo(0, horizon);
    ctx.lineTo(w, horizon);
    ctx.stroke();

    // Perspective floor lines
    for (let x = 0; x <= w; x += w / 10) {
      ctx.beginPath();
      ctx.moveTo(w / 2, horizon);
      ctx.lineTo(x, h);
      ctx.stroke();
    }

    // Specific scene features
    if (this.camera.id === 'cam-02') {
      // Perimeter Fence
      ctx.strokeStyle = 'rgba(60, 80, 100, 0.7)';
      ctx.lineWidth = 2;
      for (let x = 20; x < w; x += 30) {
        ctx.beginPath();
        ctx.moveTo(x, horizon * 0.7);
        ctx.lineTo(x, horizon * 1.3);
        ctx.stroke();
      }
      // Barbed wire diagonal cross
      ctx.lineWidth = 1;
      ctx.strokeStyle = 'rgba(100, 120, 140, 0.4)';
      for (let x = 20; x < w; x += 30) {
        ctx.beginPath();
        ctx.moveTo(x, horizon * 0.7);
        ctx.lineTo(x + 30, horizon * 1.3);
        ctx.stroke();
      }
    } else if (this.camera.id === 'cam-03') {
      // Server Room Racks with blinking LEDs
      const rackWidth = w * 0.14;
      const rackHeight = h * 0.65;
      for (let i = 0; i < 4; i++) {
        const rx = w * 0.12 + (i * w * 0.22);
        const ry = h * 0.25;
        ctx.fillStyle = '#060a0f';
        ctx.fillRect(rx, ry, rackWidth, rackHeight);
        ctx.strokeStyle = '#00f3ff33';
        ctx.strokeRect(rx, ry, rackWidth, rackHeight);

        // Blinking server LEDs
        for (let row = 0; row < 6; row++) {
          const ly = ry + 15 + row * 22;
          ctx.fillStyle = Math.random() > 0.3 ? '#00ff66' : '#00f3ff';
          ctx.fillRect(rx + 8, ly, 4, 3);
          ctx.fillStyle = Math.random() > 0.8 ? '#ff3366' : '#00ff66';
          ctx.fillRect(rx + 18, ly, 4, 3);
        }
      }
    }
  }

  drawRestrictedZone() {
    if (!this.camera.zone || !this.camera.zone.polygon) return;
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const poly = this.camera.zone.polygon;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(poly[0][0] * w, poly[0][1] * h);
    for (let i = 1; i < poly.length; i++) {
      ctx.lineTo(poly[i][0] * w, poly[i][1] * h);
    }
    ctx.closePath();

    const isBreached = this.camera.threatLevel === 'CRITICAL' || this.camera.threatLevel === 'WARNING';
    ctx.fillStyle = isBreached ? 'rgba(255, 51, 102, 0.15)' : 'rgba(0, 243, 255, 0.08)';
    ctx.fill();

    ctx.strokeStyle = isBreached ? '#ff3366' : '#00f3ff88';
    ctx.lineWidth = isBreached ? 2 : 1;
    ctx.setLineDash([6, 6]);
    ctx.stroke();

    // Zone tag
    ctx.fillStyle = isBreached ? '#ff3366' : '#00f3ff';
    ctx.font = 'bold 10px monospace';
    ctx.fillText(`⚑ ${this.camera.zone.name.toUpperCase()}`, poly[0][0] * w + 5, poly[0][1] * h - 6);
    ctx.restore();
  }

  drawEntities() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;

    for (const entity of this.entities) {
      const ex = entity.x * w;
      const ey = entity.y * h;

      let boxW = 38;
      let boxH = 68;
      if (entity.type === 'car') {
        boxW = 110;
        boxH = 50;
      } else if (entity.type === 'forklift') {
        boxW = 75;
        boxH = 55;
      }

      const isAlert = entity.threat === 'CRITICAL' || entity.inZone;
      const themeColor = isAlert ? '#ff2a5f' : (entity.threat === 'WARNING' ? '#ffaa00' : '#00ffc2');

      // Draw silhouette
      ctx.save();
      if (this.thermalMode) {
        // Thermal heat blob
        const rad = ctx.createRadialGradient(ex + boxW / 2, ey + boxH / 2, 5, ex + boxW / 2, ey + boxH / 2, boxH / 1.5);
        rad.addColorStop(0, '#ffff00');
        rad.addColorStop(0.5, '#ff3300');
        rad.addColorStop(1, 'rgba(0,0,0,0)');
        ctx.fillStyle = rad;
        ctx.fillRect(ex - 10, ey - 10, boxW + 20, boxH + 20);
      } else {
        // Subtle entity shadow / silhouette
        ctx.fillStyle = 'rgba(20, 30, 45, 0.85)';
        ctx.fillRect(ex, ey, boxW, boxH);
      }

      // AI Bounding Box (Corner Bracket Style)
      ctx.strokeStyle = themeColor;
      ctx.lineWidth = 2;
      const corner = 8;

      // Top-Left
      ctx.beginPath();
      ctx.moveTo(ex, ey + corner);
      ctx.lineTo(ex, ey);
      ctx.lineTo(ex + corner, ey);
      ctx.stroke();

      // Top-Right
      ctx.beginPath();
      ctx.moveTo(ex + boxW - corner, ey);
      ctx.lineTo(ex + boxW, ey);
      ctx.lineTo(ex + boxW, ey + corner);
      ctx.stroke();

      // Bottom-Left
      ctx.beginPath();
      ctx.moveTo(ex, ey + boxH - corner);
      ctx.lineTo(ex, ey + boxH);
      ctx.lineTo(ex + corner, ey + boxH);
      ctx.stroke();

      // Bottom-Right
      ctx.beginPath();
      ctx.moveTo(ex + boxW - corner, ey + boxH);
      ctx.lineTo(ex + boxW, ey + boxH);
      ctx.lineTo(ex + boxW, ey + boxH - corner);
      ctx.stroke();

      // Detection Tag Banner
      ctx.fillStyle = themeColor;
      ctx.fillRect(ex, ey - 18, boxW + 25, 16);
      ctx.fillStyle = '#05090f';
      ctx.font = 'bold 9px monospace';
      ctx.fillText(`${entity.label} 96%`, ex + 3, ey - 6);

      if (isAlert) {
        ctx.fillStyle = '#ff2a5f';
        ctx.font = 'bold 9px monospace';
        ctx.fillText('⚠ ZONE VIOLATION', ex, ey + boxH + 12);
      }

      ctx.restore();
    }
  }

  drawOSD() {
    const ctx = this.ctx;
    const w = this.canvas.width;
    const h = this.canvas.height;
    const now = new Date();
    const timeStr = now.toISOString().replace('T', ' ').substring(0, 19);

    ctx.save();
    // Top Bar Background
    ctx.fillStyle = 'rgba(6, 12, 18, 0.75)';
    ctx.fillRect(0, 0, w, 24);

    // Blinking REC Indicator
    const blink = Math.floor(now.getTime() / 600) % 2 === 0;
    if (blink) {
      ctx.fillStyle = '#ff2a5f';
      ctx.beginPath();
      ctx.arc(14, 12, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = '#ffffff';
    ctx.font = 'bold 11px monospace';
    ctx.fillText(`REC`, 24, 16);

    ctx.fillStyle = '#00f3ff';
    ctx.fillText(`[${this.camera.id.toUpperCase()}] ${this.camera.name}`, 60, 16);

    // Right-aligned telemetry
    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px monospace';
    const stats = `${timeStr} | ${this.camera.fps}FPS | ${this.camera.resolution}`;
    const tw = ctx.measureText(stats).width;
    ctx.fillText(stats, w - tw - 12, 16);

    // Threat Watermark
    if (this.camera.threatLevel === 'CRITICAL') {
      ctx.fillStyle = 'rgba(255, 42, 95, 0.85)';
      ctx.font = 'bold 12px monospace';
      ctx.fillText('⚡ CRITICAL INTRUSION THREAT', 12, h - 14);
    } else {
      ctx.fillStyle = 'rgba(0, 255, 194, 0.75)';
      ctx.font = '10px monospace';
      ctx.fillText('LOOKMAN AI: ACTIVE WATCHDOG', 12, h - 14);
    }

    // Subtle scanline overlay
    ctx.fillStyle = 'rgba(0, 0, 0, 0.08)';
    for (let y = 0; y < h; y += 3) {
      ctx.fillRect(0, y, w, 1);
    }

    ctx.restore();
  }

  render(currentTime) {
    const dt = currentTime - this.lastFrameTime;
    this.lastFrameTime = currentTime;

    this.updateEntities(dt);
    this.drawBackground();
    this.drawRestrictedZone();
    this.drawEntities();
    this.drawOSD();

    this.animationId = requestAnimationFrame((t) => this.render(t));
  }

  startLoop() {
    this.animationId = requestAnimationFrame((t) => this.render(t));
  }

  stopLoop() {
    if (this.animationId) {
      cancelAnimationFrame(this.animationId);
    }
  }

  getSnapshotBase64() {
    return this.canvas.toDataURL('image/jpeg', 0.85);
  }
}

window.CameraCanvasRenderer = CameraCanvasRenderer;

