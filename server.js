/**
 * Lookman AI - Dedicated Conversational AI Server (MVC Entry Point)
 * Independent conversational intelligence platform like Grok, ChatGPT, and Gemini,
 * specialized in CCTV, Video Surveillance, Computer Vision, and Physical Security.
 */

const path = require('path');
const express = require('express');
const cors = require('cors');

const appConfig = require('./config/appConfig');
const routes = require('./routes');

const app = express();

// Core Middleware
app.use(cors());
app.use(express.json({ limit: appConfig.bodyLimit }));
app.use(express.urlencoded({ extended: true, limit: appConfig.bodyLimit }));

// Static Assets (CSS, client JS, icons)
app.use(express.static(path.join(__dirname, 'public'), { index: false }));

// MVC Routes (Views, /v1 OpenAI-compatible API, /api internal endpoints)
app.use('/', routes);

// Boot Server
app.listen(appConfig.port, appConfig.host, () => {
  console.log(`=======================================================`);
  console.log(`🧠 LOOKMAN AI - DEDICATED CONVERSATIONAL INTELLIGENCE  `);
  console.log(`=======================================================`);
  console.log(`• Architecture: MVC (Models / Views / Controllers)`);
  console.log(`• Web Chat UI: http://localhost:${appConfig.port}`);
  console.log(`• OpenAI-Compatible API: http://localhost:${appConfig.port}/v1/chat/completions`);
  console.log(`• Active Domain: CCTV & Physical Security Specialist`);
  console.log(`=======================================================\n`);
});
