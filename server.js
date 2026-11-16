/**
 * Lookman AI - Dedicated Conversational AI & API Server
 * Independent conversational foundation platform like Grok, ChatGPT, and Gemini,
 * specialized in CCTV, Video Surveillance, Computer Vision, and Physical Security.
 */

require('dotenv').config();
const http = require('http');
const path = require('path');
const express = require('express');
const cors = require('cors');

const LookmanModel = require('./services/lookmanModel');
const CCTV_KNOWLEDGE = require('./services/cctvKnowledge');

const app = express();
const PORT = process.env.PORT || 3000;
const HOST = process.env.HOST || '0.0.0.0';

// Middleware
app.use(cors());
app.use(express.json({ limit: '30mb' }));
app.use(express.urlencoded({ extended: true, limit: '30mb' }));
app.use(express.static(path.join(__dirname, 'public')));

const lookmanModel = new LookmanModel();

// -------------------------------------------------------------
// 1. Model Discovery (OpenAI & Lookman API standard)
// -------------------------------------------------------------
app.get(['/v1/models', '/api/models'], (req, res) => {
  const models = lookmanModel.getAvailableModels();
  res.json({
    object: 'list',
    data: models.map(m => ({
      id: m.id,
      object: 'model',
      created: 1714000000,
      owned_by: 'lookman-technologies',
      permission: [],
      root: m.id,
      description: m.description,
      capabilities: m.capabilities
    }))
  });
});

// -------------------------------------------------------------
// 2. OpenAI-Compatible Chat Completions (/v1/chat/completions)
// Allows using Lookman AI from standard OpenAI SDKs, LangChain, or curl!
// -------------------------------------------------------------
app.post('/v1/chat/completions', async (req, res) => {
  const { messages, model, stream, imageBase64 } = req.body;

  if (!messages || !Array.isArray(messages)) {
    return res.status(400).json({ error: { message: '`messages` array is required.' } });
  }

  const chosenModel = model || 'lookman-1.0-ultra';

  // Streaming Response (SSE)
  if (stream) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');

    try {
      for await (const chunkData of lookmanModel.streamResponse({ messages, model: chosenModel, imageBase64 })) {
        const ssePayload = {
          id: `chatcmpl-${Date.now()}`,
          object: 'chat.completion.chunk',
          created: Math.floor(Date.now() / 1000),
          model: chosenModel,
          choices: [
            {
              index: 0,
              delta: { content: chunkData.chunk },
              finish_reason: null
            }
          ]
        };
        res.write(`data: ${JSON.stringify(ssePayload)}\n\n`);
      }
      res.write('data: [DONE]\n\n');
      res.end();
    } catch (err) {
      console.error('[Lookman AI] Streaming error:', err);
      res.write(`data: {"error": "${err.message}"}\n\n`);
      res.end();
    }
    return;
  }

  // Non-streaming JSON response
  try {
    const result = await lookmanModel.generateResponse({ messages, model: chosenModel, imageBase64 });
    res.json({
      id: `chatcmpl-${Date.now()}`,
      object: 'chat.completion',
      created: Math.floor(Date.now() / 1000),
      model: chosenModel,
      provider: result.provider,
      choices: [
        {
          index: 0,
          message: {
            role: 'assistant',
            content: result.content
          },
          finish_reason: 'stop'
        }
      ],
      usage: {
        prompt_tokens: 120,
        completion_tokens: 380,
        total_tokens: 500
      }
    });
  } catch (err) {
    res.status(500).json({ error: { message: err.message } });
  }
});

// -------------------------------------------------------------
// 3. High-Speed Web Streaming Endpoint (/api/chat/stream)
// -------------------------------------------------------------
app.post('/api/chat/stream', async (req, res) => {
  const { messages, model, imageBase64 } = req.body;

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');

  try {
    for await (const { chunk, provider } of lookmanModel.streamResponse({ messages, model, imageBase64 })) {
      res.write(`data: ${JSON.stringify({ chunk, provider, done: false })}\n\n`);
    }
    res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
    res.end();
  } catch (err) {
    res.write(`data: ${JSON.stringify({ error: err.message, done: true })}\n\n`);
    res.end();
  }
});

// -------------------------------------------------------------
// 4. CCTV Specialized Calculators
// -------------------------------------------------------------
app.post('/api/tools/calculate-storage', (req, res) => {
  const { cameras = 16, days = 30, resolution = '1080p', fps = 25, codec = 'H.265' } = req.body;
  const result = CCTV_KNOWLEDGE.calculateStorage(cameras, days, resolution, fps, codec);
  res.json({ success: true, result });
});

app.post('/api/tools/calculate-dori', (req, res) => {
  const { focalLengthMm = 4.0, sensorType = '1/2.8', resolutionWidth = 1920 } = req.body;
  const result = CCTV_KNOWLEDGE.calculateDoriDistance(focalLengthMm, sensorType, resolutionWidth);
  res.json({ success: true, result });
});

// -------------------------------------------------------------
// 5. System Health
// -------------------------------------------------------------
app.get('/api/health', (req, res) => {
  res.json({
    status: 'ONLINE',
    system: 'Lookman AI Dedicated Intelligence Core',
    version: '1.0.0',
    mode: lookmanModel.apiKey ? 'CLOUD_NEURAL_ACTIVE' : 'SOVEREIGN_STANDALONE',
    timestamp: new Date().toISOString()
  });
});

// Start Server
app.listen(PORT, HOST, () => {
  console.log(`=======================================================`);
  console.log(`🧠 LOOKMAN AI - DEDICATED CONVERSATIONAL INTELLIGENCE  `);
  console.log(`=======================================================`);
  console.log(`• Web Chat Interface: http://localhost:${PORT}`);
  console.log(`• OpenAI-Compatible API: http://localhost:${PORT}/v1/chat/completions`);
  console.log(`• Active Intelligence: CCTV & Physical Security Specialist`);
  console.log(`=======================================================\n`);
});
