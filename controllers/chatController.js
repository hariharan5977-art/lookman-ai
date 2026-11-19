/**
 * Lookman AI - Chat Controller (MVC Controller Layer)
 * Handles model discovery, OpenAI-compatible completions, and SSE web streaming.
 */

const lookmanModel = require('../models/LookmanModel');
const appConfig = require('../config/appConfig');

/**
 * GET /v1/models and GET /api/models
 */
exports.listModels = (req, res) => {
  const models = lookmanModel.getAvailableModels();
  res.json({
    object: 'list',
    data: models.map((m) => ({
      id: m.id,
      object: 'model',
      created: 1714000000,
      owned_by: 'lookman-technologies',
      permission: [],
      root: m.id,
      name: m.name,
      description: m.description,
      capabilities: m.capabilities
    }))
  });
};

/**
 * POST /v1/chat/completions (OpenAI-compatible endpoint)
 */
exports.chatCompletions = async (req, res) => {
  const { messages, model, stream, imageBase64 } = req.body || {};

  if (!messages || !Array.isArray(messages)) {
    return res.status(400).json({ error: { message: '`messages` array is required.' } });
  }

  const chosenModel = model || appConfig.defaultModel;

  if (stream) {
    res.setHeader('Content-Type', 'text/event-stream');
    res.setHeader('Cache-Control', 'no-cache');
    res.setHeader('Connection', 'keep-alive');
    res.flushHeaders();

    let clientClosed = false;
    res.on('close', () => {
      if (!res.writableEnded) {
        clientClosed = true;
      }
    });

    try {
      for await (const chunkData of lookmanModel.streamResponse({
        messages,
        model: chosenModel,
        imageBase64
      })) {
        if (clientClosed) break;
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
      if (!clientClosed && !res.writableEnded) {
        res.write('data: [DONE]\n\n');
        res.end();
      }
    } catch (err) {
      console.error('[Lookman AI] Streaming error:', err);
      if (!clientClosed && !res.writableEnded) {
        res.write(`data: ${JSON.stringify({ error: err.message })}\n\n`);
        res.end();
      }
    }
    return;
  }

  try {
    const result = await lookmanModel.generateResponse({
      messages,
      model: chosenModel,
      imageBase64
    });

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
};

/**
 * POST /api/chat/stream (High-Speed Web SSE Endpoint)
 */
exports.streamChat = async (req, res) => {
  const { messages, model, imageBase64 } = req.body || {};

  if (!messages || !Array.isArray(messages)) {
    return res.status(400).json({ error: '`messages` array is required.' });
  }

  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders();

  let clientClosed = false;
  res.on('close', () => {
    if (!res.writableEnded) {
      clientClosed = true;
    }
  });

  try {
    for await (const { chunk, provider } of lookmanModel.streamResponse({
      messages,
      model: model || appConfig.defaultModel,
      imageBase64
    })) {
      if (clientClosed) break;
      res.write(`data: ${JSON.stringify({ chunk, provider, done: false })}\n\n`);
    }
    if (!clientClosed && !res.writableEnded) {
      res.write(`data: ${JSON.stringify({ done: true })}\n\n`);
      res.end();
    }
  } catch (err) {
    if (!clientClosed && !res.writableEnded) {
      res.write(`data: ${JSON.stringify({ error: err.message, done: true })}\n\n`);
      res.end();
    }
  }
};
