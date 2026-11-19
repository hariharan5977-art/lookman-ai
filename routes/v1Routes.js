/**
 * Lookman AI - OpenAI-Compatible API Routes (/v1)
 */

const express = require('express');
const chatController = require('../controllers/chatController');

const router = express.Router();

router.get('/models', chatController.listModels);
router.post('/chat/completions', chatController.chatCompletions);

module.exports = router;
