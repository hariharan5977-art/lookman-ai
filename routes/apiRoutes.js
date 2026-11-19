/**
 * Lookman AI - Internal Web App API Routes (/api)
 */

const express = require('express');
const chatController = require('../controllers/chatController');
const toolsController = require('../controllers/toolsController');
const healthController = require('../controllers/healthController');

const router = express.Router();

router.get('/models', chatController.listModels);
router.post('/chat/stream', chatController.streamChat);
router.post('/tools/calculate-storage', toolsController.calculateStorage);
router.post('/tools/calculate-dori', toolsController.calculateDori);
router.get('/health', healthController.getHealth);

module.exports = router;
