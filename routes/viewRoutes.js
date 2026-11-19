/**
 * Lookman AI - View Routes
 */

const express = require('express');
const viewController = require('../controllers/viewController');

const router = express.Router();

router.get('/', viewController.renderHome);

module.exports = router;
