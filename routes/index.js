/**
 * Lookman AI - Master Route Aggregator (MVC Router)
 */

const express = require('express');
const viewRoutes = require('./viewRoutes');
const v1Routes = require('./v1Routes');
const apiRoutes = require('./apiRoutes');

const router = express.Router();

router.use('/v1', v1Routes);
router.use('/api', apiRoutes);
router.use('/', viewRoutes);

module.exports = router;
