/**
 * Lookman AI - Health Controller (MVC Controller Layer)
 * Reports runtime status, MVC architecture metadata, and active inference mode.
 */

const appConfig = require('../config/appConfig');
const lookmanModel = require('../models/LookmanModel');

exports.getHealth = (req, res) => {
  res.json({
    status: 'ONLINE',
    system: `${appConfig.platformName} Dedicated Intelligence Core`,
    architecture: 'MVC',
    version: appConfig.version,
    mode: lookmanModel.getMode(),
    timestamp: new Date().toISOString()
  });
};
