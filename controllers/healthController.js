/**
 * Lookman AI - Health Controller (MVC Controller Layer)
 * Reports runtime status, MVC architecture metadata, and active inference mode.
 */

const appConfig = require('../config/appConfig');
const lookmanModel = require('../models/LookmanModel');

exports.getHealth = async (req, res) => {
  const localPyTorch = await lookmanModel.checkLocalPyTorchHealth();
  const mode = localPyTorch
    ? 'PYTORCH_LORA_GPU_ACTIVE'
    : lookmanModel.getMode();

  res.json({
    status: 'ONLINE',
    system: `${appConfig.platformName} Dedicated Intelligence Core`,
    architecture: 'MVC',
    version: appConfig.version,
    mode,
    localPyTorch: localPyTorch || null,
    timestamp: new Date().toISOString()
  });
};
