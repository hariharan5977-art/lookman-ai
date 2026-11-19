/**
 * Lookman AI - Tools Controller (MVC Controller Layer)
 * Handles specialized CCTV engineering calculations (Storage/Bandwidth and DORI).
 */

const CctvKnowledgeModel = require('../models/CctvKnowledgeModel');

exports.calculateStorage = (req, res) => {
  const { cameras, days, resolution, fps, codec } = req.body || {};
  const result = CctvKnowledgeModel.calculateStorage({
    cameras,
    days,
    resolution,
    fps,
    codec
  });
  res.json({ success: true, result });
};

exports.calculateDori = (req, res) => {
  const { focalLengthMm, sensorType, resolutionWidth } = req.body || {};
  const result = CctvKnowledgeModel.calculateDoriDistance({
    focalLengthMm,
    sensorType,
    resolutionWidth
  });
  res.json({ success: true, result });
};
