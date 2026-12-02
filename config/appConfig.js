/**
 * Lookman AI - Application Configuration
 * Centralized environment and runtime settings for the MVC application.
 */

require('dotenv').config();

const appConfig = {
  port: Number(process.env.PORT) || 3000,
  host: process.env.HOST || '0.0.0.0',
  companyName: process.env.COMPANY_NAME || 'Lookman Security Technologies',
  platformName: process.env.PLATFORM_NAME || 'Lookman AI',
  version: '3.0.0',
  localPyTorchUrl: process.env.LOOKMAN_LOCAL_AI_URL || 'http://127.0.0.1:8000',
  geminiApiKey: process.env.GEMINI_API_KEY || null,
  geminiModel: process.env.GEMINI_MODEL || 'gemini-2.0-flash',
  defaultModel: 'lookman-1.0-ultra',
  bodyLimit: '30mb'
};

module.exports = appConfig;
