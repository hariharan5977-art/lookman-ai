/**
 * Lookman AI - View Controller (MVC Controller Layer)
 * Renders frontend views to the browser.
 */

const path = require('path');

exports.renderHome = (req, res) => {
  res.sendFile(path.join(__dirname, '..', 'views', 'index.html'));
};
