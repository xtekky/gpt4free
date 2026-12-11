'use strict';

const { runG4f } = require('./g4f');
const { runG4fGo } = require('./g4f-go');
const { runImage } = require('./image');
const { runOpencode } = require('./opencode');
const { runPi } = require('./pi');
const { runPlay } = require('./play');
const { runShell } = require('./shell');
const { runYoutube } = require('./youtube');

const ENGINES = {
  g4f: runG4f,
  'g4f-go': runG4fGo,
  image: runImage,
  opencode: runOpencode,
  pi: runPi,
  play: runPlay,
  shell: runShell,
  youtube: runYoutube,
};

module.exports = { ENGINES };
