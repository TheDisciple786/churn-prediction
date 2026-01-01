const express = require('express');
const cors = require('cors');
const { spawn } = require('child_process');
const path = require('path');

const app = express();
app.use(cors());
app.use(express.json());

app.post('/predict', (req, res) => {
  const input = req.body || {};

  // Run predict.py from project root so it can find model artifacts
  const projectRoot = path.join(__dirname, '..');
  const scriptPath = path.join(projectRoot, 'predict.py');
  const pythonCmd = process.env.PYTHON || 'python';

  const py = spawn(pythonCmd, [scriptPath], { cwd: projectRoot });

  let stdout = '';
  let stderr = '';

  py.stdout.on('data', (data) => {
    stdout += data.toString();
  });

  py.stderr.on('data', (data) => {
    stderr += data.toString();
  });

  py.on('close', (code) => {
    if (code !== 0) {
      return res.status(500).json({ error: stderr || 'Python process failed' });
    }
    try {
      const out = JSON.parse(stdout);
      res.json(out);
    } catch (err) {
      res.status(500).json({ error: 'Invalid JSON from Python', raw: stdout, stderr });
    }
  });

  // send input JSON via stdin
  try {
    py.stdin.write(JSON.stringify(input));
  } catch (err) {
    return res.status(500).json({ error: 'Failed to write to Python stdin', details: err.toString() });
  }
  py.stdin.end();
});

const PORT = process.env.PORT || 5000;
app.listen(PORT, () => console.log(`Server listening on ${PORT}`));
