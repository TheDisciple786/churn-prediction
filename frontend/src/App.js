import axios from 'axios';
import { useState } from 'react';

export default function App() {
  const [inputs, setInputs] = useState({
    subscription_age: '',
    bill_avg: '',
    download_avg: '',
    upload_avg: '',
  });
  const [otherJson, setOtherJson] = useState('{}');
  const [result, setResult] = useState(null);

  const handleChange = (e) => {
    setInputs({ ...inputs, [e.target.name]: e.target.value });
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    let other = {};
    try {
      other = JSON.parse(otherJson || '{}');
    } catch (err) {
      alert('Invalid JSON in Other fields');
      return;
    }

    const payload = { ...other, ...inputs };
    try {
      const resp = await axios.post('http://localhost:5000/predict', payload);
      setResult(resp.data);
    } catch (err) {
      setResult({ error: err.toString() });
    }
  };

  return (
    <div className="container">
      <h1>Churn Predictor</h1>
      <form onSubmit={handleSubmit} className="form">
        <label>Subscription Age</label>
        <input name="subscription_age" value={inputs.subscription_age} onChange={handleChange} />

        <label>Average Bill</label>
        <input name="bill_avg" value={inputs.bill_avg} onChange={handleChange} />

        <label>Download Avg</label>
        <input name="download_avg" value={inputs.download_avg} onChange={handleChange} />

        <label>Upload Avg</label>
        <input name="upload_avg" value={inputs.upload_avg} onChange={handleChange} />

        <label>Other fields (JSON)</label>
        <textarea value={otherJson} onChange={(e) => setOtherJson(e.target.value)} />

        <button type="submit">Predict</button>
      </form>

      <div className="result">
        {result ? (
          result.error ? (
            <pre className="error">{JSON.stringify(result, null, 2)}</pre>
          ) : (
            <div>
              <strong>Churn probability:</strong>
              <span>{(result.prediction_proba * 100).toFixed(2)}%</span>
            </div>
          )
        ) : (
          <p>Enter values and click Predict</p>
        )}
      </div>
    </div>
  );
}
