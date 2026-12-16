const form = document.getElementById('diseaseForm');
const resultDiv = document.getElementById('result');
const btn = document.getElementById('predictBtn');

form.addEventListener('submit', async (e) => {
  e.preventDefault();

  const payload = {
    crop:          document.getElementById('crop').value,
    growth_stage:  document.getElementById('growth_stage').value,
    temperature:  +document.getElementById('temperature').value,
    humidity:     +document.getElementById('humidity').value,
    rainfall:     +document.getElementById('rainfall').value,
    soil_moisture:+document.getElementById('soil_moisture').value,
    soil_ph:      +document.getElementById('soil_ph').value,
    N:            +document.getElementById('N').value,
    P:            +document.getElementById('P').value,
    K:            +document.getElementById('K').value,
    leaf_wetness: +document.getElementById('leaf_wetness').value,
    wind_speed:   +document.getElementById('wind_speed').value
  };

  btn.disabled = true;
  btn.textContent = '⏳ Analyzing...';

  try {
    const r = await fetch('/predict-disease', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload)
    });
    const data = await r.json();
    if (!r.ok) throw new Error(data.message || 'Prediction failed');
    render(data);
  } catch (err) {
    resultDiv.innerHTML = `<div class="error">⚠️ ${err.message}</div>`;
  } finally {
    btn.disabled = false;
    btn.textContent = '🔍 Predict Disease Risk';
  }
});

function render(data) {
  const p = data.prediction;
  const info = p.info || {};
  const risk = p.risk_score;
  const riskClass = risk > 70 ? 'risk-high' : risk > 40 ? 'risk-medium' : 'risk-low';
  const riskLabel = risk > 70 ? 'HIGH RISK' : risk > 40 ? 'MODERATE RISK' : 'LOW RISK';

  const topHtml = data.top_predictions.map(t => `
    <div class="prediction-item">
      <span class="name">${t.disease.replace(/_/g, ' ')}</span>
      <div class="bar"><div class="bar-fill" style="width:${t.confidence}%"></div></div>
      <span class="pct">${t.confidence}%</span>
    </div>`).join('');

  resultDiv.innerHTML = `
    <div class="risk-badge ${riskClass}">${riskLabel} — ${risk}%</div>
    <div class="crop-name">${p.disease.replace(/_/g, ' ')}</div>
    <div class="confidence">Confidence: ${p.confidence}%</div>

    ${info.cause ? `
    <div class="info-block">
      <div><b>Cause:</b> ${info.cause}</div>
      <div><b>Symptoms:</b> ${info.symptoms}</div>
      <div><b>Treatment:</b> ${info.treatment}</div>
      <div><b>Prevention:</b> ${info.prevention}</div>
    </div>` : ''}

    <div class="top-predictions">
      <h3>Top Predictions</h3>
      ${topHtml}
    </div>
  `;
}