// src/utils/api.js
export const API = import.meta.env.VITE_API_URL || (window.location.hostname === 'localhost' && window.location.port === '5173' ? 'http://localhost:8000' : '');

export async function callPredict(patient) {
  const r = await fetch(`${API}/predict`, {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      patient_name: patient.patientName || '',
      doctor_name:  patient.doctorName  || '',
      age: Number(patient.age), sex: Number(patient.sex),
      chest_pain_type: Number(patient.chestPain),
      resting_bp_s:    Number(patient.restingBP),
      cholesterol:     Number(patient.cholesterol),
      fasting_blood_sugar: Number(patient.fastingBS),
      resting_ecg:   Number(patient.restingECG),
      max_heart_rate: Number(patient.maxHR),
      exercise_angina: Number(patient.exerciseAngina),
      oldpeak:   Number(patient.oldpeak),
      st_slope:  Number(patient.stSlope),
      save_to_db: true,
    })
  });
  if (!r.ok) { const e = await r.json().catch(()=>({})); throw new Error(e.detail||`HTTP ${r.status}`); }
  return r.json();
}

export async function fetchHealth() {
  try { const r = await fetch(`${API}/health`,{signal:AbortSignal.timeout(3000)}); return r.ok ? r.json() : null; }
  catch { return null; }
}

export async function fetchPatients(search='', filter='all') {
  const r = await fetch(`${API}/patients?search=${encodeURIComponent(search)}&filter=${filter}`);
  return r.json();
}

export async function fetchPatient(id) {
  const r = await fetch(`${API}/patient/${id}`);
  if (!r.ok) throw new Error('Not found');
  return r.json();
}

export async function deletePatient(id) {
  return fetch(`${API}/patient/${id}`, {method:'DELETE'});
}

export async function toggleWatchlist(id) {
  const r = await fetch(`${API}/patient/${id}/watchlist`, {method:'PATCH'});
  return r.json();
}

export async function fetchAnalytics() {
  const r = await fetch(`${API}/analytics`);
  if (!r.ok) throw new Error('Analytics failed');
  return r.json();
}

export async function callBatch(records) {
  const r = await fetch(`${API}/batch`, {
    method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({ records })
  });
  if (!r.ok) throw new Error(`HTTP ${r.status}`);
  return r.json();
}

export async function fetchStats() {
  const r = await fetch(`${API}/stats`);
  if (!r.ok) throw new Error('Stats unavailable');
  return r.json();
}

export async function uploadCSV(file) {
  const form = new FormData();
  form.append('file', file);
  const r = await fetch(`${API}/csv-predict`, { method: 'POST', body: form });
  if (!r.ok) {
    const e = await r.json().catch(() => ({}));
    throw new Error(e.detail || `HTTP ${r.status}`);
  }
  return r.json();
}

export function downloadCSVPredictionsUrl() {
  return `${API}/csv-predict/download`;
}
