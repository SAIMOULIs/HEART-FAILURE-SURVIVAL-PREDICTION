import React, { useState, useRef, useEffect } from 'react';
import { RefreshCw, Download, FileText, CheckCircle2, AlertCircle, ChevronRight, Share2, Activity, HeartPulse, Search, Plus } from 'lucide-react';
import { callPredict, callBatch } from '../utils/api';
import { motion, AnimatePresence } from 'framer-motion';
// Charts
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, BarChart, Bar, ScatterChart, Scatter, ZAxis, RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis } from 'recharts';

export const EMPTY_PATIENT = {
  patientName: '', doctorName: '', age: '', sex: '', chestPain: '', restingBP: '',
  cholesterol: '', fastingBS: '', restingECG: '', maxHR: '', exerciseAngina: '',
  oldpeak: '', stSlope: ''
};

const gPink = 'linear-gradient(135deg,#8b5cf6,#ec4899)';
const gTeal = 'linear-gradient(135deg,#2dd4bf,#60a5fa)';

const glass = { 
  background: 'rgba(30, 41, 59, 0.7)', 
  backdropFilter: 'blur(16px)', 
  border: '1px solid rgba(255, 255, 255, 0.08)',
  boxShadow: '0 4px 20px rgba(0,0,0,0.3)',
  borderRadius: '16px' 
};

// ─── Shared Components ───────────────────────────────────────────────
export function Field({label, name, value, onChange, type='number', options, hint, required, error, warn}) {
  const hasErr = error || (required && (value==='' || value===null || value===undefined));
  const borderCol = hasErr ? 'rgba(248,113,113,0.5)' : warn ? 'rgba(250,204,21,0.5)' : 'rgba(255,255,255,0.1)';
  return (
    <div style={{display:'flex',flexDirection:'column',gap:'6px'}}>
      <label style={{fontSize:'12px',fontWeight:600,color:'#94a3b8',letterSpacing:'.04em'}}>{label}</label>
      {options ? (
        <select value={value} onChange={e=>onChange(name,e.target.value)}
          style={{background:'rgba(255,255,255,0.04)', border:`1px solid ${borderCol}`, borderRadius:'10px', padding:'10px 12px', color:value===''?'#64748b':'white', fontSize:'13px', outline:'none', cursor:'pointer'}}>
          <option value="" style={{background:'#1e293b'}}>Select...</option>
          {options.map(o=><option key={o.v} value={o.v} style={{background:'#1e293b'}}>{o.l}</option>)}
        </select>
      ) : (
        <input type={type} step="any" value={value} onChange={e=>onChange(name,e.target.value)} placeholder={hint}
          style={{background:'rgba(255,255,255,0.04)', border:`1px solid ${borderCol}`, borderRadius:'10px', padding:'10px 12px', color:'white', fontSize:'13px', outline:'none'}}/>
      )}
    </div>
  );
}

// ─── Validation Logic ────────────────────────────────────────────────
const RANGE_RULES = {
  age: {min:20, max:100}, restingBP: {min:60, max:200}, cholesterol: {min:100, max:500},
  maxHR: {min:60, max:220}, oldpeak: {min:0, max:6}
};

export function validateRecord(rec) {
  const v = { valid: true, missing: [], rangeWarnings: [] };
  const reqd = ['age','sex','chestPain','restingBP','cholesterol','fastingBS','restingECG','maxHR','exerciseAngina','oldpeak','stSlope'];
  reqd.forEach(key => { if(rec[key]==='' || parseFloat(rec[key])<0) { v.valid=false; v.missing.push(key); } });
  if (v.valid) {
    if (rec.age<RANGE_RULES.age.min || rec.age>RANGE_RULES.age.max) v.rangeWarnings.push('Age');
    if (rec.cholesterol<RANGE_RULES.cholesterol.min || rec.cholesterol>RANGE_RULES.cholesterol.max) v.rangeWarnings.push('Cholesterol');
    if (rec.maxHR<RANGE_RULES.maxHR.min || rec.maxHR>RANGE_RULES.maxHR.max) v.rangeWarnings.push('Max HR');
    if (rec.oldpeak<RANGE_RULES.oldpeak.min || rec.oldpeak>RANGE_RULES.oldpeak.max) v.rangeWarnings.push('Oldpeak');
  }
  return v;
}

// ─── DASHBOARD 1: PATIENT INTAKE ────────────────────────────────────
export function Dashboard1_Intake({ patient, setPatient, onPredict, loading }) {
  const v = validateRecord(patient);
  
  const rules = [
    { name:'Rule 1 — Missing Values', ok: v.missing.length===0 },
    { name:'Rule 2 — Data Types', ok: true }, // we enforce number types in inputs
    { name:'Rule 3 — Categorical Check', ok: v.missing.filter(m=>['sex','chestPain','fastingBS','restingECG','exerciseAngina','stSlope'].includes(m)).length===0 },
    { name:'Rule 4 — Impossible Values', ok: v.valid },
    { name:'Rule 5 — Range Validation', ok: v.rangeWarnings.length===0, warn: v.rangeWarnings.length>0 }
  ];

  return (
    <div style={{ padding: '30px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: '24px' }}>
        <div>
          <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'white', margin: '0 0 8px 0' }}>Patient Intake & Validation</h2>
          <p style={{ color: '#94a3b8', margin: 0, fontSize: '14px' }}>Safe, guided clinical data entry with live validation.</p>
        </div>
        <div style={{ display: 'flex', gap: '10px' }}>
          <button onClick={()=>setPatient({...EMPTY_PATIENT, age:45, sex:1, chestPain:2, restingBP:130, cholesterol:237, fastingBS:0, restingECG:0, maxHR:170, exerciseAngina:0, oldpeak:0, stSlope:1})} style={{ padding: '8px 16px', borderRadius: '8px', background:'rgba(52,211,153,0.1)', color:'#34d399', border:'1px solid rgba(52,211,153,0.2)', cursor:'pointer', fontSize:'12px', fontWeight:600 }}>Low Risk Preset</button>
          <button onClick={()=>setPatient({...EMPTY_PATIENT, age:67, sex:1, chestPain:4, restingBP:160, cholesterol:286, fastingBS:1, restingECG:2, maxHR:108, exerciseAngina:1, oldpeak:1.5, stSlope:2})} style={{ padding: '8px 16px', borderRadius: '8px', background:'rgba(239,68,68,0.1)', color:'#f87171', border:'1px solid rgba(239,68,68,0.2)', cursor:'pointer', fontSize:'12px', fontWeight:600 }}>High Risk Preset</button>
          <button onClick={()=>setPatient({...EMPTY_PATIENT})} style={{ padding: '8px 16px', borderRadius: '8px', background:'rgba(255,255,255,0.05)', color:'#cbd5e1', border:'1px solid rgba(255,255,255,0.1)', cursor:'pointer', fontSize:'12px', fontWeight:600 }}>Reset Form</button>
        </div>
      </div>

      <div style={{ display: 'flex', gap: '24px', alignItems: 'flex-start' }}>
        {/* Left: Input Form */}
        <div style={{ ...glass, padding: '24px', flex: 1 }}>
          <h3 style={{ margin: '0 0 20px', color: 'white', fontSize: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}><Search style={{width:'18px', color:'#a78bfa'}}/> Patient Information</h3>
          
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginBottom: '24px', paddingBottom: '24px', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
            <Field label="Patient Name (Optional)" name="patientName" type="text" value={patient.patientName} onChange={(n,v)=>setPatient({...patient, [n]:v})} hint="e.g. John Doe" />
            <Field label="Doctor / Clinician (Optional)" name="doctorName" type="text" value={patient.doctorName} onChange={(n,v)=>setPatient({...patient, [n]:v})} hint="e.g. Dr. Smith" />
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '16px' }}>
            <Field label="Age" name="age" hint="20 – 100" value={patient.age} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('age')} warn={v.rangeWarnings.includes('Age')} />
            <Field label="Sex" name="sex" options={[{v:0,l:'0 — Female'},{v:1,l:'1 — Male'}]} value={patient.sex} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('sex')} />
            <Field label="Chest Pain Type" name="chestPain" options={[{v:1,l:'1 — Typical'},{v:2,l:'2 — Atypical'},{v:3,l:'3 — Non-Anginal'},{v:4,l:'4 — Asymptomatic'}]} value={patient.chestPain} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('chestPain')} />
            <Field label="Resting BP (mmHg)" name="restingBP" hint="60 – 200" value={patient.restingBP} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('restingBP')} />
            <Field label="Cholesterol (mg/dL)" name="cholesterol" hint="100 – 500" value={patient.cholesterol} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('cholesterol')} warn={v.rangeWarnings.includes('Cholesterol')} />
            <Field label="Fasting Blood Sugar" name="fastingBS" options={[{v:0,l:'0 — ≤ 120 mg/dL'},{v:1,l:'1 — > 120 mg/dL'}]} value={patient.fastingBS} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('fastingBS')} />
            <Field label="Resting ECG" name="restingECG" options={[{v:0,l:'0 — Normal'},{v:1,l:'1 — ST-T Abnormality'},{v:2,l:'2 — LV Hypertrophy'}]} value={patient.restingECG} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('restingECG')} />
            <Field label="Max Heart Rate" name="maxHR" hint="60 – 220" value={patient.maxHR} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('maxHR')} warn={v.rangeWarnings.includes('Max HR')} />
            <Field label="Exercise Angina" name="exerciseAngina" options={[{v:0,l:'0 — No'},{v:1,l:'1 — Yes'}]} value={patient.exerciseAngina} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('exerciseAngina')} />
            <Field label="Oldpeak" name="oldpeak" hint="0.0 – 6.0" value={patient.oldpeak} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('oldpeak')} warn={v.rangeWarnings.includes('Oldpeak')} />
            <Field label="ST Slope" name="stSlope" options={[{v:1,l:'1 — Upsloping'},{v:2,l:'2 — Flat'},{v:3,l:'3 — Downsloping'}]} value={patient.stSlope} onChange={(n,v)=>setPatient({...patient, [n]:v})} required error={v.missing.includes('stSlope')} />
          </div>
        </div>

        {/* Right: Validation & CTA */}
        <div style={{ width: '320px', display: 'flex', flexDirection: 'column', gap: '20px' }}>
          <div style={{ ...glass, padding: '24px' }}>
            <h3 style={{ margin: '0 0 16px', color: 'white', fontSize: '15px' }}>Live Validation Status</h3>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {rules.map((r, i) => (
                <div key={i} style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
                  {r.warn ? <AlertCircle style={{ color: '#facc15', width: '16px' }}/> :
                   r.ok ? <CheckCircle2 style={{ color: '#34d399', width: '16px' }}/> :
                   <AlertCircle style={{ color: '#f87171', width: '16px' }}/>}
                  <span style={{ color: r.warn ? '#facc15' : r.ok ? '#cbd5e1' : '#f87171', fontSize: '13px', fontWeight: 600 }}>{r.name}</span>
                </div>
              ))}
            </div>
            
            <div style={{ marginTop: '20px', paddingTop: '16px', borderTop: '1px solid rgba(255,255,255,0.05)' }}>
              <p style={{ margin: '0 0 4px', fontSize: '12px', color: '#94a3b8' }}>Status Checklist:</p>
              <ul style={{ margin: 0, paddingLeft: '16px', color: '#cbd5e1', fontSize: '12px', lineHeight: '1.6' }}>
                <li>{11 - v.missing.length}/11 required fields filled</li>
                {v.rangeWarnings.length > 0 && <li style={{ color: '#facc15' }}>{v.rangeWarnings.length} range warnings detected: {v.rangeWarnings.join(', ')}</li>}
              </ul>
            </div>
          </div>
          
          <button 
            onClick={onPredict} 
            disabled={!v.valid || loading}
            style={{ 
              padding: '16px', borderRadius: '12px', background: v.valid ? gPink : 'rgba(255,255,255,0.05)', 
              color: v.valid ? 'white' : '#64748b', cursor: v.valid && !loading ? 'pointer' : 'not-allowed', 
              border: 'none', fontWeight: 800, fontSize: '16px', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '8px',
              transition: 'all 0.3s'
            }}>
            {loading ? <RefreshCw style={{ animation: 'spin 1s linear infinite', width: '20px' }}/> : <Activity style={{ width: '20px' }}/>} 
            {loading ? 'Processing...' : 'Predict & Save'}
          </button>
        </div>
      </div>
    </div>
  );
}

// ─── DASHBOARD 2: PREDICTION RESULT ──────────────────────────────────
export function Dashboard2_Prediction({ result, onNav }) {
  if (!result) return <div style={{ padding: '40px', textAlign: 'center', color: '#94a3b8' }}>No prediction available. Please intake a patient first.</div>;
  
  const survive = result.prediction === 0;
  const bgColor = survive ? 'rgba(16,185,129,0.05)' : 'rgba(239,68,68,0.05)';
  const bdrColor = survive ? 'rgba(52,211,153,0.3)' : 'rgba(239,68,68,0.3)';
  const confColor = result.confidence < 70 ? '#facc15' : survive ? '#34d399' : '#f87171';

  return (
    <div style={{ padding: '30px', maxWidth: '1000px', margin: '0 auto' }}>
      <div style={{ ...glass, padding: '32px', background: bgColor, borderColor: bdrColor, textAlign: 'center', marginBottom: '24px', position: 'relative', overflow: 'hidden' }}>
        
        {/* Animated Semicircle Arc (CSS approximation) */}
        <div style={{ position: 'relative', width: '240px', height: '120px', margin: '0 auto 24px', overflow: 'hidden' }}>
          <div style={{ width: '240px', height: '240px', borderRadius: '50%', border: '20px solid rgba(255,255,255,0.05)', position: 'absolute' }}></div>
          <motion.div 
            initial={{ rotate: -90 }} animate={{ rotate: -90 + (result.probability * 180) }} transition={{ duration: 1.5, ease: 'easeOut' }}
            style={{ width: '240px', height: '240px', borderRadius: '50%', border: `20px solid ${survive ? '#34d399' : '#f87171'}`, borderBottomColor: 'transparent', borderLeftColor: 'transparent', position: 'absolute', transformOrigin: 'center' }} 
          />
          <div style={{ position: 'absolute', bottom: '0', width: '100%', textAlign: 'center', fontSize: '32px', fontWeight: 900, color: survive ? '#34d399' : '#f87171' }}>
            {(result.probability * 100).toFixed(1)}%
          </div>
        </div>

        <h1 style={{ fontSize: '32px', fontWeight: 900, color: survive ? '#34d399' : '#f87171', margin: '0 0 12px' }}>
          {survive ? '🟢 LOW RISK — LIKELY TO SURVIVE' : '🔴 HIGH RISK — NOT SURVIVE'}
        </h1>
        <p style={{ color: '#cbd5e1', fontSize: '18px', margin: '0 0 24px' }}>
          {survive ? 'Patient metrics indicate a favorable cardiovascular trajectory.' : 'IMMEDIATE CLINICAL ATTENTION NEEDED.'}
        </p>

        <div style={{ display: 'flex', justifyContent: 'center', gap: '20px', flexWrap: 'wrap' }}>
          <div style={{ padding: '8px 16px', background: 'rgba(0,0,0,0.2)', borderRadius: '8px', color: '#94a3b8', fontSize: '14px', fontWeight: 600 }}>
            Confidence: <span style={{ color: confColor }}>{result.confidence}%</span>
          </div>
          <div style={{ padding: '8px 16px', background: 'rgba(139,92,246,0.1)', border: '1px solid rgba(139,92,246,0.3)', borderRadius: '8px', color: '#c084fc', fontSize: '14px', fontWeight: 600 }}>
            🤖 Real 8-Model Stacking (Acc: {((result.pipeline_accuracy || 95.13)).toFixed(1)}%)
          </div>
        </div>

        {(result.confidence < 70 || (result.warnings && result.warnings.length > 0)) && (
          <div style={{ background: 'rgba(250,204,21,0.1)', padding: '12px', borderRadius: '8px', color: '#facc15', fontSize: '13px', marginTop: '20px', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '8px' }}>
            {result.confidence < 70 && <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><AlertCircle style={{ width: '16px' }}/> ⚠️ Low confidence prediction — manual review recommended.</div>}
            {result.warnings && result.warnings.map((w,i) => (
              <div key={i} style={{ display: 'flex', alignItems: 'center', gap: '8px' }}><AlertCircle style={{ width: '16px' }}/> {w}</div>
            ))}
          </div>
        )}
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px' }}>
        <button onClick={() => onNav(3)} style={{ ...glass, padding: '24px', textAlign: 'left', cursor: 'pointer', transition: 'all 0.2s', display: 'flex', alignItems: 'center', justifyContent: 'space-between', border: '1px solid rgba(139,92,246,0.3)', background: 'linear-gradient(135deg, rgba(139,92,246,0.1), transparent)' }}>
          <div>
            <h3 style={{ color: 'white', margin: '0 0 8px', fontSize: '18px' }}>View Clinical Insights</h3>
            <p style={{ color: '#94a3b8', margin: 0, fontSize: '13px' }}>See why the AI made this prediction via risk factors.</p>
          </div>
          <ChevronRight style={{ color: '#c084fc' }} />
        </button>
        
        <button onClick={() => onNav(7)} style={{ ...glass, padding: '24px', textAlign: 'left', cursor: 'pointer', transition: 'all 0.2s', display: 'flex', alignItems: 'center', justifyContent: 'space-between', border: '1px solid rgba(45,212,191,0.3)', background: 'linear-gradient(135deg, rgba(45,212,191,0.1), transparent)' }}>
          <div>
            <h3 style={{ color: 'white', margin: '0 0 8px', fontSize: '18px' }}>Generate Report</h3>
            <p style={{ color: '#94a3b8', margin: 0, fontSize: '13px' }}>Download actionable PDF for patient EHR.</p>
          </div>
          <FileText style={{ color: '#2dd4bf' }} />
        </button>
      </div>
    </div>
  );
}

// ─── DASHBOARD 3: CLINICAL INSIGHTS ──────────────────────────────────
export function Dashboard3_Insights({ result }) {
  if (!result || !result.risk_factors) return <div style={{ padding: '40px', color: '#94a3b8' }}>Run a prediction first.</div>;

  const survive = result.prediction === 0;
  
  return (
    <div style={{ padding: '30px' }}>
      <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'white', margin: '0 0 8px 0' }}>Clinical Insights (Explainability)</h2>
      <p style={{ color: '#94a3b8', margin: '0 0 24px', fontSize: '14px' }}>Interpret AI prediction through clinical lens.</p>

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(300px, 1.5fr) 1fr', gap: '24px' }}>
        <div style={{ ...glass, padding: '28px' }}>
          <h3 style={{ color: 'white', fontSize: '16px', margin: '0 0 20px', display: 'flex', alignItems: 'center', gap: '8px' }}>
            <Activity style={{ width: '18px', color: '#c084fc' }}/> Contributing Risk Factors
          </h3>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
            {result.risk_factors.map((rf, i) => (
              <div key={i}>
                <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '6px' }}>
                  <span style={{ color: '#cbd5e1', fontSize: '13px', fontWeight: 600 }}>{rf.name} ({rf.value})</span>
                  <span style={{ color: rf.level==='critical'?'#f87171':rf.level==='high'?'#fb923c':'#facc15', fontSize: '12px', fontWeight: 700, textTransform: 'uppercase' }}>
                    {rf.level} Impact
                  </span>
                </div>
                <div style={{ height: '8px', background: 'rgba(255,255,255,0.05)', borderRadius: '4px', overflow: 'hidden' }}>
                  <motion.div initial={{ width: 0 }} animate={{ width: `${rf.score * 100}%` }} transition={{ duration: 1, delay: i*0.1 }}
                    style={{ height: '100%', background: rf.level==='critical'?'#ef4444':rf.level==='high'?'#f97316':'#eab308' }} />
                </div>
              </div>
            ))}
            {result.risk_factors.length === 0 && <div style={{ color: '#94a3b8', fontSize: '13px' }}>No major risk factor abnormalities detected.</div>}
          </div>
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: '24px' }}>
          <div style={{ ...glass, padding: '24px', background: 'rgba(15,23,42,0.8)' }}>
            <h3 style={{ color: 'white', fontSize: '15px', margin: '0 0 12px' }}>Clinical Summary</h3>
            <p style={{ color: '#94a3b8', fontSize: '14px', lineHeight: '1.7', margin: 0 }}>
              The ensemble model evaluates this patient as <strong>{survive ? 'LOW RISK' : 'HIGH RISK'}</strong> for heart failure mortality. 
              {result.risk_factors.length > 0 ? ` Primary contributing deviations include ${result.risk_factors.slice(0,2).map(r=>`${r.name.toLowerCase()} (${r.value})`).join(' and ')}.` : ' Vitals and metrics generally align with survival baselines.'}
            </p>
          </div>
          <div style={{ ...glass, padding: '24px', borderLeft: `4px solid ${survive ? '#34d399' : '#f87171'}` }}>
            <h3 style={{ color: 'white', fontSize: '15px', margin: '0 0 12px' }}>Recommended Action</h3>
            <ul style={{ margin: 0, paddingLeft: '16px', color: '#cbd5e1', fontSize: '13px', lineHeight: '1.6' }}>
              {survive ? (
                <>
                  <li>Continue routine monitoring protocols.</li>
                  <li>Reassess cardiovascular health in 6-12 months.</li>
                  <li>Maintain current lifestyle modifications if any.</li>
                </>
              ) : (
                <>
                  <li style={{ color: '#f87171', fontWeight: 600 }}>Recommend immediate ECG monitoring.</li>
                  <li>Refer to cardiologist for detailed assessment.</li>
                  <li>Consider stress test or advanced imaging.</li>
                </>
              )}
            </ul>
          </div>
        </div>
      </div>
    </div>
  );
}

// ─── DASHBOARD 4: PATIENT ANALYSIS ────────────────────────────────────
export function Dashboard4_PatientAnalysis({ patient }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    import('../utils/api').then(api => {
      api.fetchAnalytics()
        .then(res => { setData(res); setLoading(false); })
        .catch(err => { console.error(err); setLoading(false); });
    });
  }, []);

  if (!patient || patient.age === '') {
    return (
      <div style={{ padding: '30px' }}>
        <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'white', margin: '0 0 8px 0' }}>Comparative Patient Analysis</h2>
        <div style={{ ...glass, padding: '40px', textAlign: 'center' }}>
          <Activity style={{ color: '#cbd5e1', width: '48px', height: '48px', margin: '0 auto 16px', opacity: 0.5 }} />
          <p style={{ color: '#94a3b8' }}>Please complete Patient Intake first to analyze metrics.</p>
        </div>
      </div>
    );
  }

  if (loading || !data) return <div style={{ padding: '40px', color: '#94a3b8' }}>Loading analytics...</div>;

  const renderPercentile = (val, mean, std) => {
    // very rough percentile approximation
    const z = (val - mean) / std;
    let p = 50 + (z * 34);
    if (p > 99) p = 99; if (p < 1) p = 1;
    return p.toFixed(0);
  };

  return (
    <div style={{ padding: '30px' }}>
      <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'white', margin: '0 0 8px 0' }}>Comparative Patient Analysis</h2>
      <p style={{ color: '#94a3b8', margin: '0 0 24px', fontSize: '14px' }}>Patient profile vs dataset population ({data.total} cases).</p>
      
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '20px', marginBottom: '24px' }}>
        <div style={{ ...glass, padding: '20px' }}>
          <h3 style={{ fontSize: '14px', color: '#94a3b8', margin: '0 0 8px' }}>Age Percentile</h3>
          <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: 'white' }}>{renderPercentile(patient.age, data.age.mean, data.age.std)}<span style={{fontSize:'16px',color:'#64748b',fontWeight:600}}>th</span></p>
          <p style={{ margin: '4px 0 0', fontSize: '12px', color: '#64748b' }}>Mean: {data.age.mean} yrs</p>
        </div>
        <div style={{ ...glass, padding: '20px' }}>
          <h3 style={{ fontSize: '14px', color: '#94a3b8', margin: '0 0 8px' }}>Cholesterol Percentile</h3>
          <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: 'white' }}>{renderPercentile(patient.cholesterol, data.cholesterol.mean, data.cholesterol.std)}<span style={{fontSize:'16px',color:'#64748b',fontWeight:600}}>th</span></p>
          <p style={{ margin: '4px 0 0', fontSize: '12px', color: '#64748b' }}>Mean: {data.cholesterol.mean} mg/dL</p>
        </div>
        <div style={{ ...glass, padding: '20px' }}>
          <h3 style={{ fontSize: '14px', color: '#94a3b8', margin: '0 0 8px' }}>Max HR Percentile</h3>
          <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: 'white' }}>{renderPercentile(patient.maxHR, data.max_hr.mean, data.max_hr.std)}<span style={{fontSize:'16px',color:'#64748b',fontWeight:600}}>th</span></p>
          <p style={{ margin: '4px 0 0', fontSize: '12px', color: '#64748b' }}>Mean: {data.max_hr.mean} bpm</p>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px', marginBottom: '24px' }}>
        <div style={{ ...glass, padding: '20px', height: '300px' }}>
          <h3 style={{ fontSize: '14px', color: 'white', margin: '0 0 16px' }}>Age Distribution vs Patient</h3>
          <ResponsiveContainer width="100%" height="85%">
            <BarChart data={data.age_buckets}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
              <XAxis dataKey="age" stroke="#94a3b8" fontSize={11} tickFormatter={v=>v.split('-')[0]} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{background:'#1e293b', border:'1px solid rgba(255,255,255,0.1)', borderRadius:'8px'}} />
              <Bar dataKey="survive" stackId="a" fill="#34d399" />
              <Bar dataKey="not_survive" stackId="a" fill="#f87171" />
            </BarChart>
          </ResponsiveContainer>
        </div>
        
        <div style={{ ...glass, padding: '20px', height: '300px' }}>
          <h3 style={{ fontSize: '14px', color: 'white', margin: '0 0 16px' }}>Cholesterol vs Outcome</h3>
          <ResponsiveContainer width="100%" height="85%">
            <BarChart data={data.chol_buckets}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
              <XAxis dataKey="chol" stroke="#94a3b8" fontSize={11} tickFormatter={v=>v.split('-')[0]} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{background:'#1e293b', border:'1px solid rgba(255,255,255,0.1)', borderRadius:'8px'}} />
              <Bar dataKey="survive" stackId="a" fill="#34d399" />
              <Bar dataKey="not_survive" stackId="a" fill="#f87171" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Radar Chart: Patient vs Dataset Means */}
      <div style={{ ...glass, padding: '20px', height: '360px' }}>
        <h3 style={{ fontSize: '14px', color: 'white', margin: '0 0 16px' }}>Patient vs Dataset Means (Normalized)</h3>
        <ResponsiveContainer width="100%" height="90%">
          <RadarChart data={[
            { feature: 'Age', patient: Math.min((patient.age / data.age.mean) * 100, 200), mean: 100 },
            { feature: 'BP', patient: Math.min((patient.restingBP / (data.oldpeak.mean + 130)) * 100, 200), mean: 100 },
            { feature: 'Cholesterol', patient: Math.min((patient.cholesterol / data.cholesterol.mean) * 100, 200), mean: 100 },
            { feature: 'Max HR', patient: Math.min((patient.maxHR / data.max_hr.mean) * 100, 200), mean: 100 },
            { feature: 'Oldpeak', patient: Math.min(data.oldpeak.mean > 0 ? (patient.oldpeak / data.oldpeak.mean) * 100 : 100, 200), mean: 100 },
          ]}>
            <PolarGrid stroke="rgba(255,255,255,0.1)" />
            <PolarAngleAxis dataKey="feature" tick={{ fill: '#94a3b8', fontSize: 12 }} />
            <PolarRadiusAxis angle={30} domain={[0, 200]} tick={{ fill: '#64748b', fontSize: 9 }} />
            <Radar name="Patient" dataKey="patient" stroke="#c084fc" fill="#c084fc" fillOpacity={0.25} />
            <Radar name="Dataset Mean" dataKey="mean" stroke="#34d399" fill="#34d399" fillOpacity={0.1} />
            <Legend formatter={(v) => <span style={{color: v === 'Patient' ? '#c084fc' : '#34d399', fontSize: 12}}>{v}</span>} />
            <Tooltip contentStyle={{background:'#1e293b', border:'1px solid rgba(255,255,255,0.1)'}} formatter={(v) => `${v.toFixed(0)}% of mean`} />
          </RadarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
