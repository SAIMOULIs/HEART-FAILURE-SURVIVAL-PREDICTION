import React, { useState, useEffect, useRef } from 'react';
import { Database, Search, Download, Trash2, ShieldAlert, FileText, CheckCircle2 } from 'lucide-react';
import { fetchPatients, deletePatient, toggleWatchlist } from '../utils/api';
import { motion } from 'framer-motion';

const glass = { 
  background: 'rgba(30, 41, 59, 0.7)', backdropFilter: 'blur(16px)', 
  border: '1px solid rgba(255, 255, 255, 0.08)', borderRadius: '16px' 
};

// ─── DASHBOARD 5: DATASET ANALYTICS ──────────────────────────────────
import { PieChart, Pie, Cell, ResponsiveContainer, BarChart, Bar, CartesianGrid, XAxis, YAxis, Tooltip, Legend, ScatterChart, Scatter, ZAxis } from 'recharts';

export function Dashboard5_Analytics() {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    import('../utils/api').then(api => {
      // Use /analytics which returns the correct structure (total, survive, age.mean, buckets, etc.)
      api.fetchAnalytics()
        .then(res => { setData(res); setLoading(false); })
        .catch(err => { 
          console.error(err); 
          setLoading(false);
        });
    });
  }, []);

  if (loading || !data) return <div style={{ padding: '40px', color: '#94a3b8' }}>Loading production analytics...</div>;


  const survivalData = [
    { name: 'Survive', value: data.survive, color: '#34d399' },
    { name: 'Not Survive', value: data.not_survive, color: '#f87171' }
  ];

  return (
    <div style={{ padding: '30px' }}>
      <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'white', margin: '0 0 8px 0' }}>Dataset Analytics</h2>
      <p style={{ color: '#94a3b8', margin: '0 0 24px', fontSize: '14px' }}>Analysis of underlying training dataset metrics (n={data.total}).</p>
      
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '16px', marginBottom: '24px' }}>
        <div style={{ ...glass, padding: '16px', textAlign: 'center' }}>
          <h3 style={{ margin: '0 0 4px', fontSize: '12px', color: '#94a3b8', textTransform: 'uppercase' }}>Total Patients</h3>
          <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: '#cbd5e1' }}>{data.total}</p>
        </div>
        <div style={{ ...glass, padding: '16px', textAlign: 'center' }}>
          <h3 style={{ margin: '0 0 4px', fontSize: '12px', color: '#34d399', textTransform: 'uppercase' }}>Survive Rate</h3>
          <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: '#34d399' }}>{((data.survive/data.total)*100).toFixed(1)}%</p>
        </div>
        <div style={{ ...glass, padding: '16px', textAlign: 'center' }}>
          <h3 style={{ margin: '0 0 4px', fontSize: '12px', color: '#f87171', textTransform: 'uppercase' }}>Mortality Rate</h3>
          <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: '#f87171' }}>{((data.not_survive/data.total)*100).toFixed(1)}%</p>
        </div>
        <div style={{ ...glass, padding: '16px', textAlign: 'center' }}>
          <h3 style={{ margin: '0 0 4px', fontSize: '12px', color: '#c084fc', textTransform: 'uppercase' }}>Avg Age</h3>
          <p style={{ margin: 0, fontSize: '24px', fontWeight: 800, color: '#c084fc' }}>{data.age.mean} yrs</p>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '24px', marginBottom: '24px' }}>
        <div style={{ ...glass, padding: '20px', height: '300px' }}>
          <h3 style={{ fontSize: '14px', color: 'white', margin: '0 0 16px' }}>Survival Class Distribution</h3>
          <ResponsiveContainer width="100%" height="85%">
            <PieChart>
              <Pie data={survivalData} cx="50%" cy="50%" innerRadius={60} outerRadius={80} paddingAngle={5} dataKey="value">
                {survivalData.map((entry, index) => <Cell key={`cell-${index}`} fill={entry.color} stroke="rgba(255,255,255,0.1)" />)}
              </Pie>
              <Tooltip contentStyle={{background:'#1e293b', border:'1px solid rgba(255,255,255,0.1)'}} />
              <Legend verticalAlign="bottom" height={36} formatter={(v,e)=> <span style={{color:e.payload.color}}>{v}</span>} />
            </PieChart>
          </ResponsiveContainer>
        </div>

        <div style={{ ...glass, padding: '20px', height: '300px' }}>
          <h3 style={{ fontSize: '14px', color: 'white', margin: '0 0 16px' }}>Chest Pain Type vs Outcome</h3>
          <ResponsiveContainer width="100%" height="85%">
            <BarChart data={data.cp_distribution} layout="vertical" margin={{ left: 40 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" horizontal={true} vertical={false} />
              <XAxis type="number" stroke="#94a3b8" fontSize={11} />
              <YAxis dataKey="type" type="category" stroke="#94a3b8" fontSize={10} width={80} />
              <Tooltip contentStyle={{background:'#1e293b', border:'1px solid rgba(255,255,255,0.1)'}} cursor={{fill:'rgba(255,255,255,0.05)'}} />
              <Legend />
              <Bar dataKey="survive" stackId="a" fill="#34d399" />
              <Bar dataKey="not_survive" stackId="a" fill="#f87171" name="Not Survive" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(0, 1fr)', gap: '24px' }}>
        <div style={{ ...glass, padding: '20px', height: '300px' }}>
          <h3 style={{ fontSize: '14px', color: 'white', margin: '0 0 16px' }}>Max Heart Rate Histogram</h3>
          <ResponsiveContainer width="100%" height="85%">
            <BarChart data={data.hr_buckets}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.1)" />
              <XAxis dataKey="hr" stroke="#94a3b8" fontSize={11} tickFormatter={v=>v.split('-')[0]} />
              <YAxis stroke="#94a3b8" fontSize={11} />
              <Tooltip contentStyle={{background:'#1e293b', border:'1px solid rgba(255,255,255,0.1)'}} />
              <Legend />
              <Bar dataKey="survive" stackId="a" fill="#34d399" />
              <Bar dataKey="not_survive" stackId="a" fill="#f87171" name="Not Survive" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

// ─── DASHBOARD 6: PATIENT HISTORY ───────────────────────────────────
export function Dashboard6_History({ onSelectPatient }) {
  const [patients, setPatients] = useState([]);
  const [search, setSearch] = useState('');
  const [filter, setFilter] = useState('all');

  const load = async () => {
    try { const data = await fetchPatients(search, filter); setPatients(data.patients); }
    catch(e) { console.error(e); }
  };
  
  useEffect(() => { load(); }, [search, filter]);

  const remove = async (id) => {
    if(window.confirm('Delete patient record?')) { await deletePatient(id); load(); }
  };

  const toggle = async (id) => {
    await toggleWatchlist(id); load();
  };

  return (
    <div style={{ padding: '30px', maxWidth: '1200px', margin: '0 auto' }}>
      <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'white', margin: '0 0 8px 0' }}>Patient History</h2>
      <p style={{ color: '#94a3b8', margin: '0 0 24px', fontSize: '14px' }}>Search and review past clinical predictions.</p>

      <div style={{ ...glass, padding: '20px', marginBottom: '24px', display: 'flex', gap: '16px', flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', background: 'rgba(255,255,255,0.05)', borderRadius: '10px', padding: '0 12px', flex: 1, minWidth: '200px' }}>
          <Search style={{ color: '#64748b', width: '18px' }} />
          <input type="text" placeholder="Search by PAT-ID or Name..." value={search} onChange={e=>setSearch(e.target.value)}
            style={{ background: 'transparent', border: 'none', color: 'white', padding: '12px', width: '100%', outline: 'none', fontSize: '14px' }}/>
        </div>
        <select value={filter} onChange={e=>setFilter(e.target.value)} style={{ background: 'rgba(255,255,255,0.05)', border: 'none', color: 'white', borderRadius: '10px', padding: '0 16px', outline: 'none', cursor: 'pointer' }}>
          <option value="all">All Patients</option>
          <option value="survive">Low Risk (Survive)</option>
          <option value="risk">High Risk (Not Survive)</option>
          <option value="watchlist">Watchlist Only</option>
        </select>
      </div>

      <div style={{ ...glass, overflow: 'hidden' }}>
        <table style={{ width: '100%', borderCollapse: 'collapse', textAlign: 'left' }}>
          <thead>
            <tr style={{ background: 'rgba(255,255,255,0.02)', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
              <th style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '12px', fontWeight: 600 }}>PATIENT ID</th>
              <th style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '12px', fontWeight: 600 }}>NAME</th>
              <th style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '12px', fontWeight: 600 }}>AGE / SEX</th>
              <th style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '12px', fontWeight: 600 }}>DATE</th>
              <th style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '12px', fontWeight: 600 }}>PREDICTION</th>
              <th style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '12px', fontWeight: 600 }}>ACTIONS</th>
            </tr>
          </thead>
          <tbody>
            {patients.map(p => (
              <tr key={p.id} style={{ borderBottom: '1px solid rgba(255,255,255,0.02)' }}>
                <td style={{ padding: '16px 20px', color: 'white', fontSize: '13px', fontFamily: 'monospace' }}>
                  {p.watchlist ? <ShieldAlert style={{ color: '#facc15', width: '14px', display: 'inline', marginRight:'6px' }}/> : null}
                  {p.id}
                </td>
                <td style={{ padding: '16px 20px', color: '#cbd5e1', fontSize: '14px' }}>{p.name || 'Unnamed'}</td>
                <td style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '13px' }}>{p.age} / {p.sex===0?'F':'M'}</td>
                <td style={{ padding: '16px 20px', color: '#94a3b8', fontSize: '13px' }}>{p.date}</td>
                <td style={{ padding: '16px 20px' }}>
                  {p.prediction === 0 
                    ? <span style={{ padding: '4px 10px', background: 'rgba(52,211,153,0.1)', color: '#34d399', borderRadius: '100px', fontSize: '11px', fontWeight: 700 }}>LOW RISK</span>
                    : <span style={{ padding: '4px 10px', background: 'rgba(239,68,68,0.1)', color: '#f87171', borderRadius: '100px', fontSize: '11px', fontWeight: 700 }}>HIGH RISK</span>}
                </td>
                <td style={{ padding: '16px 20px', display: 'flex', gap: '10px' }}>
                  <button onClick={()=>onSelectPatient(p)} style={{ background: 'transparent', border: '1px solid rgba(139,92,246,0.3)', color: '#c084fc', padding: '4px 10px', borderRadius: '6px', fontSize: '11px', cursor: 'pointer' }}>View</button>
                  <button onClick={()=>toggle(p.id)} style={{ background: 'transparent', border: '1px solid rgba(250,204,21,0.3)', color: '#facc15', padding: '4px 10px', borderRadius: '6px', fontSize: '11px', cursor: 'pointer' }}>{p.watchlist?'Unwatch':'Watch'}</button>
                  <button onClick={()=>remove(p.id)} style={{ background: 'transparent', border: 'none', color: '#64748b', cursor: 'pointer' }}><Trash2 style={{ width:'14px' }}/></button>
                </td>
              </tr>
            ))}
            {patients.length === 0 && <tr><td colSpan="6" style={{ padding: '40px', textAlign: 'center', color: '#64748b' }}>No patients found.</td></tr>}
          </tbody>
        </table>
      </div>
    </div>
  );
}

// ─── DASHBOARD 7: REPORT CENTER ─────────────────────────────────────
import html2canvas from 'html2canvas';
import { jsPDF } from 'jspdf';

export function Dashboard7_Report({ patient, result }) {
  const [generating, setGenerating] = useState(false);
  const reportRef = useRef(null);

  if (!result || !patient) return <div style={{ padding: '30px' }}><p style={{ color: '#94a3b8' }}>Please select a patient from history or run a prediction.</p></div>;

  const handleDownloadPDF = async () => {
    if (!reportRef.current) return;
    setGenerating(true);
    try {
      const canvas = await html2canvas(reportRef.current, {
        scale: 2,
        useCORS: true,
        backgroundColor: '#ffffff'
      });
      const imgData = canvas.toDataURL('image/png');
      const pdf = new jsPDF('p', 'mm', 'a4');
      const pdfWidth = pdf.internal.pageSize.getWidth();
      const pdfHeight = (canvas.height * pdfWidth) / canvas.width;
      
      pdf.addImage(imgData, 'PNG', 0, 0, pdfWidth, pdfHeight);
      pdf.save(`HEART-AI_Report_${patient.id || 'new'}.pdf`);
    } catch (err) {
      console.error('PDF Generation Error:', err);
      alert('Failed to generate PDF. Check console.');
    } finally {
      setGenerating(false);
    }
  };

  return (
    <div style={{ padding: '30px', maxWidth: '900px', margin: '0 auto' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '24px' }}>
        <div>
          <h2 style={{ fontSize: '24px', fontWeight: 800, color: 'white', margin: '0 0 8px 0' }}>Report Center</h2>
          <p style={{ color: '#94a3b8', margin: 0, fontSize: '14px' }}>Generate high-fidelity PDF clinical report.</p>
        </div>
        <button 
          onClick={handleDownloadPDF} 
          disabled={generating}
          style={{ background: generating ? '#475569' : 'linear-gradient(135deg,#2dd4bf,#60a5fa)', border: 'none', padding: '12px 24px', borderRadius: '10px', color: 'white', fontWeight: 700, fontSize: '14px', cursor: generating ? 'not-allowed' : 'pointer', display: 'flex', alignItems: 'center', gap: '8px', transition: 'all 0.2s' }}>
          <Download style={{ width: '16px' }} /> {generating ? 'Generating...' : 'Download Official PDF'}
        </button>
      </div>

      <div ref={reportRef} id="print-area" style={{ background: '#fff', padding: '50px', borderRadius: '8px', color: '#0f172a', boxShadow: '0 20px 50px rgba(0,0,0,0.5)' }}>

        <div style={{ borderBottom: '2px solid #0f172a', paddingBottom: '20px', marginBottom: '20px', display: 'flex', justifyContent: 'space-between' }}>
          <div>
            <h1 style={{ margin: '0 0 4px', fontSize: '24px', fontWeight: 900 }}>HEART-AI CDSS</h1>
            <p style={{ margin: 0, fontSize: '12px', color: '#475569', textTransform: 'uppercase' }}>Clinical Decision Support Report</p>
          </div>
          <div style={{ textAlign: 'right', fontSize: '12px', color: '#475569' }}>
            <p style={{ margin: '0 0 4px' }}>Date: {new Date().toLocaleDateString()}</p>
            <p style={{ margin: 0 }}>ID: {patient.id || 'Pending Save'}</p>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginBottom: '30px' }}>
          <div>
            <h3 style={{ fontSize: '11px', textTransform: 'uppercase', color: '#64748b', margin: '0 0 8px' }}>Patient Info</h3>
            <p style={{ margin: '0 0 4px', fontSize: '14px', fontWeight: 600 }}>{patient.patientName || 'Unnamed Patient'}</p>
            <p style={{ margin: 0, fontSize: '13px' }}>Age: {patient.age} | Sex: {patient.sex==1?'Male':'Female'} | Clinic: {patient.doctorName || 'N/A'}</p>
          </div>
          <div style={{ background: result.prediction===0?'#ecfdf5':'#fef2f2', border: `1px solid ${result.prediction===0?'#6ee7b7':'#fca5a5'}`, padding: '16px', borderRadius: '8px' }}>
            <h3 style={{ fontSize: '11px', textTransform: 'uppercase', color: result.prediction===0?'#059669':'#dc2626', margin: '0 0 8px', fontWeight: 800 }}>Model Prediction</h3>
            <p style={{ margin: '0 0 4px', fontSize: '16px', fontWeight: 900, color: result.prediction===0?'#059669':'#dc2626' }}>
              {result.prediction===0?'LOW RISK OF MORTALITY':'HIGH RISK OF MORTALITY'}
            </p>
            <p style={{ margin: 0, fontSize: '12px', color: '#475569' }}>Probability: {(result.probability*100).toFixed(1)}% | Confidence: {result.confidence}%</p>
          </div>
        </div>

        <div style={{ marginBottom: '30px' }}>
          <h3 style={{ fontSize: '11px', textTransform: 'uppercase', color: '#64748b', margin: '0 0 12px', borderBottom: '1px solid #e2e8f0', paddingBottom: '8px' }}>Clinical Values</h3>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: '12px', fontSize: '12px' }}>
            <div><strong>Blood Pressure:</strong> {patient.restingBP} mmHg</div>
            <div><strong>Cholesterol:</strong> {patient.cholesterol} mg/dL</div>
            <div><strong>Max HR:</strong> {patient.maxHR} bpm</div>
            <div><strong>Chest Pain Type:</strong> {patient.chestPain}</div>
            <div><strong>Fasting Blood Sugar:</strong> {patient.fastingBS}</div>
            <div><strong>Resting ECG:</strong> {patient.restingECG}</div>
            <div><strong>Exercise Angina:</strong> {patient.exerciseAngina}</div>
            <div><strong>Oldpeak:</strong> {patient.oldpeak}</div>
            <div><strong>ST Slope:</strong> {patient.stSlope}</div>
          </div>
        </div>

        <div style={{ marginBottom: '30px' }}>
          <h3 style={{ fontSize: '11px', textTransform: 'uppercase', color: '#64748b', margin: '0 0 12px', borderBottom: '1px solid #e2e8f0', paddingBottom: '8px' }}>Key Risk Factors</h3>
          <ul style={{ margin: 0, paddingLeft: '20px', fontSize: '13px', lineHeight: '1.6' }}>
            {result.risk_factors?.map((r,i) => (
              <li key={i}><strong>{r.name}:</strong> {r.value} <span style={{ color: r.level==='critical'?'#dc2626':r.level==='high'?'#ea580c':'#ca8a04', fontSize: '11px', fontWeight: 700 }}>({r.level.toUpperCase()} IMPACT)</span></li>
            ))}
            {(!result.risk_factors || result.risk_factors.length === 0) && <li>No major risk factor abnormalities detected.</li>}
          </ul>
        </div>

        <div style={{ fontSize: '10px', color: '#94a3b8', borderTop: '1px solid #e2e8f0', paddingTop: '16px', textAlign: 'center' }}>
          <strong>DISCLAIMER:</strong> This report is generated by an AI ensemble model for Clinical Decision Support. 
          It does not substitute professional medical advice. Final diagnostic and therapeutic decisions must be made by a licensed physician.
          Model details: 8-Model Stacking Ensemble (Accuracy: 95.13%).
        </div>
      </div>
    </div>
  );
}
