import React, { useState, useEffect } from 'react';
import Sidebar from './layout/Sidebar';
import { fetchHealth, callPredict } from './utils/api';
import { Dashboard1_Intake, Dashboard2_Prediction, Dashboard3_Insights, Dashboard4_PatientAnalysis, EMPTY_PATIENT } from './pages/Dashboards';
import { Dashboard5_Analytics, Dashboard6_History, Dashboard7_Report } from './pages/Dashboards_Part2';
import Hero from './components/Hero';

export default function App() {
  const [activeNav, setActiveNav] = useState(0);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(false);
  
  // Cross-dashboard state
  const [currentPatient, setCurrentPatient] = useState({...EMPTY_PATIENT});
  const [currentResult, setCurrentResult] = useState(null);

  // Poll backend health
  useEffect(() => {
    const poll = async () => {
      const h = await fetchHealth();
      setHealth(h);
      if (h && !h.ready && h.training) setTimeout(poll, 5000);
    };
    poll();
  }, []);

  const handlePredict = async () => {
    setLoading(true);
    try {
      const result = await callPredict(currentPatient);
      // Ensure we merge the patient properties if patientName/doctorName missing but exist in state
      setCurrentResult({
        ...result,
        patientData: currentPatient
      });
      // Move to Prediction Result dashboard after success
      setActiveNav(2);
    } catch(e) {
      alert(`API Error: ${e.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleSelectPatientFromHistory = (patientFromDb) => {
    // Populate current patient and result from history click
    const mappedPatient = {
      ...EMPTY_PATIENT,
      patientName: patientFromDb.name || '',
      doctorName: patientFromDb.doctor || '',
      age: patientFromDb.age,
      sex: patientFromDb.sex,
      chestPain: patientFromDb.chest_pain,
      restingBP: patientFromDb.resting_bp,
      cholesterol: patientFromDb.cholesterol,
      fastingBS: patientFromDb.fasting_bs,
      restingECG: patientFromDb.resting_ecg,
      maxHR: patientFromDb.max_hr,
      exerciseAngina: patientFromDb.exercise_angina,
      oldpeak: patientFromDb.oldpeak,
      stSlope: patientFromDb.st_slope,
      id: patientFromDb.id
    };
    setCurrentPatient(mappedPatient);
    setCurrentResult({
      prediction: patientFromDb.prediction,
      probability: patientFromDb.probability,
      confidence: patientFromDb.confidence,
      risk_factors: patientFromDb.risk_factors,
      patientData: mappedPatient
    });
    // Navigate to Prediction Details
    setActiveNav(2);
  };

  // Render proper dashboard component
  const renderDashboard = () => {
    switch (activeNav) {
      case 0:
        return <Hero onStart={() => setActiveNav(1)} />;
      case 1: 
        return <Dashboard1_Intake patient={currentPatient} setPatient={setCurrentPatient} onPredict={handlePredict} loading={loading} />;
      case 2: 
        return <Dashboard2_Prediction result={currentResult} onNav={setActiveNav} />;
      case 3: 
        return <Dashboard3_Insights result={currentResult} />;
      case 4: 
        return <Dashboard4_PatientAnalysis patient={currentPatient} />;
      case 5: 
        return <Dashboard5_Analytics />;
      case 6: 
        return <Dashboard6_History onSelectPatient={handleSelectPatientFromHistory} />;
      case 7: 
        return <Dashboard7_Report patient={currentPatient} result={currentResult} />;
      default: 
        return <div>Not Found</div>;
    }
  };

  return (
    <div style={{ display: 'flex', minHeight: '100vh', background: '#0f172a', color: 'white', fontFamily: 'Inter, system-ui, sans-serif' }}>
      <Sidebar activeNav={activeNav} setActiveNav={setActiveNav} health={health} />
      
      <main style={{ marginLeft: '260px', flex: 1, padding: '20px' }}>
        <div style={{ background: 'radial-gradient(ellipse at 50% -20%, rgba(139,92,246,0.15) 0%, rgba(15,23,42,0) 60%)', minHeight: '100%', borderRadius: '24px', position: 'relative' }}>
          {renderDashboard()}
        </div>
      </main>

      <style>{`
        * { box-sizing: border-box; }
        body { margin: 0; padding: 0; background: #0f172a; }
        ::-webkit-scrollbar { width: 8px; }
        ::-webkit-scrollbar-track { background: rgba(0,0,0,0.1); }
        ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 4px; }
        @media print {
          body * { visibility: hidden; }
          #print-area, #print-area * { visibility: visible; }
          #print-area { position: absolute; left: 0; top: 0; width: 100%; box-shadow: none !important; }
        }
      `}</style>
    </div>
  );
}
