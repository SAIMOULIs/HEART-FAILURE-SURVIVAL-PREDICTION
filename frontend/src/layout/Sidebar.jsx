import React from 'react';
import { Activity, ClipboardList, TrendingUp, PieChart, Database, List, FileText, Server, Home } from 'lucide-react';

export default function Sidebar({ activeNav, setActiveNav, health }) {
  const navs = [
    { id: 0, label: 'Home', icon: Home },
    { id: 1, label: 'Patient Intake', icon: ClipboardList },
    { id: 2, label: 'Prediction Result', icon: Activity },
    { id: 3, label: 'Clinical Insights', icon: TrendingUp },
    { id: 4, label: 'Patient Analysis', icon: PieChart },
    { id: 5, label: 'Dataset Analytics', icon: Database },
    { id: 6, label: 'Patient History', icon: List },
    { id: 7, label: 'Report Center', icon: FileText },
  ];

  return (
    <div style={{ 
      width: '260px', 
      background: 'rgba(15,23,42,0.95)', 
      borderRight: '1px solid rgba(255,255,255,0.05)', 
      display: 'flex', flexDirection: 'column', 
      height: '100vh', position: 'fixed', left: 0, top: 0, zIndex: 100 
    }}>
      <div style={{ padding: '24px 20px', display: 'flex', alignItems: 'center', gap: '12px', borderBottom: '1px solid rgba(255,255,255,0.05)' }}>
        <div style={{ background: 'linear-gradient(135deg,#8b5cf6,#ec4899)', padding: '8px', borderRadius: '10px' }}>
          <Activity style={{ color: 'white', width: '20px', height: '20px' }} />
        </div>
        <div>
          <h1 style={{ color: 'white', fontSize: '16px', fontWeight: 900, margin: 0, letterSpacing: '0.05em' }}>HEART-AI</h1>
          <p style={{ color: '#94a3b8', fontSize: '10px', fontWeight: 700, margin: 0, textTransform: 'uppercase', letterSpacing: '0.1em' }}>CDSS Platform</p>
        </div>
      </div>

      <nav style={{ padding: '20px 12px', flex: 1, display: 'flex', flexDirection: 'column', gap: '4px' }}>
        <p style={{ fontSize: '11px', fontWeight: 700, color: '#64748b', textTransform: 'uppercase', letterSpacing: '0.1em', padding: '0 8px', marginBottom: '8px' }}>Dashboards</p>
        
        {navs.map((n) => {
          const Icon = n.icon;
          const isActive = activeNav === n.id;
          return (
            <button
              key={n.id}
              onClick={() => setActiveNav(n.id)}
              style={{
                display: 'flex', alignItems: 'center', gap: '12px', 
                padding: '12px 16px', borderRadius: '10px',
                background: isActive ? 'rgba(139,92,246,0.15)' : 'transparent',
                border: `1px solid ${isActive ? 'rgba(139,92,246,0.3)' : 'transparent'}`,
                color: isActive ? 'white' : '#94a3b8',
                fontSize: '13px', fontWeight: isActive ? 700 : 600,
                cursor: 'pointer', transition: 'all 0.2s',
                textAlign: 'left', width: '100%'
              }}
              onMouseEnter={(e) => {
                if(!isActive) {
                  e.currentTarget.style.background = 'rgba(255,255,255,0.03)';
                  e.currentTarget.style.color = '#cbd5e1';
                }
              }}
              onMouseLeave={(e) => {
                if(!isActive) {
                  e.currentTarget.style.background = 'transparent';
                  e.currentTarget.style.color = '#94a3b8';
                }
              }}
            >
              <Icon style={{ width: '16px', color: isActive ? '#c084fc' : '#64748b' }} />
              {n.label}
            </button>
          )
        })}
      </nav>

      <div style={{ padding: '20px', borderTop: '1px solid rgba(255,255,255,0.05)', background: 'rgba(0,0,0,0.2)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '10px' }}>
          <Server style={{ width: '14px', color: health?.ready ? '#34d399' : health?.training ? '#facc15' : '#f87171' }} />
          <div>
            <p style={{ color: 'white', fontSize: '12px', fontWeight: 700, margin: 0 }}>
              {health?.ready ? 'Model Ready' : health?.training ? 'Training...' : 'Disconnected'}
            </p>
            {health?.accuracy && (
              <p style={{ color: '#64748b', fontSize: '10px', margin: '2px 0 0' }}>
                Acc: {Number(health.accuracy).toFixed(1)}% | AUC: {(Number(health.auc) * 100).toFixed(1)}%
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
