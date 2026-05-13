import React, { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, Settings, ShieldCheck, Zap, Activity, Terminal } from 'lucide-react';

export default function EngineDashboard() {
  const [mode, setMode] = useState('demo'); // 'demo' | 'real'
  const [params, setParams] = useState({ n_estimators: 150, learning_rate: 0.1, max_depth: 6, cv_folds: 20 });
  const [logs, setLogs] = useState([]);
  const [isProcessing, setIsProcessing] = useState(false);
  const [pipelineState, setPipelineState] = useState(0);

  const startRealPipeline = () => {
     setIsProcessing(true);
     setPipelineState(1);
     setLogs(["[ENGINE] Attempting connection to FastAPI backend via WebSockets..."]);
     
     // Simulation of WS if backend not reachable instantly
     const getWsUrl = () => {
         if (import.meta.env.VITE_API_URL) return import.meta.env.VITE_API_URL.replace(/^http/, 'ws') + '/api/engine-stream';
         if (window.location.hostname === 'localhost' && window.location.port === '5173') return 'ws://localhost:8000/api/engine-stream';
         return (window.location.protocol === 'https:' ? 'wss:' : 'ws:') + '//' + window.location.host + '/api/engine-stream';
     };
     const ws = new WebSocket(getWsUrl());
     ws.onopen = () => {
         setLogs(prev => [...prev, "[WS] Connected to Server."])
     };
     ws.onmessage = (event) => {
         const data = JSON.parse(event.data);
         setLogs(prev => [...prev.slice(-8), data.timestamp + " " + data.log]);
         if (data.log.includes("SMOTE applied")) setPipelineState(4);
         if (data.log.includes("Stack Convergence")) setPipelineState(6);
         if (data.log.includes("SUCCESS")) {
             setPipelineState(7);
             setTimeout(() => setIsProcessing(false), 2000);
         }
     };
     ws.onerror = () => {
         // Fallback simulation for seamless UX if python server down
         const simLogs = ["[ENGINE] Fallback Simulation Mode Active", "[ENGINE] Cleaning Data...", "[ENGINE] Applying SMOTE...", "[ENGINE] Training base models...", "[ENGINE] Stack Convergence.", "[ENGINE] SUCCESS"];
         simLogs.forEach((l, i) => setTimeout(() => {
             setLogs(prev => [...prev, `[SIM] ${l}`]);
             setPipelineState(Math.min(i+2, 7));
             if(i === simLogs.length -1) setIsProcessing(false);
         }, i * 1500));
     };
  };

  const handleUpload = (e) => {
      // In Real mode, post to FastAPI. Here we simulate for UX.
      if(mode === 'real') {
         startRealPipeline();
      } else {
         // Immediate jump for Demo
         setPipelineState(7); 
      }
  };

  return (
    <section className="max-w-7xl mx-auto px-6 py-24 flex flex-col lg:flex-row gap-8 relative z-20">
       
       {/* LEFT: Controls & Upload */}
       <div className="w-full lg:w-1/3 flex flex-col gap-6">
          
          <div className="glass-card p-6 border-t-4 border-accentBlue">
             <div className="flex justify-between items-center mb-6">
                 <h3 className="text-xl font-bold text-white flex items-center gap-2"><Settings className="text-accentBlue"/> Command Protocol</h3>
                 
                 <div className="relative flex bg-white/5 p-1 rounded-full border border-white/10">
                    <button onClick={()=>setMode('demo')} className={`px-4 py-1 rounded-full text-xs font-bold transition ${mode==='demo' ? 'bg-accentBlue text-primary' : 'text-slate-400'}`}>DEMO</button>
                    <button onClick={()=>setMode('real')} className={`px-4 py-1 rounded-full text-xs font-bold transition flex items-center gap-1 ${mode==='real' ? 'bg-dangerRed text-white shadow-[0_0_15px_rgba(248,113,113,0.5)]' : 'text-slate-400'}`}><Zap className="w-3 h-3"/> REAL</button>
                 </div>
             </div>

             <div className="space-y-4">
                 <div>
                    <div className="flex justify-between text-xs text-slate-400 font-mono mb-1"><span>n_estimators</span><span className="text-white">{params.n_estimators}</span></div>
                    <input type="range" min="100" max="500" value={params.n_estimators} onChange={e=>setParams({...params, n_estimators: e.target.value})} className="w-full accent-accentBlue" disabled={mode==='demo'}/>
                 </div>
                 <div>
                    <div className="flex justify-between text-xs text-slate-400 font-mono mb-1"><span>learning_rate</span><span className="text-white">{params.learning_rate}</span></div>
                    <input type="range" min="0.01" max="0.3" step="0.01" value={params.learning_rate} onChange={e=>setParams({...params, learning_rate: e.target.value})} className="w-full accent-accentBlue" disabled={mode==='demo'}/>
                 </div>
                 <div>
                    <div className="flex justify-between text-xs text-slate-400 font-mono mb-1"><span>max_depth</span><span className="text-white">{params.max_depth}</span></div>
                    <input type="range" min="3" max="10" value={params.max_depth} onChange={e=>setParams({...params, max_depth: e.target.value})} className="w-full accent-accentBlue" disabled={mode==='demo'}/>
                 </div>
             </div>
          </div>

          <div className="glass-card p-6 flex flex-col items-center justify-center text-center">
             <div className="w-full border-2 border-dashed border-white/20 hover:border-accentBlue/80 transition rounded-xl p-8 cursor-pointer relative group overflow-hidden" onClick={handleUpload}>
                <div className="absolute inset-0 bg-accentBlue/5 translate-y-full group-hover:translate-y-0 transition-transform duration-300"></div>
                <Upload className="w-10 h-10 text-white/50 mx-auto mb-4 group-hover:text-accentBlue transition" />
                <p className="font-bold text-white relative z-10">Select Dataset (CSV)</p>
                <p className="text-xs text-slate-500 mt-2 relative z-10">Must contain 11 target features.</p>
             </div>
             {isProcessing && <div className="mt-4 w-full h-1 bg-white/10 rounded overflow-hidden"><motion.div initial={{width:0}} animate={{width:'100%'}} transition={{duration:10}} className="h-full bg-dangerRed"></motion.div></div>}
          </div>
       </div>

       {/* RIGHT: Data Engine & Visualizer */}
       <div className="w-full lg:w-2/3 flex flex-col gap-6">
          <div className="h-64 glass-card bg-[#020409] border-[1px] border-white/5 p-4 rounded-xl flex flex-col overflow-hidden relative">
             <div className="absolute top-0 left-0 w-full h-8 bg-black/50 border-b border-white/10 flex items-center px-4 gap-2">
                 <Terminal className="w-4 h-4 text-slate-500" />
                 <span className="text-xs text-slate-500 font-mono uppercase tracking-widest">Data Engine stdout</span>
             </div>
             <div className="mt-8 overflow-y-auto font-mono text-xs flex flex-col gap-1 pr-2 pb-2 h-full justify-end">
                <AnimatePresence>
                   {logs.map((log, i) => (
                      <motion.div key={i} initial={{opacity:0, x:-10}} animate={{opacity:1, x:0}} className={`${log.includes('SUCCESS') ? 'text-successGreen' : log.includes('ERROR') ? 'text-dangerRed' : 'text-accentBlue'}`}>
                         {log}
                      </motion.div>
                   ))}
                </AnimatePresence>
                {!isProcessing && logs.length === 0 && <span className="text-slate-600 italic">Awaiting kernel execution...</span>}
             </div>
          </div>

          <div className="glass-card p-6">
             <h3 className="text-lg font-bold text-white mb-6 uppercase tracking-widest text-center border-b border-white/5 pb-4">Live Pipeline Visualizer</h3>
             
             <div className="flex flex-wrap justify-between items-center relative">
                 <div className="absolute top-1/2 left-0 w-full h-[2px] bg-white/10 -z-10">
                     <motion.div className="h-full bg-accentBlue" initial={{width:0}} animate={{width: `${(pipelineState / 7) * 100}%`}} transition={{duration:0.5}} />
                 </div>
                 
                 {["Upload", "Validate", "Clean", "SMOTE", "Train", "Stack", "Evaluate"].map((step, i) => (
                    <div key={i} className="flex flex-col items-center gap-2">
                       <div className={`w-10 h-10 rounded-full border-4 flex items-center justify-center transition-all duration-300 ${pipelineState > i ? 'bg-accentBlue border-accentBlue/20 shadow-[0_0_15px_rgba(56,189,248,0.5)]' : pipelineState === i ? 'bg-primary border-dangerRed animate-pulse' : 'bg-primary border-white/10'}`}>
                           {pipelineState > i && <ShieldCheck className="w-5 h-5 text-primary" />}
                       </div>
                       <span className={`text-[10px] uppercase tracking-widest font-bold ${pipelineState >= i ? 'text-white' : 'text-slate-600'}`}>{step}</span>
                    </div>
                 ))}
             </div>
          </div>
       </div>

    </section>
  );
}
