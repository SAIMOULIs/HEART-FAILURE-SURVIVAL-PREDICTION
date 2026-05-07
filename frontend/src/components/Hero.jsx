import React, { useRef, useState, useEffect, useCallback } from 'react';
import { motion, useMotionValue, useTransform, useSpring, AnimatePresence } from 'framer-motion';

// ─── Neural Network Particle Background ────────────────────────────────────
function NeuralBackground() {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    let animId;

    const resize = () => {
      canvas.width  = window.innerWidth;
      canvas.height = window.innerHeight;
    };
    resize();
    window.addEventListener('resize', resize);

    const NUM = 80;
    const nodes = Array.from({ length: NUM }, () => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      vx: (Math.random() - 0.5) * 0.35,
      vy: (Math.random() - 0.5) * 0.35,
      r: Math.random() * 2 + 1,
      pulse: Math.random() * Math.PI * 2,
    }));

    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Move nodes
      nodes.forEach(n => {
        n.x += n.vx; n.y += n.vy; n.pulse += 0.015;
        if (n.x < 0 || n.x > canvas.width)  n.vx *= -1;
        if (n.y < 0 || n.y > canvas.height) n.vy *= -1;
      });

      // Draw connections
      for (let i = 0; i < NUM; i++) {
        for (let j = i + 1; j < NUM; j++) {
          const dx = nodes[i].x - nodes[j].x;
          const dy = nodes[i].y - nodes[j].y;
          const dist = Math.sqrt(dx * dx + dy * dy);
          if (dist < 150) {
            const alpha = (1 - dist / 150) * 0.18;
            const grad = ctx.createLinearGradient(nodes[i].x, nodes[i].y, nodes[j].x, nodes[j].y);
            grad.addColorStop(0, `rgba(139,92,246,${alpha})`);
            grad.addColorStop(1, `rgba(236,72,153,${alpha})`);
            ctx.strokeStyle = grad;
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            ctx.moveTo(nodes[i].x, nodes[i].y);
            ctx.lineTo(nodes[j].x, nodes[j].y);
            ctx.stroke();
          }
        }
      }

      // Draw nodes
      nodes.forEach(n => {
        const pulse = 0.5 + 0.5 * Math.sin(n.pulse);
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r * (0.7 + pulse * 0.6), 0, Math.PI * 2);
        ctx.fillStyle = `rgba(139,92,246,${0.3 + pulse * 0.3})`;
        ctx.shadowBlur = 8 * pulse;
        ctx.shadowColor = '#8b5cf6';
        ctx.fill();
        ctx.shadowBlur = 0;
      });

      animId = requestAnimationFrame(draw);
    };
    draw();

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('resize', resize);
    };
  }, []);

  return (
    <canvas
      ref={canvasRef}
      style={{ position: 'absolute', inset: 0, width: '100%', height: '100%', pointerEvents: 'none', zIndex: 1 }}
    />
  );
}

// ─── Live ECG Line at bottom ───────────────────────────────────────────────
function ECGLine({ triggered }) {
  const canvasRef = useRef(null);
  const posRef = useRef(0);
  const ampRef = useRef(1);

  useEffect(() => {
    if (triggered) ampRef.current = 8;
  }, [triggered]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    let animId;

    canvas.width  = window.innerWidth;
    canvas.height = 80;

    const W = canvas.width, H = canvas.height, mid = H / 2;
    let trail = [];

    function ecgY(x) {
      const cycle = 140;
      const phase = ((x % cycle) + cycle) % cycle;
      const amp = ampRef.current;
      if (phase < 12)  return mid + Math.sin(phase * 0.25) * 3 * amp / 3;
      if (phase < 22)  return mid - Math.sin((phase - 12) * 0.3) * 5 * amp / 3;
      if (phase < 30)  return mid + (phase - 22) * 5 * (amp / 3);
      if (phase < 34)  return mid + 40 * amp - (phase - 30) * 25 * (amp / 3);
      if (phase < 40)  return mid - (40 - phase) * 5.5 * (amp / 3);
      if (phase < 58)  return mid + Math.sin((phase - 40) * 0.38) * 8 * (amp / 3);
      return mid;
    }

    const draw = () => {
      ctx.clearRect(0, 0, W, H);
      if (ampRef.current > 1) ampRef.current *= 0.985;
      if (ampRef.current < 1) ampRef.current = 1;

      posRef.current += 3;
      trail.push(posRef.current);
      if (trail.length > Math.ceil(W / 3)) trail.shift();

      const glowIntensity = Math.min(ampRef.current * 4, 30);

      // gradient line
      const grad = ctx.createLinearGradient(0, 0, W, 0);
      grad.addColorStop(0, 'rgba(52,211,153,0)');
      grad.addColorStop(0.7, 'rgba(52,211,153,0.6)');
      grad.addColorStop(1, 'rgba(52,211,153,1)');

      ctx.shadowBlur = glowIntensity;
      ctx.shadowColor = '#34d399';
      ctx.strokeStyle = grad;
      ctx.lineWidth = 2;
      ctx.beginPath();
      trail.forEach((tx, i) => {
        const sx = (i / trail.length) * W;
        const sy = ecgY(tx);
        i === 0 ? ctx.moveTo(sx, sy) : ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.shadowBlur = 0;

      // dot
      const lx = W - 3;
      const ly = ecgY(posRef.current);
      const dotGlow = Math.min(ampRef.current * 6, 40);
      ctx.beginPath();
      ctx.arc(lx, ly, 4, 0, Math.PI * 2);
      ctx.fillStyle = '#34d399';
      ctx.shadowBlur = dotGlow;
      ctx.shadowColor = '#34d399';
      ctx.fill();
      ctx.shadowBlur = 0;

      animId = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(animId);
  }, []);

  return (
    <canvas
      ref={canvasRef}
      style={{ position: 'absolute', bottom: 0, left: 0, width: '100%', height: '80px', pointerEvents: 'none', zIndex: 3 }}
    />
  );
}

// ─── Advanced Click Effect ─────────────────────────────────────────────────
function ClickEffect({ effects, onDone }) {
  return (
    <AnimatePresence>
      {effects.map(e => (
        <React.Fragment key={e.id}>
          {/* Shockwave rings */}
          {[0, 1, 2, 3].map(ring => (
            <motion.div
              key={`ring-${ring}`}
              style={{
                position: 'fixed', left: e.x, top: e.y,
                width: 0, height: 0,
                borderRadius: '50%',
                border: `2px solid ${['#8b5cf6', '#ec4899', '#34d399', '#60a5fa'][ring]}`,
                transform: 'translate(-50%, -50%)',
                pointerEvents: 'none', zIndex: 9999,
              }}
              initial={{ width: 0, height: 0, opacity: 0.9 }}
              animate={{ width: 500 + ring * 120, height: 500 + ring * 120, opacity: 0 }}
              transition={{ duration: 1.2 + ring * 0.2, ease: 'easeOut', delay: ring * 0.08 }}
            />
          ))}

          {/* Central flash */}
          <motion.div
            style={{
              position: 'fixed', left: e.x, top: e.y,
              width: 60, height: 60, borderRadius: '50%',
              background: 'radial-gradient(circle, rgba(255,255,255,0.95), rgba(139,92,246,0.7), transparent)',
              transform: 'translate(-50%, -50%)',
              pointerEvents: 'none', zIndex: 9999, filter: 'blur(2px)',
            }}
            initial={{ scale: 0, opacity: 1 }}
            animate={{ scale: 6, opacity: 0 }}
            transition={{ duration: 0.5, ease: 'easeOut' }}
          />

          {/* DNA helix orbs flying out */}
          {Array.from({ length: 24 }, (_, i) => {
            const angle = (i / 24) * 360;
            const dist = 180 + (i % 3) * 80;
            const rad = (angle * Math.PI) / 180;
            const colors = ['#8b5cf6', '#ec4899', '#34d399', '#60a5fa', '#f472b6', '#facc15'];
            return (
              <motion.div
                key={`orb-${i}`}
                style={{
                  position: 'fixed', left: e.x, top: e.y,
                  width: 8 + (i % 4) * 4, height: 8 + (i % 4) * 4,
                  borderRadius: '50%',
                  background: colors[i % colors.length],
                  boxShadow: `0 0 20px ${colors[i % colors.length]}, 0 0 40px ${colors[i % colors.length]}60`,
                  transform: 'translate(-50%, -50%)',
                  pointerEvents: 'none', zIndex: 9999,
                }}
                initial={{ x: 0, y: 0, opacity: 1, scale: 1 }}
                animate={{
                  x: Math.cos(rad) * dist,
                  y: Math.sin(rad) * dist,
                  opacity: 0, scale: 0,
                  filter: 'blur(4px)',
                }}
                transition={{ duration: 1.0 + (i % 3) * 0.2, ease: [0.25, 0.46, 0.45, 0.94], delay: i * 0.01 }}
              />
            );
          })}

          {/* Trailing comet lines */}
          {Array.from({ length: 12 }, (_, i) => {
            const angle = (i / 12) * 360;
            const rad = (angle * Math.PI) / 180;
            const len = 100 + Math.random() * 150;
            return (
              <motion.div
                key={`comet-${i}`}
                style={{
                  position: 'fixed', left: e.x, top: e.y,
                  width: 2, height: 2,
                  background: `linear-gradient(${angle}deg, transparent, rgba(255,255,255,0.9))`,
                  transformOrigin: '0 0',
                  transform: `translate(-50%,-50%) rotate(${angle}deg)`,
                  pointerEvents: 'none', zIndex: 9998,
                }}
                initial={{ scaleX: 0, scaleY: 1, opacity: 1 }}
                animate={{ scaleX: len, opacity: 0 }}
                transition={{ duration: 0.6, ease: 'easeOut', delay: i * 0.02 }}
              />
            );
          })}

          {/* Screen-wide pulse */}
          <motion.div
            style={{
              position: 'fixed', inset: 0,
              background: 'radial-gradient(circle at 50% 50%, rgba(139,92,246,0.12), rgba(236,72,153,0.08) 40%, transparent 70%)',
              pointerEvents: 'none', zIndex: 9997,
            }}
            initial={{ opacity: 0 }}
            animate={{ opacity: [0, 1, 0] }}
            transition={{ duration: 0.6, ease: 'easeOut' }}
          />
        </React.Fragment>
      ))}
    </AnimatePresence>
  );
}

// ─── Beating Heart (Very Transparent) ─────────────────────────────────────
function HeartBg({ beating }) {
  return (
    <motion.div
      style={{
        position: 'absolute', top: '50%', left: '50%',
        transform: 'translate(-50%, -50%)',
        zIndex: 2, pointerEvents: 'none',
      }}
    >
      <motion.svg
        viewBox="0 0 100 90" width={600} height={540}
        animate={beating
          ? { scale: [1, 1.10, 0.96, 1.06, 1], opacity: [0.06, 0.14, 0.09, 0.12, 0.06] }
          : { scale: [1, 1.04, 1],              opacity: [0.04, 0.08, 0.04] }
        }
        transition={beating
          ? { duration: 0.75, repeat: Infinity, ease: 'easeInOut' }
          : { duration: 3.5,  repeat: Infinity, ease: 'easeInOut' }
        }
      >
        <defs>
          <radialGradient id="hg2" cx="50%" cy="38%" r="65%">
            <stop offset="0%"   stopColor="#f472b6" stopOpacity="1" />
            <stop offset="50%"  stopColor="#8b5cf6" stopOpacity="0.6" />
            <stop offset="100%" stopColor="#0f172a"  stopOpacity="0" />
          </radialGradient>
          <filter id="hblur2">
            <feGaussianBlur stdDeviation="3" />
          </filter>
        </defs>
        <path
          filter="url(#hblur2)"
          fill="url(#hg2)"
          d="M50 85 C50 85 10 55 10 30 C10 15 22 5 35 8 C41 9 47 13 50 18 C53 13 59 9 65 8 C78 5 90 15 90 30 C90 55 50 85 50 85Z"
        />
      </motion.svg>

      {/* Extra outer glow on beat */}
      <AnimatePresence>
        {beating && (
          <motion.div
            key="heartglow"
            initial={{ opacity: 0, scale: 0.5 }}
            animate={{ opacity: [0, 0.4, 0], scale: [0.5, 2.5, 4] }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.9, repeat: Infinity, ease: 'easeOut' }}
            style={{
              position: 'absolute', top: '50%', left: '50%',
              width: 200, height: 200,
              marginLeft: -100, marginTop: -100,
              borderRadius: '50%',
              background: 'radial-gradient(circle, rgba(244,114,182,0.35), transparent)',
              filter: 'blur(20px)',
            }}
          />
        )}
      </AnimatePresence>
    </motion.div>
  );
}

// ─── Title Line — always visible, hover effects only ─────────────────────
function TitleLine({ text, config, beating }) {
  const [hovered, setHovered] = useState(false);

  const {
    fontSize   = 'clamp(2.6rem, 6.5vw, 5.6rem)',
    weight     = 900,
    gradient   = null,
    plainColor = '#ffffff',
    glowColor  = '#8b5cf6',
    letterSpacing = '-0.02em',
    chromatic  = false,
  } = config;

  return (
    <motion.div
      onHoverStart={() => setHovered(true)}
      onHoverEnd={()  => setHovered(false)}
      animate={hovered ? { scale: 1.03, y: -4 } : { scale: 1, y: 0 }}
      transition={{ duration: 0.22, ease: 'easeOut' }}
      style={{
        display: 'block',
        fontSize,
        fontWeight: weight,
        letterSpacing,
        lineHeight: 1.1,
        position: 'relative',
        cursor: 'default',
        overflow: 'visible',
        marginBottom: '0.06em',
        userSelect: 'none',
      }}
    >
      {/* Chromatic aberration ghost layers — only on hover */}
      {chromatic && (
        <>
          <motion.span
            animate={hovered ? { x: -4, opacity: 0.45 } : { x: 0, opacity: 0 }}
            transition={{ duration: 0.18 }}
            aria-hidden
            style={{
              position: 'absolute', inset: 0,
              fontSize, fontWeight: weight, letterSpacing,
              color: 'rgba(255,30,80,0.7)',
              filter: 'blur(1.5px)',
              pointerEvents: 'none',
            }}
          >{text}</motion.span>
          <motion.span
            animate={hovered ? { x: 4, opacity: 0.45 } : { x: 0, opacity: 0 }}
            transition={{ duration: 0.18 }}
            aria-hidden
            style={{
              position: 'absolute', inset: 0,
              fontSize, fontWeight: weight, letterSpacing,
              color: 'rgba(0,210,255,0.7)',
              filter: 'blur(1.5px)',
              pointerEvents: 'none',
            }}
          >{text}</motion.span>
        </>
      )}

      {/* Main text */}
      {gradient ? (
        <motion.span
          animate={{
            backgroundPosition: hovered || beating
              ? ['0% 50%', '100% 50%', '0% 50%']
              : '0% 50%',
          }}
          transition={{ duration: 1.8, repeat: hovered || beating ? Infinity : 0, ease: 'linear' }}
          style={{
            backgroundImage: gradient,
            backgroundClip: 'text',
            WebkitBackgroundClip: 'text',
            color: 'transparent',
            backgroundSize: '300% 100%',
            display: 'block',
            filter: hovered
              ? `drop-shadow(0 0 18px ${glowColor}90)`
              : 'none',
            transition: 'filter 0.25s ease',
          }}
        >
          {text}
        </motion.span>
      ) : (
        <span
          style={{
            color: plainColor,
            display: 'block',
            textShadow: hovered
              ? `0 0 20px ${glowColor}80, 0 0 50px ${glowColor}40`
              : 'none',
            transition: 'text-shadow 0.25s ease',
          }}
        >
          {text}
        </span>
      )}

      {/* Shimmer sweep on hover */}
      <AnimatePresence>
        {hovered && (
          <motion.span
            key="shimmer"
            initial={{ left: '-35%', opacity: 1 }}
            animate={{ left: '135%' }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.5, ease: 'easeInOut' }}
            style={{
              position: 'absolute', top: 0, width: '35%', height: '100%',
              background: 'linear-gradient(90deg, transparent, rgba(255,255,255,0.4), transparent)',
              filter: 'blur(6px)',
              pointerEvents: 'none',
            }}
          />
        )}
      </AnimatePresence>

      {/* Glowing underline bar */}
      <motion.div
        animate={hovered ? { scaleX: 1, opacity: 1 } : { scaleX: 0, opacity: 0 }}
        transition={{ duration: 0.22 }}
        style={{
          position: 'absolute', bottom: -6, left: 0, right: 0,
          height: 2,
          background: gradient || `linear-gradient(90deg, ${glowColor}, ${glowColor}60)`,
          borderRadius: 999,
          transformOrigin: 'left center',
          boxShadow: `0 0 12px ${glowColor}`,
        }}
      />
    </motion.div>
  );
}

// ─── Main Hero ─────────────────────────────────────────────────────────────
export default function Hero({ onStart }) {
  const containerRef = useRef(null);
  const [beating, setBeating] = useState(false);
  const [effects, setEffects] = useState([]);
  const [ecgTriggered, setEcgTriggered] = useState(false);

  const mx = useMotionValue(0);
  const my = useMotionValue(0);
  const rotX = useSpring(useTransform(my, [-300, 300], [10, -10]), { stiffness: 60, damping: 20 });
  const rotY = useSpring(useTransform(mx, [-400, 400], [-10, 10]), { stiffness: 60, damping: 20 });

  const handleMouseMove = (e) => {
    const rect = containerRef.current?.getBoundingClientRect();
    if (!rect) return;
    mx.set(e.clientX - rect.left - rect.width  / 2);
    my.set(e.clientY - rect.top  - rect.height / 2);
  };
  const handleMouseLeave = () => { mx.set(0); my.set(0); };

  const handleClick = useCallback((e) => {
    const id = Date.now();
    setBeating(true);
    setEcgTriggered(t => !t);
    setEffects(prev => [...prev, { id, x: e.clientX, y: e.clientY }]);

    // Beat for 3.5 seconds
    setTimeout(() => setBeating(false), 3500);
    // Remove this effect after animation
    setTimeout(() => setEffects(prev => prev.filter(ef => ef.id !== id)), 1600);
  }, []);

  const titleLines = [
    {
      text: 'Hybrid Optimised',
      config: {
        fontSize: 'clamp(2.4rem, 6vw, 5.2rem)',
        plainColor: '#f8fafc',
        glowColor: '#c084fc',
        letterSpacing: '-0.025em',
        chromatic: true,
      },
    },
    {
      text: 'Ensemble Learning',
      config: {
        fontSize: 'clamp(2.8rem, 7vw, 6rem)',
        gradient: 'linear-gradient(135deg, #a855f7, #ec4899, #f97316, #a855f7)',
        glowColor: '#ec4899',
        letterSpacing: '-0.03em',
      },
    },
    {
      text: 'Framework For',
      config: {
        fontSize: 'clamp(1.6rem, 4vw, 3.4rem)',
        plainColor: 'rgba(148,163,184,0.9)',
        glowColor: '#60a5fa',
        letterSpacing: '0.14em',
        weight: 300,
      },
    },
    {
      text: 'Heart Failure',
      config: {
        fontSize: 'clamp(2.6rem, 6.8vw, 5.8rem)',
        gradient: 'linear-gradient(135deg, #fb7185, #f43f5e, #dc2626, #fb7185)',
        glowColor: '#f43f5e',
        letterSpacing: '-0.02em',
        chromatic: true,
      },
    },
    {
      text: 'Survival Prediction',
      config: {
        fontSize: 'clamp(1.9rem, 5vw, 4.4rem)',
        gradient: 'linear-gradient(135deg, #34d399, #06b6d4, #3b82f6, #34d399)',
        glowColor: '#34d399',
        letterSpacing: '-0.015em',
      },
    },
  ];

  return (
    <section
      ref={containerRef}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
      onClick={handleClick}
      style={{
        position: 'relative',
        minHeight: '100vh',
        display: 'flex',
        alignItems: 'center',
        justifyContent: 'center',
        overflow: 'hidden',
        cursor: 'crosshair',
        background: 'radial-gradient(ellipse at 50% 30%, rgba(30,10,60,0.9) 0%, #030712 60%)',
      }}
    >
      {/* Animated neural network */}
      <NeuralBackground />

      {/* Deep ambient orbs */}
      <motion.div
        animate={{ scale: [1, 1.15, 1], opacity: [0.5, 0.8, 0.5] }}
        transition={{ duration: 8, repeat: Infinity, ease: 'easeInOut' }}
        style={{
          position: 'absolute', top: '5%', left: '0%',
          width: 700, height: 700, borderRadius: '50%',
          background: 'radial-gradient(circle, rgba(139,92,246,0.18), transparent 70%)',
          filter: 'blur(80px)', pointerEvents: 'none', zIndex: 1,
        }}
      />
      <motion.div
        animate={{ scale: [1, 1.2, 1], opacity: [0.4, 0.7, 0.4] }}
        transition={{ duration: 10, repeat: Infinity, ease: 'easeInOut', delay: 2 }}
        style={{
          position: 'absolute', bottom: '0%', right: '0%',
          width: 600, height: 600, borderRadius: '50%',
          background: 'radial-gradient(circle, rgba(236,72,153,0.15), transparent 70%)',
          filter: 'blur(80px)', pointerEvents: 'none', zIndex: 1,
        }}
      />
      <motion.div
        animate={{ scale: [1, 1.1, 1], opacity: [0.3, 0.5, 0.3] }}
        transition={{ duration: 12, repeat: Infinity, ease: 'easeInOut', delay: 4 }}
        style={{
          position: 'absolute', top: '40%', left: '30%',
          width: 500, height: 500, borderRadius: '50%',
          background: 'radial-gradient(circle, rgba(45,212,191,0.08), transparent 70%)',
          filter: 'blur(100px)', pointerEvents: 'none', zIndex: 1,
        }}
      />

      {/* Transparent beating heart */}
      <HeartBg beating={beating} />

      {/* Grid overlay */}
      <div style={{
        position: 'absolute', inset: 0, zIndex: 1, pointerEvents: 'none',
        backgroundImage: `
          linear-gradient(rgba(139,92,246,0.04) 1px, transparent 1px),
          linear-gradient(90deg, rgba(139,92,246,0.04) 1px, transparent 1px)
        `,
        backgroundSize: '60px 60px',
      }} />

      {/* Floating ring decorations */}
      {[0, 1, 2].map(i => (
        <motion.div
          key={i}
          animate={{ rotate: i % 2 === 0 ? 360 : -360, scale: [1, 1.05, 1] }}
          transition={{ duration: 20 + i * 8, repeat: Infinity, ease: 'linear' }}
          style={{
            position: 'absolute',
            top: `${30 + i * 15}%`, left: `${10 + i * 30}%`,
            width: 80 + i * 40, height: 80 + i * 40,
            borderRadius: '50%',
            border: `1px solid rgba(${['139,92,246', '236,72,153', '45,212,191'][i]},0.15)`,
            pointerEvents: 'none', zIndex: 2,
          }}
        />
      ))}

      {/* Click hint */}
      <AnimatePresence>
        {!beating && (
          <motion.div
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: [0.5, 1, 0.5], y: [0, -6, 0] }}
            exit={{ opacity: 0 }}
            transition={{ duration: 2.5, repeat: Infinity, ease: 'easeInOut' }}
            style={{
              position: 'absolute', bottom: '12%', left: '50%',
              transform: 'translateX(-50%)',
              zIndex: 10, pointerEvents: 'none',
              display: 'flex', alignItems: 'center', gap: 10,
              padding: '8px 22px', borderRadius: 999,
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.08)',
              backdropFilter: 'blur(10px)',
            }}
          >
            <motion.div
              animate={{ scale: [1, 1.6, 1], opacity: [1, 0.4, 1] }}
              transition={{ duration: 1.2, repeat: Infinity }}
              style={{ width: 7, height: 7, borderRadius: '50%', background: '#f472b6' }}
            />
            <span style={{ color: '#64748b', fontSize: 12, fontWeight: 600, letterSpacing: '0.06em' }}>
              CLICK ANYWHERE FOR HEARTBEAT
            </span>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ── Main 3D Title ── */}
      <div style={{ position: 'relative', zIndex: 10, width: '100%', textAlign: 'center', padding: '0 24px' }}>
        <motion.div style={{ perspective: 1200 }}>
          <motion.div
            style={{
              rotateX: rotX,
              rotateY: rotY,
              transformStyle: 'preserve-3d',
            }}
          >
            <motion.h1
              style={{
                lineHeight: 1.05,
                margin: '0 auto',
                maxWidth: 1100,
                transformStyle: 'preserve-3d',
                position: 'relative',
                textAlign: 'center',
                padding: '0 16px',
              }}
            >
              {titleLines.map((line, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, y: 30 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.7, delay: 0.1 + i * 0.15, ease: [0.22, 1, 0.36, 1] }}
                >
                  <TitleLine
                    text={line.text}
                    config={line.config}
                    beating={beating}
                  />
                </motion.div>
              ))}
            </motion.h1>

            {/* 3D depth ghost echo */}
            <motion.div
              style={{
                position: 'absolute', inset: 0,
                display: 'flex', flexDirection: 'column',
                alignItems: 'center', justifyContent: 'center',
                pointerEvents: 'none',
                transform: 'translateZ(-120px) translateY(10px)',
              }}
            >
              {['Hybrid Optimised', 'Ensemble Learning', 'Framework For', 'Heart Failure', 'Survival Prediction'].map((t, i) => (
                <div
                  key={i}
                  style={{
                    fontSize: i === 1 || i === 3 ? 'clamp(2.8rem, 7vw, 6rem)' : 'clamp(2rem, 5vw, 4.2rem)',
                    fontWeight: 900,
                    color: 'rgba(139,92,246,0.05)',
                    filter: 'blur(14px)',
                    lineHeight: 1.08,
                    whiteSpace: 'nowrap',
                  }}
                >
                  {t}
                </div>
              ))}
            </motion.div>
          </motion.div>
        </motion.div>

        {/* "Start" action — subtle pill at bottom */}
        <motion.button
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 1.4, duration: 0.8 }}
          onClick={e => { e.stopPropagation(); onStart && onStart(); }}
          whileHover={{ scale: 1.05, boxShadow: '0 0 40px rgba(139,92,246,0.6)' }}
          whileTap={{ scale: 0.97 }}
          style={{
            marginTop: 56,
            padding: '14px 44px',
            borderRadius: 999,
            background: 'linear-gradient(135deg, #8b5cf6, #ec4899)',
            border: 'none',
            color: 'white',
            fontSize: 15,
            fontWeight: 800,
            letterSpacing: '0.08em',
            cursor: 'pointer',
            boxShadow: '0 0 30px rgba(139,92,246,0.4), 0 4px 20px rgba(0,0,0,0.4)',
            display: 'inline-flex',
            alignItems: 'center',
            gap: 10,
            textTransform: 'uppercase',
            zIndex: 20,
            position: 'relative',
          }}
        >
          <motion.span
            animate={{ opacity: [1, 0.5, 1] }}
            transition={{ duration: 1.4, repeat: Infinity }}
            style={{ width: 8, height: 8, borderRadius: '50%', background: 'white', display: 'inline-block' }}
          />
          Enter CDSS Platform
        </motion.button>
      </div>

      {/* Live ECG at bottom */}
      <ECGLine triggered={ecgTriggered} />

      {/* Advanced click effects */}
      <ClickEffect effects={effects} />
    </section>
  );
}
