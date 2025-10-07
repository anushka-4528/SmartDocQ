
import React from "react";
import { useNavigate } from "react-router-dom";
import { FiLogIn, FiUserPlus } from "react-icons/fi";

const WelcomePage = () => {
  const navigate = useNavigate();

  return (
    <div className="welcome-hero">
      <div className="welcome-orb orb1"></div>
      <div className="welcome-orb orb2"></div>
      <div className="welcome-nav">
        <div className="welcome-brand" onClick={() => navigate('/')}>SmartDocQ</div>
        <div className="welcome-actions">
          <button className="pill-right" onClick={() => navigate('/login')}><FiLogIn size={16} />&nbsp;Login</button>
        </div>
      </div>

      <div className="welcome-content">
        <div className="welcome-left">
          <div className="powered-by">POWERED BY&nbsp;<span>Gemini</span></div>
          <h1 className="welcome-h1">Transform Your <span className="grad-text">Documents</span> with AI</h1>
          <p className="welcome-sub">SmartDocQ helps you intelligently search, analyze, and extract insights from your documents — instantly and effortlessly.</p>
          <p className="welcome-sub muted">Built on Gemini AI, SmartDocQ brings secure, reliable document automation right to your fingertips.</p>
          <div className="welcome-ctas">
            <button className="cta-primary" onClick={() => navigate('/upload')}>Get Started →</button>
            <button className="cta-secondary" onClick={() => navigate('/signup')}><FiUserPlus size={16} />&nbsp;Create Account</button>
          </div>
        </div>
        <div className="welcome-right">
          {/* Inline AI chatbot + document logo */}
          <svg className="welcome-bot" viewBox="0 0 256 256" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="AI bot with document">
            <defs>
              <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stopColor="#60a5fa"/>
                <stop offset="100%" stopColor="#22d3ee"/>
              </linearGradient>
            </defs>
            {/* Bot head */}
            <circle cx="128" cy="92" r="44" fill="#bcd7ff"/>
            <rect x="84" y="72" width="88" height="40" rx="20" fill="#0b1220"/>
            {/* Eyes */}
            <circle cx="108" cy="92" r="6" fill="#60a5fa"/>
            <circle cx="148" cy="92" r="6" fill="#60a5fa"/>
            {/* Antennas */}
            <rect x="78" y="72" width="8" height="20" rx="4" fill="#7dd3fc"/>
            <rect x="170" y="72" width="8" height="20" rx="4" fill="#7dd3fc"/>
            {/* Body */}
            <rect x="96" y="130" width="64" height="42" rx="12" fill="#bcd7ff"/>
            <path d="M116 172h24c10 0 18 8 18 18v6H98v-6c0-10 8-18 18-18z" fill="#bcd7ff"/>
            {/* Chest glow */}
            <rect x="112" y="140" width="32" height="22" rx="10" fill="url(#g1)"/>
            {/* Document */}
            <g transform="translate(160,132)">
              <rect x="0" y="0" width="58" height="72" rx="8" fill="#0f172a" stroke="#334155" strokeWidth="2"/>
              <path d="M42 0v18a8 8 0 0 0 8 8h8" fill="#0f172a"/>
              <path d="M10 22h30M10 34h30M10 46h22" stroke="#94a3b8" strokeWidth="4" strokeLinecap="round"/>
              <path d="M42 0l16 16" stroke="#334155" strokeWidth="2"/>
            </g>
            {/* Shadow */}
            <ellipse cx="128" cy="216" rx="68" ry="10" fill="rgba(0,0,0,0.35)"/>
          </svg>
        </div>
      </div>
    </div>
  );
};

export default WelcomePage;
