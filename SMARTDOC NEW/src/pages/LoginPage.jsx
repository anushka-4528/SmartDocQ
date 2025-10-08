// src/pages/LoginPage.jsx
import React, { useState } from "react";
import { useNavigate, Link } from "react-router-dom";
import { GoogleLogin } from "@react-oauth/google";
import axios from "axios";
import { useAuth } from "../context/AuthContext";
import "../../pages.css";

const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:5001";

const LoginPage = () => {
  const navigate = useNavigate();
  const { login } = useAuth();

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");

  const handleManualLogin = async (e) => {
    e.preventDefault();
    try {
      const res = await axios.post(`${API_BASE}/api/login`, { email, password });
      const token = res.data?.token;
      if (!token) throw new Error("No token returned");
      login(token);            // <— use context so axios headers + refresh timer are set
      navigate("/upload");
    } catch (err) {
      setError(err.response?.data?.message || "Login failed. Please try again.");
    }
  };

  const handleGoogleSuccess = async (credentialResponse) => {
    try {
      const res = await axios.post(`${API_BASE}/api/google-login`, {
        credential: credentialResponse.credential,
      });
      const token = res.data?.token;
      if (!token) throw new Error("No token returned");
      login(token);
      navigate("/upload");
    } catch {
      setError("Google login failed. Please try again.");
    }
  };

  return (
    <div className="login-split">
      <div className="login-left">
        <div className="grok-bg"></div>
        <div className="grok-sweep"></div>
        <div className="grok-title" style={{fontSize:'clamp(36px,9vw,120px)', left:'44%', top:'52%', color:'rgba(226,232,240,0.05)'}}>SmartDocQ</div>
      </div>
      <div className="login-right">
        <div className="auth-orb orb1"></div>
        <div className="auth-orb orb2"></div>

        <div className="login-card">
          <h1 className="logo">SmartDocQ</h1>
          <p className="subtitle">Sign in to continue</p>

          <form onSubmit={handleManualLogin}>
            <div className="input-group">
              <label htmlFor="email">Email</label>
              <input id="email" type="email" value={email}
                     onChange={(e) => setEmail(e.target.value)} required />
            </div>
            <div className="input-group">
              <label htmlFor="password">Password</label>
              <input id="password" type="password" value={password}
                     onChange={(e) => setPassword(e.target.value)} required />
            </div>
            {error && <p className="error">{error}</p>}
            <button type="submit" className="login-btn">Login</button>
          </form>

          <div style={{ textAlign: "center", margin: "20px 0", color: "#888" }}>OR</div>

          <div className="google-login-button-container">
            <GoogleLogin onSuccess={handleGoogleSuccess}
                         onError={() => setError("Google login failed. Please try again.")} />
          </div>

          <div className="extra-links">
            <a href="#">Forgot Password?</a>
            <Link to="/signup">Create an Account</Link>
          </div>
        </div>
      </div>
    </div>
  );
};

export default LoginPage;
