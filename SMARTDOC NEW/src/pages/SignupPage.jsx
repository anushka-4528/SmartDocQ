import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useGoogleLogin } from "@react-oauth/google";
import axios from "axios";
import "../../pages.css"; // Ensure this path is correct

// --- Signup Page Component ---
const SignupPage = ({ users, setUsers }) => {
  const navigate = useNavigate();

  // --- State ---
  const [formData, setFormData] = useState({
    name: "",
    email: "",
    password: "",
    confirmPassword: "",
  });
  const [error, setError] = useState("");

  // --- Handlers ---
  const handleChange = (e) => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
  };

  // --- Google Sign-Up Logic ---
  const handleGoogleSignup = useGoogleLogin({
    onSuccess: async (tokenResponse) => {
      try {
        const userInfo = await axios.get(
          "https://www.googleapis.com/oauth2/v3/userinfo",
          { headers: { Authorization: `Bearer ${tokenResponse.access_token}` } }
        );

        console.log("Google User Info:", userInfo.data);
        alert(`Account created for ${userInfo.data.name}!`);
        navigate("/upload");
      } catch (error) {
        console.error("Failed to fetch user info from Google:", error);
      }
    },
    onError: () => {
      console.error("Google Sign-up Failed");
    },
  });

  // --- Manual Signup ---
  const handleManualSignup = async (e) => {
    e.preventDefault();
    if (formData.password !== formData.confirmPassword) {
      setError("Passwords do not match!");
      return;
    }

    try {
      const response = await axios.post("http://localhost:5001/api/register", {
        name: formData.name,
        email: formData.email,
        password: formData.password,
      });

      alert(response.data.message);
      navigate("/login");
    } catch (error) {
      console.error("API call failed:", error);
      setError("Could not connect to the server. Please try again later.");
    }
  };

  return (
    <div className="login-split">
      {/* -------- Left visual panel -------- */}
      <div className="login-left">
        <div className="grok-bg"></div>
        <div className="grok-sweep"></div>
        <div
          className="grok-title"
          style={{
            fontSize: "clamp(36px,9vw,120px)",
            left: "44%",
            top: "52%",
            color: "rgba(226,232,240,0.05)",
          }}
        >
          SmartDocQ
        </div>

        <svg
          className="welcome-bot"
          viewBox="0 0 256 256"
          xmlns="http://www.w3.org/2000/svg"
          role="img"
          aria-label="AI bot with document"
        >
          <defs>
            <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">
              <stop offset="0%" stopColor="#60a5fa" />
              <stop offset="100%" stopColor="#22d3ee" />
            </linearGradient>
          </defs>
          <circle cx="128" cy="92" r="44" fill="#bcd7ff" />
          <rect x="84" y="72" width="88" height="40" rx="20" fill="#0b1220" />
          <circle cx="108" cy="92" r="6" fill="#60a5fa" />
          <circle cx="148" cy="92" r="6" fill="#60a5fa" />
          <rect x="78" y="72" width="8" height="20" rx="4" fill="#7dd3fc" />
          <rect x="170" y="72" width="8" height="20" rx="4" fill="#7dd3fc" />
          <rect x="96" y="130" width="64" height="42" rx="12" fill="#bcd7ff" />
          <path
            d="M116 172h24c10 0 18 8 18 18v6H98v-6c0-10 8-18 18-18z"
            fill="#bcd7ff"
          />
          <rect x="112" y="140" width="32" height="22" rx="10" fill="url(#g1)" />
          <g transform="translate(160,132)">
            <rect
              x="0"
              y="0"
              width="58"
              height="72"
              rx="8"
              fill="#0f172a"
              stroke="#334155"
              strokeWidth="2"
            />
            <path d="M42 0v18a8 8 0 0 0 8 8h8" fill="#0f172a" />
            <path
              d="M10 22h30M10 34h30M10 46h22"
              stroke="#94a3b8"
              strokeWidth="4"
              strokeLinecap="round"
            />
            <path d="M42 0l16 16" stroke="#334155" strokeWidth="2" />
          </g>
          <ellipse
            cx="128"
            cy="216"
            rx="68"
            ry="10"
            fill="rgba(0,0,0,0.35)"
          />
        </svg>
      </div>

      {/* -------- Right signup form -------- */}
      <div className="login-right">
        <div className="auth-orb orb1"></div>
        <div className="auth-orb orb2"></div>

      <div className="signup-card">
        <h1 className="logo">SmartDocQ</h1>
        <p className="subtitle">Create your account</p>

        <form onSubmit={handleManualSignup}>
          <div className="input-group">
            <label>Full Name</label>
              <input
                type="text"
                name="name"
                placeholder="Enter your full name"
                value={formData.name}
                onChange={handleChange}
                required
              />
          </div>

          <div className="input-group">
            <label>Email</label>
              <input
                type="email"
                name="email"
                placeholder="Enter your email"
                value={formData.email}
                onChange={handleChange}
                required
              />
          </div>

          <div className="input-group">
            <label>Password</label>
              <input
                type="password"
                name="password"
                placeholder="Create a password"
                value={formData.password}
                onChange={handleChange}
                required
              />
          </div>

          <div className="input-group">
            <label>Confirm Password</label>
              <input
                type="password"
                name="confirmPassword"
                placeholder="Re-enter your password"
                value={formData.confirmPassword}
                onChange={handleChange}
                required
              />
          </div>

          {error && <p className="error">{error}</p>}

            <button type="submit" className="signup-btn">
              Sign Up
            </button>
        </form>

          <div
            style={{
              textAlign: "center",
              margin: "20px 0",
              color: "#888",
            }}
          >
            OR
          </div>

          <button
            onClick={() => handleGoogleSignup()}
            className="google-signin-btn"
          >
            <img
              src="https://developers.google.com/identity/images/g-logo.png"
              alt="Google logo"
            />
          Sign Up with Google
        </button>

        <div className="extra-links">
            <p>
              Already have an account?{" "}
              <span className="link" onClick={() => navigate("/login")}>
                Login
              </span>
          </p>
        </div>
        </div> {/* closes signup-card */}
      </div>   {/* closes login-right */}
    </div>
  );
};

export default SignupPage;
