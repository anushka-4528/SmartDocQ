
// import React, { useState } from "react";
// import { useNavigate, Link } from "react-router-dom";
// import { useGoogleLogin } from "@react-oauth/google";
// import axios from "axios";
// import "../../pages.css"; // Ensure this path is correct

// // The component now accepts the 'users' array as a prop
// const LoginPage = ({ users }) => {
//   const navigate = useNavigate();

//   // --- State for the manual login form ---
//   const [email, setEmail] = useState("");
//   const [password, setPassword] = useState("");
//   const [error, setError] = useState("");

//   // --- Handler for the manual login form ---
//   const handleManualLogin = (e) => {
//     e.preventDefault();
    
//     // Find the user in the array passed down from App.jsx
//     const foundUser = users.find((user) => user.email === email);

//     // Check if the user exists and the password is correct
//     if (foundUser && foundUser.password === password) {
//       alert(`Welcome back, ${foundUser.name || "user"}!`);
//       navigate("/upload"); // Redirect on successful login
//     } else {
//       setError("Invalid email or password. Please try again.");
//     }
//   };

//   // --- Logic for Google Sign-In ---
//   const handleGoogleLogin = useGoogleLogin({
//     onSuccess: async (tokenResponse) => {
//       try {
//         const userInfo = await axios.get(
//           "https://www.googleapis.com/oauth2/v3/userinfo",
//           { headers: { Authorization: `Bearer ${tokenResponse.access_token}` } }
//         );
//         console.log("Google User Info:", userInfo.data);
//         alert(`Welcome back, ${userInfo.data.name}!`);
//         navigate("/upload");
//       } catch (error) {
//         console.error("Failed to fetch user info from Google:", error);
//       }
//     },
//     onError: () => {
//       console.error("Google Login Failed");
//     },
//   });

//   return (
//     <div className="login-container">
//       <div className="login-card">
//         <h1 className="logo">SmartDocQ</h1>
//         <p className="subtitle">Sign in to continue</p>

//         {/* Manual Login Form */}
//         <form onSubmit={handleManualLogin}>
//           <div className="input-group">
//             <label>Email</label>
//             <input type="email" placeholder="Enter your email" value={email} onChange={(e) => setEmail(e.target.value)} required />
//           </div>
//           <div className="input-group">
//             <label>Password</label>
//             <input type="password" placeholder="Enter your password" value={password} onChange={(e) => setPassword(e.target.value)} required />
//           </div>
//           {error && <p className="error">{error}</p>}
//           <button type="submit" className="login-btn">Login</button>
//         </form>

//         <div style={{ textAlign: "center", margin: "20px 0", color: "#888" }}>OR</div>

//         {/* Custom Google Sign-In Button */}
//         <button onClick={() => handleGoogleLogin()} className="google-signin-btn">
//           <img src="https://developers.google.com/identity/images/g-logo.png" alt="Google logo" />
//           Sign in with Google
//         </button>

//         <div className="extra-links">
//           <a href="#">Forgot Password?</a>
//           <Link to="/signup">Create an Account</Link>
//         </div>
//       </div>
//     </div>
//   );
// };

// export default LoginPage;

import React, { useState } from "react";
import { useNavigate, Link } from "react-router-dom";
import { GoogleLogin } from "@react-oauth/google";
import axios from "axios";
import "../../pages.css";
import botImg from "./logo.jpg";

const LoginPage = () => {
  const navigate = useNavigate();

  // State for the manual login form
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");

  // Handler for the manual login form
  const handleManualLogin = async (e) => {
    e.preventDefault();
    try {
      // Call the backend's login endpoint
      const response = await axios.post('http://localhost:5001/api/login', {
        email: email,
        password: password
      });
      
      // Save the returned token to localStorage to manage the session
      localStorage.setItem('jwt_token', response.data.token);
      
      alert('Login successful!');
      navigate("/upload");

    } catch (err) {
      setError(err.response?.data?.message || 'Login failed. Please try again.');
    }
  };

  // Handler for a successful Google Sign-In
  const handleGoogleSuccess = async (credentialResponse) => {
    try {
      // Send Google's token to your new backend endpoint
      const response = await axios.post('http://localhost:5001/api/google-login', {
        credential: credentialResponse.credential
      });
      
      // Save your app's JWT and navigate
      localStorage.setItem('jwt_token', response.data.token);
      alert('Google login successful!');
      navigate("/upload");

    } catch (err) {
      setError('Google login failed. Please try again.');
    }
  };

  return (
    <div className="login-split">
      <div className="login-left">
        <div className="grok-bg"></div>
        <div className="grok-sweep"></div>
        <div className="grok-title" style={{fontSize:'clamp(36px,9vw,120px)', left:'44%', top:'52%', color:'rgba(226,232,240,0.05)'}}>SmartDocQ</div>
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
      <div className="login-right">
        <div className="auth-orb orb1"></div>
        <div className="auth-orb orb2"></div>
      <div className="login-card">
        <h1 className="logo">SmartDocQ</h1>
        <p className="subtitle">Login in to continue</p>

        {/* Manual Login Form */}
        <form onSubmit={handleManualLogin}>
          <div className="input-group">
            <label htmlFor="email">Email</label>
            <input
              id="email"
              type="email"
              placeholder="Enter your email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
          </div>
          <div className="input-group">
            <label htmlFor="password">Password</label>
            <input
              id="password"
              type="password"
              placeholder="Enter your password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </div>
          {error && <p className="error">{error}</p>}
          <button type="submit" className="login-btn">Login</button>
        </form>

        <div style={{ textAlign: "center", margin: "20px 0", color: "#888" }}>OR</div>

        {/* Google Sign-In Button */}
        <div className="google-login-button-container">
          <GoogleLogin
            onSuccess={handleGoogleSuccess}
            onError={() => {
              setError('Google login failed. Please try again.');
            }}
          />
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