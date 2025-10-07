import React, { useState } from "react";
import { useNavigate } from "react-router-dom";
import { useGoogleLogin } from "@react-oauth/google";
import axios from "axios";
import "../../pages.css"; // Ensure this path is correct

// Make sure to accept the props from App.jsx
const SignupPage = ({ users, setUsers }) => {
  const navigate = useNavigate();

  // --- FIXED: Added missing state and handlers ---
  const [formData, setFormData] = useState({
    name: "",
    email: "",
    password: "",
    confirmPassword: "",
  });
  const [error, setError] = useState("");

  const handleChange = (e) => {
    setFormData({ ...formData, [e.target.name]: e.target.value });
  };
  // --- END FIX ---

  // --- FIXED: Using the single, correct version of this function ---
// src/pages/SignupPage.jsx

const handleManualSignup = async (e) => {
  e.preventDefault();
  if (formData.password !== formData.confirmPassword) {
    setError("Passwords do not match!");
    return;
  }
  
  try {
    // Ensure the URL is exactly this:
    const response = await axios.post('http://localhost:5001/api/register', {
      name: formData.name,
      email: formData.email,
      password: formData.password
    });
    
    alert(response.data.message);
    navigate("/login");

  } catch (error) {
    // This error is likely what's happening now
    console.error("API call failed:", error); 
    setError('Could not connect to the server. Please try again later.');
  }
};

  // --- Logic for Google Sign-Up ---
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

  return (
    <div className="signup-container">
      <div className="auth-orb orb1"></div>
      <div className="auth-orb orb2"></div>
      <div className="signup-card">
        <h1 className="logo">SmartDocQ</h1>
        <p className="subtitle">Create your account</p>

        <form onSubmit={handleManualSignup}>
          <div className="input-group">
            <label>Full Name</label>
            <input type="text" name="name" placeholder="Enter your full name" value={formData.name} onChange={handleChange} required />
          </div>
          <div className="input-group">
            <label>Email</label>
            <input type="email" name="email" placeholder="Enter your email" value={formData.email} onChange={handleChange} required />
          </div>
          <div className="input-group">
            <label>Password</label>
            <input type="password" name="password" placeholder="Create a password" value={formData.password} onChange={handleChange} required />
          </div>
          <div className="input-group">
            <label>Confirm Password</label>
            <input type="password" name="confirmPassword" placeholder="Re-enter your password" value={formData.confirmPassword} onChange={handleChange} required />
          </div>
          {error && <p className="error">{error}</p>}
          <button type="submit" className="signup-btn">Sign Up</button>
        </form>

        <div style={{ textAlign: "center", margin: "20px 0", color: "#888" }}>OR</div>

        <button onClick={() => handleGoogleSignup()} className="google-signin-btn">
          <img src="https://developers.google.com/identity/images/g-logo.png" alt="Google logo" />
          Sign Up with Google
        </button>

        <div className="extra-links">
          <p>Already have an account?{" "}
            <span className="link" onClick={() => navigate("/login")}>Login</span>
          </p>
        </div>
      </div>
    </div>
  );
};

export default SignupPage;