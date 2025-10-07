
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
    <div className="login-container">
      <div className="auth-orb orb1"></div>
      <div className="auth-orb orb2"></div>
      <div className="login-card">
        <h1 className="logo">SmartDocQ</h1>
        <p className="subtitle">Sign in to continue</p>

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
  );
};

export default LoginPage;