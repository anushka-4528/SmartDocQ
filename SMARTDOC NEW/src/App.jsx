// src/App.jsx
import React, { useEffect, useState } from "react";
import { Routes, Route, useLocation, Navigate } from "react-router-dom";

import WelcomePage from "./pages/WelcomePage";
import LoginPage from "./pages/LoginPage";
import SignupPage from "./pages/SignupPage";
import UploadPage from "./pages/UploadPage";
import DocumentsListPage from "./pages/DocumentsListPage";
import DocumentQAPage from "./pages/DocumentQAPage";
import AppHeader from "./components/AppHeader";

import { useAuth } from "./context/AuthContext";

const RequireAuth = ({ children }) => {
  const { isAuthenticated } = useAuth();
  const location = useLocation();
  if (!isAuthenticated) {
    return <Navigate to="/login" replace state={{ from: location }} />;
  }
  return children;
};

function App() {
  const [users, setUsers] = useState(() => {
    const savedUsers = localStorage.getItem("app_users");
    return savedUsers
      ? JSON.parse(savedUsers)
      : [{ email: "demo@smartdocq.com", password: "123456", name: "Demo User" }];
  });

  useEffect(() => {
    localStorage.setItem("app_users", JSON.stringify(users));
  }, [users]);

  const location = useLocation();
  const hideHeader =
    location.pathname === "/" ||
    location.pathname === "/login" ||
    location.pathname === "/signup" ||
    location.pathname.startsWith("/qa") ||
    location.pathname.startsWith("/upload");

  return (
    <>
      {!hideHeader && <AppHeader />}
      <Routes>
        <Route path="/" element={<WelcomePage />} />
        <Route path="/login" element={<LoginPage users={users} />} />
        <Route path="/signup" element={<SignupPage users={users} setUsers={setUsers} />} />

        <Route
          path="/upload"
          element={
            <RequireAuth>
              <UploadPage />
            </RequireAuth>
          }
        />
        <Route
          path="/documents"
          element={
            <RequireAuth>
              <DocumentsListPage />
            </RequireAuth>
          }
        />
        <Route
          path="/qa/:docId"
          element={
            <RequireAuth>
              <DocumentQAPage />
            </RequireAuth>
          }
        />
      </Routes>
    </>
  );
}

export default App;
