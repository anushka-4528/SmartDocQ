
// src/App.jsx

import React, { useState, useEffect } from 'react'; // 1. Import useEffect
import { BrowserRouter, Routes, Route, useLocation } from 'react-router-dom';

// ... import all your page components
import WelcomePage from './pages/WelcomePage';
import LoginPage from './pages/LoginPage';
import SignupPage from './pages/SignupPage';
import UploadPage from './pages/UploadPage';
import DocumentsListPage from './pages/DocumentsListPage';
import DocumentQAPage from './pages/DocumentQAPage';
import AppHeader from './components/AppHeader';

function App() {
  // 2. Initialize state from localStorage or use a default
  const [users, setUsers] = useState(() => {
    const savedUsers = localStorage.getItem('app_users');
    return savedUsers ? JSON.parse(savedUsers) : [
      { email: 'demo@smartdocq.com', password: '123456', name: 'Demo User' }
    ];
  });

  // 3. Use useEffect to save users to localStorage whenever the list changes
  useEffect(() => {
    localStorage.setItem('app_users', JSON.stringify(users));
  }, [users]);

  const AppLayout = () => {
  const location = useLocation();
  // Hide header on public/auth pages, the Document Q&A route, and the Upload page
  const hideHeader = location.pathname === '/' || location.pathname === '/login' || location.pathname === '/signup' || location.pathname.startsWith('/qa') || location.pathname.startsWith('/upload');
    return (
      <>
        {!hideHeader && <AppHeader />}
        <Routes>
          <Route path="/" element={<WelcomePage />} />
          <Route path="/login" element={<LoginPage users={users} />} />
          <Route path="/signup" element={<SignupPage users={users} setUsers={setUsers} />} />
          <Route path="/upload" element={<UploadPage />} />
          <Route path="/documents" element={<DocumentsListPage />} />
          <Route path="/qa/:docId" element={<DocumentQAPage />} />
        </Routes>
      </>
    );
  };

  return (
    <BrowserRouter>
      <AppLayout />
    </BrowserRouter>
  );
}

export default App;