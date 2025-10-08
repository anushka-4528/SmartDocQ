// src/pages/UploadPage.jsx
import React, { useState, useRef, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import axios from "axios";
import { FiUpload, FiFileText, FiFile, FiFilePlus, FiImage, FiLink, FiEdit3, FiChevronDown } from "react-icons/fi";

const API_BASE = "http://localhost:5001";

const UploadPage = () => {
  const navigate = useNavigate();
  const [fileName, setFileName] = useState("Choose a file...");
  const [menuOpen, setMenuOpen] = useState(false);

  // hidden file inputs
  const pdfInputRef = useRef(null);
  const wordInputRef = useRef(null);
  const textInputRef = useRef(null);
  const imageInputRef = useRef(null);

  useEffect(() => {
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { document.body.style.overflow = prev || ""; };
  }, []);

  const tokenGuard = () => {
    const token = localStorage.getItem("jwt_token");
    if (!token) {
      alert("You must be logged in to upload documents.");
      navigate("/login");
      return null;
    }
    return token;
  };

  /** Upload file (pdf/docx/txt/image) */
  const handleFileUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    setFileName(file.name);
    const token = tokenGuard();
    if (!token) return;

    try {
      const form = new FormData();
      form.append("file", file);

      const res = await axios.post(`${API_BASE}/api/documents`, form, {
        headers: {
          Authorization: `Bearer ${token}`,
          "Content-Type": "multipart/form-data",
        },
      });

      const { doc_id } = res.data || {};
      if (!doc_id) {
        alert("Upload succeeded but server did not return document id.");
        return;
      }
      navigate(`/qa/${doc_id}`);
    } catch (err) {
      console.error("File upload failed:", err);
      if (err.response?.status === 401) {
        alert("Authentication error. Please log in again.");
        navigate("/login");
        return;
      }
      alert("Upload failed: " + (err.response?.data?.message || err.message));
    } finally {
      // reset the input so re-uploading the same file triggers onChange
      event.target.value = "";
    }
  };

  /** Import a web page by URL (JSON to same endpoint) */
  const handleImportUrl = async () => {
    const token = tokenGuard();
    if (!token) return;

    const url = window.prompt("Paste the web page URL to import:");
    if (!url) return;

    try {
      const res = await axios.post(
        `${API_BASE}/api/documents`,
        { url },
        {
          headers: {
            Authorization: `Bearer ${token}`,
            "Content-Type": "application/json",
          },
        }
      );
      const { doc_id } = res.data || {};
      if (!doc_id) {
        alert("Import succeeded but no document id returned.");
        return;
      }
      navigate(`/qa/${doc_id}`);
    } catch (err) {
      console.error("URL import failed:", err);
      alert("URL import failed: " + (err.response?.data?.error || err.message));
    }
  };

  /** Create a note (JSON to same endpoint) */
  const handleCreateNote = async () => {
    const token = tokenGuard();
    if (!token) return;

    const note = window.prompt("Type (or paste) your note text:");
    if (!note) return;

    try {
      const res = await axios.post(
        `${API_BASE}/api/documents`,
        { note },
        {
          headers: {
            Authorization: `Bearer ${token}`,
            "Content-Type": "application/json",
          },
        }
      );
      const { doc_id } = res.data || {};
      if (!doc_id) {
        alert("Save succeeded but no document id returned.");
        return;
      }
      navigate(`/qa/${doc_id}`);
    } catch (err) {
      console.error("Note save failed:", err);
      alert("Note save failed: " + (err.response?.data?.error || err.message));
    }
  };

  return (
    <div className="hero" style={{ maxWidth: "980px", margin: "0 auto", position: "relative", paddingTop: 72 }}>
      {/* Top bar */}
      <div style={{ position: "fixed", top: 12, left: 12, right: 12, display: "flex", justifyContent: "space-between", alignItems: "center", zIndex: 9999 }}>
        <div style={{ fontWeight: 800, fontSize: 18, color: "#fff", letterSpacing: 0.4 }}>SmartDocQ</div>
        <button
          onClick={() => { localStorage.clear(); navigate("/login"); }}
          style={{ display: "inline-flex", alignItems: "center", gap: 8, padding: "10px 18px", borderRadius: 14, border: "1px solid rgba(255,255,255,0.12)", background: "rgba(255, 255, 255, 0.18)", color: "#fff", cursor: "pointer", boxShadow: "inset 0 1px 0 rgba(255,255,255,0.02)" }}
        >
          Logout
        </button>
      </div>

      <div className="auth-orb orb1"></div>
      <div className="auth-orb orb2"></div>
      <h1 style={{ marginBottom: "10px" }}>SmartDocQ with GenAI</h1>
      <p style={{ opacity: 0.9 }}>
        Upload your documents and ask questions powered by AI. Visualize and extract insights instantly.
      </p>

      {/* Upload + actions */}
      <div className="button-row">
        <div className="upload-dropdown" style={{ marginTop: 12 }}>
          <button className="upload-btn" onClick={() => setMenuOpen(!menuOpen)}>
            <FiUpload size={18} /> Upload / Import <FiChevronDown size={16} />
          </button>

          <div className={`upload-menu ${menuOpen ? "show" : ""}`}>
            <div className="upload-item" onClick={() => pdfInputRef.current.click()}>
              <FiFile size={16} /> Upload PDF
            </div>
            <div className="upload-item" onClick={() => wordInputRef.current.click()}>
              <FiFileText size={16} /> Upload Word (.docx)
            </div>
            <div className="upload-item" onClick={() => textInputRef.current.click()}>
              <FiFilePlus size={16} /> Upload Text (.txt)
            </div>
            <div className="upload-item" onClick={() => imageInputRef.current.click()}>
              <FiImage size={16} /> Upload Image (OCR)
            </div>
            <div className="upload-item" onClick={handleImportUrl}>
              <FiLink size={16} /> Import Web Page (URL)
            </div>
            <div className="upload-item" onClick={handleCreateNote}>
              <FiEdit3 size={16} /> Create Note
            </div>
          </div>
        </div>

        <button className="hero-button" onClick={() => navigate("/documents")}>📂 View All Documents</button>
      </div>

      {/* Hidden inputs */}
      <input type="file" ref={pdfInputRef} style={{ display: "none" }} accept=".pdf" onChange={handleFileUpload} />
      <input type="file" ref={wordInputRef} style={{ display: "none" }} accept=".docx" onChange={handleFileUpload} />
      <input type="file" ref={textInputRef} style={{ display: "none" }} accept=".txt" onChange={handleFileUpload} />
      <input type="file" ref={imageInputRef} style={{ display: "none" }} accept=".png,.jpg,.jpeg,.tiff,.bmp,.webp" onChange={handleFileUpload} />

      {/* Styles */}
      <style>{`
        .upload-dropdown { position: relative; display: inline-block; margin-top: 20px; }
        .upload-btn {
          background: linear-gradient(135deg, #b60bea, #1d4ed8);
          color: white; font-size: 1rem; font-weight: 600;
          padding: 12px 20px; border: none; border-radius: 30px;
          cursor: pointer; display: flex; align-items: center; gap: 15px;
          box-shadow: 0 4px 14px rgba(0,0,0,0.1); transition: all 0.25s ease-in-out; padding: 15px;
        }
        .upload-btn:hover { background: linear-gradient(135deg, #c40ebe, #1d4ed8); transform: translateY(-2px); box-shadow: 0 6px 20px rgba(0,0,0,0.15); }
        .upload-menu { display: none; position: absolute; top: 110%; left: 0; width: 260px; background: #fff; border-radius: 12px; box-shadow: 0 12px 30px rgba(0,0,0,0.12); padding: 8px 0; z-index: 1000; }
        .upload-menu.show { display: block; animation: dropdownFade 0.25s ease; }
        @keyframes dropdownFade { from { opacity: 0; transform: translateY(-10px); } to { opacity: 1; transform: translateY(0); } }
        .upload-item { padding: 12px 18px; display: flex; align-items: center; gap: 10px; cursor: pointer; font-size: 0.95rem; font-weight: 500; color: #374151; transition: background 0.2s, transform 0.1s; }
        .upload-item:hover { background: #f9fafb; color: #111827; transform: translateX(2px); }
      `}</style>
    </div>
  );
};

export default UploadPage;
