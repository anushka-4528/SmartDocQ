import React, { useState, useRef, useEffect } from "react";
import { useNavigate } from "react-router-dom";
import axios from 'axios'; // Add this line
import { FiUpload, FiFileText, FiFile, FiFilePlus, FiChevronDown } from "react-icons/fi";
const UploadPage = () => {
  const navigate = useNavigate();
  const [fileName, setFileName] = useState("Choose a file...");
  const [menuOpen, setMenuOpen] = useState(false);

  // refs for hidden inputs
  const pdfInputRef = useRef(null);
  const wordInputRef = useRef(null);
  const textInputRef = useRef(null);

  // Disable body scroll while on this page
  useEffect(() => {
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
    return () => {
      document.body.style.overflow = previousOverflow || '';
    };
  }, []);

  // const handleFileUpload = async (event) => {
  //   const file = event.target.files[0];
  //   if (!file) return;

  //   setFileName(file.name);

  //   const fileExtension = file.name.split(".").pop().toLowerCase();
  //   let extractedText = "";

  //   if (fileExtension === "txt") {
  //     const text = await file.text();
  //     extractedText = text;
  //   } else if (fileExtension === "docx") {
  //     const mammoth = (await import("mammoth")).default;
  //     const arrayBuffer = await file.arrayBuffer();
  //     const result = await mammoth.convertToPlainText({ arrayBuffer });
  //     extractedText = result.value;
  //   } else if (fileExtension === "pdf") {
  //     const pdfjsLib = await import("pdfjs-dist/build/pdf");
  //     pdfjsLib.GlobalWorkerOptions.workerSrc = `/pdf.worker.js`;
  //     const arrayBuffer = await file.arrayBuffer();
  //     const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;

  //     for (let i = 1; i <= pdf.numPages; i++) {
  //       const page = await pdf.getPage(i);
  //       const content = await page.getTextContent();
  //       const pageText = content.items.map((item) => item.str).join(" ");
  //       extractedText += pageText + "\n";
  //     }
  //   } else {
  //     alert("Unsupported file type. Please upload a .txt, .docx, or .pdf file.");
  //     return;
  //   }

  //   // Save to localStorage
  //   const existingDocs = JSON.parse(localStorage.getItem("uploadedDocs")) || [];
  //   const newDoc = {
  //     id: Date.now().toString(),
  //     name: file.name,
  //     type: file.type,
  //     date: new Date().toISOString(),
  //     text: extractedText,
  //   };
  //   existingDocs.push(newDoc);
  //   localStorage.setItem("uploadedDocs", JSON.stringify(existingDocs));

  //   // Navigate to QA page
  //   navigate(`/qa/${newDoc.id}`, { state: { extractedText } });
  // };
// src/pages/UploadPage.jsx

// inside UploadPage component
const handleFileUpload = async (event) => {
  const file = event.target.files[0];
  if (!file) return;

  setFileName(file.name);
  const formData = new FormData();
  formData.append('file', file);

  const token = localStorage.getItem('jwt_token');

  // If there's no token, stop and redirect to login
  if (!token) {
    console.warn('No auth token found in localStorage. Redirecting to login.');
    alert('You must be logged in to upload documents.');
    navigate('/login');
    return;
  }

  try {
    const response = await axios.post('http://localhost:5001/api/documents', formData, {
      headers: {
        'Authorization': `Bearer ${token}`,
        'Content-Type': 'multipart/form-data'
      }
    });

    // ensure doc_id exists and is not undefined
    const { doc_id } = response.data || {};
    if (!doc_id) {
      console.error('Server did not return doc_id:', response.data);
      alert('Upload succeeded but server did not return document id.');
      return;
    }

    // navigate to QA page using the returned id
    navigate(`/qa/${doc_id}`);
  } catch (err) {
    console.error('File upload failed:', err);
    if (err.response?.status === 401) {
      // Auth error — redirect to login
      alert('Authentication error. Please log in again.');
      navigate('/login');
      return;
    }
    alert('Upload failed: ' + (err.response?.data?.message || err.message));
  }
};

  return (
    <div className="hero" style={{maxWidth:'980px', margin:'0 auto', position:'relative', paddingTop: 72}}> 
      {/* Fixed Top bar: brand left, logout pill right */}
      <div style={{position:'fixed', top:12, left:12, right:12, display:'flex', justifyContent:'space-between', alignItems:'center', zIndex:9999, pointerEvents:'auto'}}>
        <div style={{fontWeight:800, fontSize:18, color:'#fff', letterSpacing:0.4}}>SmartDocQ</div>
        <button onClick={() => { localStorage.clear(); navigate('/login'); }}
          style={{
            display:'inline-flex',
            alignItems:'center',
            gap:8,
            padding:'10px 18px',
            borderRadius:14,
            border:'1px solid rgba(255,255,255,0.12)',
            background:'rgba(255, 255, 255, 0.18)',
            color:'#fff',
            cursor:'pointer',
            boxShadow:'inset 0 1px 0 rgba(255,255,255,0.02)'
          }}
        >
          {/* <svg width="16" height="16" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M16 13v-2H7V8l-5 4 5 4v-3h9z" fill="currentColor" />
          </svg> */}
          Logout
        </button>
      </div>
      <div className="auth-orb orb1"></div>
      <div className="auth-orb orb2"></div>
      <h1 style={{marginBottom:'10px'}}>SmartDocQ with GenAI</h1>
      <p style={{opacity:.9}}>
        Upload your documents and ask questions powered by AI. Visualize and extract insights instantly.
      </p>

      {/* Professional Upload Dropdown */}
      <div className="button-row">
        <div className="upload-dropdown" style={{marginTop:12}}>
          <button
            className="upload-btn"
            onClick={() => setMenuOpen(!menuOpen)}
          >
            <FiUpload size={18} /> Upload Document <FiChevronDown size={16} />
          </button>

          <div className={`upload-menu ${menuOpen ? "show" : ""}`}>
            <div className="upload-item" onClick={() => pdfInputRef.current.click()}>
              <FiFile size={16} /> Upload PDF
            </div>
            <div className="upload-item" onClick={() => wordInputRef.current.click()}>
              <FiFileText size={16} /> Upload Word
            </div>
            <div className="upload-item" onClick={() => textInputRef.current.click()}>
              <FiFilePlus size={16} /> Upload Text
            </div>
          </div>
        </div>

        <button className="hero-button" onClick={() => navigate("/documents")}>
          📂 View All Documents
        </button>
      </div>

      {/* Hidden file inputs */}
      <input
        type="file"
        ref={pdfInputRef}
        style={{ display: "none" }}
        accept=".pdf"
        onChange={handleFileUpload}
      />
      <input
        type="file"
        ref={wordInputRef}
        style={{ display: "none" }}
        accept=".docx"
        onChange={handleFileUpload}
      />
      <input
        type="file"
        ref={textInputRef}
        style={{ display: "none" }}
        accept=".txt"
        onChange={handleFileUpload}
      />

      {/* Inline CSS for dropdown */}
      <style>{`
        .upload-dropdown {
          position: relative;
          display: inline-block;
          margin-top: 20px;
        }
        .upload-btn {
          background: linear-gradient(135deg, #b60bea, #1d4ed8);
          color: white;
          font-size: 1rem;
          font-weight: 600;
          padding: 12px 20px;
          border: none;
          border-radius: 30px;
          cursor: pointer;
          display: flex;
          align-items: center;
          gap: 15px;
          box-shadow: 0 4px 14px rgba(0,0,0,0.1);
          transition: all 0.25s ease-in-out;
          padding:15px;
        }
        .upload-btn:hover {
          background: linear-gradient(135deg, #c40ebeff, #1d4ed8);
          transform: translateY(-2px);
          box-shadow: 0 6px 20px rgba(0,0,0,0.15);
        }
        .upload-menu {
          display: none;
          position: absolute;
          top: 110%;
          left: 0;
          width: 220px;
          background: #ffffff;
          border-radius: 12px;
          box-shadow: 0 12px 30px rgba(0,0,0,0.12);
          padding: 8px 0;
          z-index: 1000;
        }
        .upload-menu.show {
          display: block;
          animation: dropdownFade 0.25s ease;
        }
        @keyframes dropdownFade {
          from { opacity: 0; transform: translateY(-10px); }
          to { opacity: 1; transform: translateY(0); }
        }
        .upload-item {
          padding: 12px 18px;
          display: flex;
          align-items: center;
          gap: 10px;
          cursor: pointer;
          font-size: 0.95rem;
          font-weight: 500;
          color: #374151;
          transition: background 0.2s, transform 0.1s;
        }
        .upload-item:hover {
          background: #f9fafb;
          color: #111827;
          transform: translateX(2px);
        }
      `}</style>
    </div>
  );
};

export default UploadPage;
