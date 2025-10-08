// // src/pages/DocumentQAPage.jsx
// import React, { useState, useEffect, useMemo, useCallback } from 'react';
// import { useNavigate, useParams } from 'react-router-dom';
// import axios from 'axios';
// import { useAuth } from '../context/AuthContext';

// // Set default auth header if token exists
// const token = localStorage.getItem('jwt_token');
// if (token) {
//   axios.defaults.headers.common['Authorization'] = `Bearer ${token}`;
// }

// // PDF Viewer
// import { Document, Page } from 'react-pdf';
// import { pdfjs } from 'react-pdf';
// pdfjs.GlobalWorkerOptions.workerSrc =
//   `https://cdnjs.cloudflare.com/ajax/libs/pdf.js/2.16.105/pdf.worker.min.js`;

// // Voice + Icons
// import SpeechRecognition, { useSpeechRecognition } from 'react-speech-recognition';
// import { FiMic, FiMicOff, FiCopy } from 'react-icons/fi';
// import { BsHandThumbsUp, BsHandThumbsUpFill, BsHandThumbsDown, BsHandThumbsDownFill } from "react-icons/bs";

// // Markdown
// import ReactMarkdown from 'react-markdown';

// import '../index.css';

// const API_BASE = 'http://localhost:5001';

// /** -------- Filled thumbs feedback (👍 / 👎) -------- */
// const FeedbackButtons = React.memo(({ messageId }) => {
//   const [mine, setMine] = useState(null); // "up" | "down" | null
//   const [loading, setLoading] = useState(false);

//   const send = async (rating) => {
//     if (!messageId || loading) return;
//     setLoading(true);
//     try {
//       const token = localStorage.getItem('jwt_token');
//       await axios.post(
//         `${API_BASE}/api/feedback`,
//         { message_id: messageId, rating },
//         {
//           headers: {
//             Authorization: `Bearer ${token}`,
//             'Content-Type': 'application/json',
//           },
//         }
//       );
//       setMine(rating);
//     } catch (err) {
//       console.error('Feedback failed:', err?.response?.data || err.message);
//     } finally {
//       setLoading(false);
//     }
//   };

//   const btn = {
//     border: 'none',
//     background: 'transparent',
//     cursor: 'pointer',
//     fontSize: '1.3rem',
//     padding: '2px 6px',
//   };

//   return (
//     <div style={{ display: 'flex', gap: 10, marginTop: 6 }}>
//       <button onClick={() => send('up')} disabled={loading} style={btn} title="Helpful" aria-label="thumbs up">
//         {mine === 'up' ? <BsHandThumbsUpFill color="#22c55e" /> : <BsHandThumbsUp color="#6b7280" />}
//       </button>
//       <button onClick={() => send('down')} disabled={loading} style={btn} title="Not helpful" aria-label="thumbs down">
//         {mine === 'down' ? <BsHandThumbsDownFill color="#ef4444" /> : <BsHandThumbsDown color="#6b7280" />}
//       </button>
//     </div>
//   );
// });

// /** -------- Memoized PDF pane to avoid re-render on typing -------- */
// const PdfPane = React.memo(function PdfPane({
//   filename,
//   pageNumber,
//   onSetNumPages,
//   onPrev,
//   onNext
// }) {
//   const docUrl = useMemo(() => (filename ? `${API_BASE}/uploads/${filename}` : null), [filename]);

//   const onDocumentLoadSuccess = useCallback(
//     ({ numPages }) => onSetNumPages(numPages),
//     [onSetNumPages]
//   );

//   if (!filename || !/\.pdf$/i.test(filename)) {
//     // Only render the viewer for PDFs; for other formats you could add previews later.
//     return <p>No PDF preview available.</p>;
//   }

//   return (
//     <>
//       <Document
//         key={filename} // reinit only when file changes
//         file={{ url: docUrl }}
//         onLoadSuccess={onDocumentLoadSuccess}
//         onLoadError={(error) => console.error('PDF failed to load:', error)}
//         loading={<p>Loading PDF...</p>}
//         error={<p>Failed to load PDF. Please check backend URL.</p>}
//       >
//         <Page
//           pageNumber={pageNumber}
//           width={400}
//           // perf: these layers are heavy; disable unless you need selectable text/annots
//           renderTextLayer={false}
//           renderAnnotationLayer={false}
//         />
//       </Document>

//       <div className="pdf-controls">
//         <button disabled={pageNumber <= 1} onClick={onPrev}>Prev</button>
//         <span>Page {pageNumber}</span>
//         <button onClick={onNext}>Next</button>
//       </div>
//     </>
//   );
// }, (prev, next) => {
//   // prevent re-render unless the file or current page changes
//   return prev.filename === next.filename && prev.pageNumber === next.pageNumber;
// });

// const DocumentQAPage = () => {
//   const navigate = useNavigate();
//   const { docId } = useParams();

//   // Document state
//   const [doc, setDoc] = useState(null);
//   const [numPages, setNumPages] = useState(null);
//   const [pageNumber, setPageNumber] = useState(1);

//   // Chat state
//   const [currentQuestion, setCurrentQuestion] = useState('');
//   const [conversation, setConversation] = useState([]); // { role, content, time, message_id? }
//   const [isLoading, setIsLoading] = useState(false);

//   // Voice
//   const { transcript, listening, resetTranscript, browserSupportsSpeechRecognition } = useSpeechRecognition();
//   useEffect(() => {
//     if (listening) setCurrentQuestion(transcript);
//   }, [transcript, listening]);

//   const tokenGuard = useCallback(() => {
//     const token = localStorage.getItem('jwt_token');
//     if (!token) {
//       navigate('/login');
//       return null;
//     }
//     // Ensure Authorization header is set
//     axios.defaults.headers.common['Authorization'] = `Bearer ${token}`;
//     return token;
//   }, [navigate]);

//   // Fetch document & conversation
//   const fetchData = useCallback(async () => {
//     const token = tokenGuard();
//     if (!token) return;
//     try {
//       const response = await axios.get(`${API_BASE}/api/documents/${docId}`, {
//         headers: { Authorization: `Bearer ${token}` },
//       });
//       setDoc(response.data);
//       setConversation(response.data.conversation || []);
//       setNumPages(null);  // reset until the Document loads and sets it
//       setPageNumber(1);   // go to first page for new document
//     } catch (error) {
//       console.error("Failed to fetch document details:", error?.response?.data || error.message);
//     }
//   }, [docId, tokenGuard]);

//   // Verify token validity immediately and set up automatic checks
//   const { isAuthenticated } = useAuth();

//   useEffect(() => {
//     if (!isAuthenticated) {
//       navigate('/login');
//       return;
//     }
//     fetchData();
//   }, [isAuthenticated, navigate, fetchData]);

//   const onSetNumPages = useCallback((n) => setNumPages(n), []);
//   const onPrevPage = useCallback(() => setPageNumber(p => Math.max(1, p - 1)), []);
//   const onNextPage = useCallback(() => setPageNumber(p => (numPages ? Math.min(numPages, p + 1) : p + 1)), [numPages]);

//   const handleAskQuestion = useCallback(async (e) => {
//     e.preventDefault();
//     if (!currentQuestion.trim() || isLoading || !doc) return;
//     const token = tokenGuard();
//     if (!token) return;

//     const newQuestion = currentQuestion;
//     const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

//     // Optimistic user message
//     setConversation(prev => [...prev, { role: 'user', content: newQuestion, time: timestamp }]);
//     setCurrentQuestion("");
//     resetTranscript();
//     setIsLoading(true);

//     try {
//       const res = await axios.post(
//         `${API_BASE}/api/ask`,
//         { question: newQuestion, doc_id: Number(docId) },
//         {
//           headers: {
//             Authorization: `Bearer ${token}`,
//             'Content-Type': 'application/json',
//           },
//         }
//       );

//       const answer = res?.data?.answer ?? ' ';
//       const messageId = res?.data?.message_id;
//       const aiTimestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

//       // Append assistant message with message_id (so feedback appears)
//       setConversation(prev => [
//         ...prev,
//         { role: 'assistant', content: answer, time: aiTimestamp, message_id: messageId }
//       ]);
//     } catch (error) {
//       console.error("Error fetching answer:", error?.response?.data || error.message);
//       const backendMessage = error?.response?.data?.error || error?.response?.data?.message;
//       const errorText = backendMessage || 'Sorry, I ran into an error.';
//       setConversation(prev => [
//         ...prev,
//         {
//           role: 'assistant',
//           content: errorText,
//           time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
//         },
//       ]);
//     } finally {
//       setIsLoading(false);
//     }
//   }, [currentQuestion, isLoading, doc, tokenGuard, docId, resetTranscript]);

//   const handleCopy = useCallback((text) => {
//     navigator.clipboard.writeText(text);
//     alert("Copied to clipboard!");
//   }, []);

//   return (
//     <div className="qa-page-layout">
//       <main className="qa-container">
//         <div className="qa-left pdf-viewer">
//           {doc?.filename ? (
//             <PdfPane
//               filename={doc.filename}
//               pageNumber={pageNumber}
//               onSetNumPages={onSetNumPages}
//               onPrev={onPrevPage}
//               onNext={onNextPage}
//             />
//           ) : (
//             <p>Loading document...</p>
//           )}
//         </div>

//         <div className="qa-right">
//           <h3>Ask me any question!</h3>

//           <div className="qa-history">
//             {conversation.map((entry, index) => (
//               <div key={index} className={`chat-message ${entry.role}`}>
//                 <div className={`avatar ${entry.role}-avatar`}>
//                   {entry.role === 'user' ? 'You' : 'AI'}
//                 </div>
//                 <div>
//                   <div className="message-content">
//                     <ReactMarkdown>{entry.content}</ReactMarkdown>
//                     {entry.role === 'assistant' && (
//                       <button onClick={() => handleCopy(entry.content)} className="copy-btn" title="Copy">
//                         <FiCopy />
//                       </button>
//                     )}
//                   </div>

//                   {/* Filled thumbs only for assistant messages WHEN message_id exists */}
//                   {entry.role === 'assistant' && entry.message_id ? (
//                     <FeedbackButtons messageId={entry.message_id} />
//                   ) : null}

//                   <div className="timestamp">{entry.time}</div>
//                 </div>
//               </div>
//             ))}

//             {isLoading && (
//               <div className="chat-message assistant">
//                 <div className="avatar assistant-avatar">AI</div>
//                 <div className="message-content">
//                   <div className="typing-indicator">
//                     <span></span><span></span><span></span>
//                   </div>
//                 </div>
//               </div>
//             )}
//           </div>

//           <form className="qa-input-section" onSubmit={handleAskQuestion}>
//             <input
//               type="text"
//               placeholder="Type or speak your question..."
//               value={currentQuestion}
//               onChange={(e) => setCurrentQuestion(e.target.value)}
//               disabled={isLoading}
//             />
//             {browserSupportsSpeechRecognition && (
//               <button
//                 type="button"
//                 onClick={listening ? SpeechRecognition.stopListening : SpeechRecognition.startListening}
//                 className="mic-btn"
//                 style={{ backgroundColor: listening ? '#ef4444' : '#6b21a8' }}
//                 title={listening ? "Stop listening" : "Start listening"}
//               >
//                 {listening ? <FiMicOff /> : <FiMic />}
//               </button>
//             )}
//             <button type="submit" className="qa-send-btn" disabled={isLoading}>➤</button>
//           </form>
//         </div>
//       </main>
//     </div>
//   );
// };

// export default DocumentQAPage;
// src/pages/DocumentQAPage.jsx
import React, { useState, useEffect, useMemo, useCallback } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import axios from 'axios';
import { useAuth } from '../context/AuthContext';

// Set default auth header if token exists
const token = localStorage.getItem('jwt_token');
if (token) {
  axios.defaults.headers.common['Authorization'] = `Bearer ${token}`;
}

// PDF Viewer
import { Document, Page } from 'react-pdf';
import { pdfjs } from 'react-pdf';
pdfjs.GlobalWorkerOptions.workerSrc =
  `https://cdnjs.cloudflare.com/ajax/libs/pdf.js/2.16.105/pdf.worker.min.js`;

// Voice + Icons
import SpeechRecognition, { useSpeechRecognition } from 'react-speech-recognition';
import { FiMic, FiMicOff, FiCopy } from 'react-icons/fi';
import { BsHandThumbsUp, BsHandThumbsUpFill, BsHandThumbsDown, BsHandThumbsDownFill } from "react-icons/bs";

// Markdown
import ReactMarkdown from 'react-markdown';

import '../index.css';

const API_BASE = 'http://localhost:5001';

/** -------- Filled thumbs feedback (👍 / 👎) -------- */
const FeedbackButtons = React.memo(({ messageId }) => {
  const [mine, setMine] = useState(null); // "up" | "down" | null
  const [loading, setLoading] = useState(false);

  const send = async (rating) => {
    if (!messageId || loading) return;
    setLoading(true);
    try {
      const token = localStorage.getItem('jwt_token');
      await axios.post(
        `${API_BASE}/api/feedback`,
        { message_id: messageId, rating },
        {
          headers: {
            Authorization: `Bearer ${token}`,
            'Content-Type': 'application/json',
          },
        }
      );
      setMine(rating);
    } catch (err) {
      console.error('Feedback failed:', err?.response?.data || err.message);
    } finally {
      setLoading(false);
    }
  };

  const btn = {
    border: 'none',
    background: 'transparent',
    cursor: 'pointer',
    fontSize: '1.3rem',
    padding: '2px 6px',
  };

  return (
    <div style={{ display: 'flex', gap: 10, marginTop: 6 }}>
      <button onClick={() => send('up')} disabled={loading} style={btn} title="Helpful" aria-label="thumbs up">
        {mine === 'up' ? <BsHandThumbsUpFill color="#22c55e" /> : <BsHandThumbsUp color="#6b7280" />}
      </button>
      <button onClick={() => send('down')} disabled={loading} style={btn} title="Not helpful" aria-label="thumbs down">
        {mine === 'down' ? <BsHandThumbsDownFill color="#ef4444" /> : <BsHandThumbsDown color="#6b7280" />}
      </button>
    </div>
  );
});

/** ---------- Smooth cross-fade Page renderer (no flicker) ---------- */
const SmoothPage = React.memo(function SmoothPage({
  width = 400,
  pageNumberDesired,
  filename
}) {
  // The page currently shown
  const [displayedPage, setDisplayedPage] = useState(pageNumberDesired);
  // The page we are preloading for the next transition
  const [overlayPage, setOverlayPage] = useState(null);
  const [overlayReady, setOverlayReady] = useState(false);
  const [crossfading, setCrossfading] = useState(false);

  // When the desired page changes, start preloading it
  useEffect(() => {
    if (pageNumberDesired !== displayedPage) {
      setOverlayPage(pageNumberDesired);
      setOverlayReady(false);
      setCrossfading(false);
    }
  }, [pageNumberDesired, displayedPage]);

  // Style helpers (keep them inline to avoid CSS file dependency)
  const containerStyle = {
    position: 'relative',
    width: width,
    // Keep a stable height box to avoid layout jumps during fades.
    // We assume ~1.3 aspect for typical documents; adjust if needed.
    minHeight: Math.round(width * 1.3),
    background: '#fff',
    overflow: 'hidden',
    borderRadius: 8,
    boxShadow: '0 1px 2px rgba(0,0,0,0.06)',
  };

  const layerCommon = {
    position: 'absolute',
    top: 0,
    left: 0,
    // Let react-pdf size the canvas; we just anchor top-left.
    transition: 'opacity 180ms ease',
    willChange: 'opacity',
  };

  const baseOpacity = crossfading ? 0 : 1;        // current page fades out when crossfading
  const overlayOpacity = overlayReady ? 1 : 0;    // overlay fades in after rendered

  // When overlay page finishes rendering, crossfade and then swap
  const handleOverlayRendered = useCallback(() => {
    setOverlayReady(true);
    setCrossfading(true);
    // After the fade completes, promote overlay to displayed and remove overlay
    const timer = setTimeout(() => {
      setDisplayedPage(overlayPage);
      setOverlayPage(null);
      setOverlayReady(false);
      setCrossfading(false);
    }, 190); // slightly > transition for a clean swap
    return () => clearTimeout(timer);
  }, [overlayPage]);

  return (
    <div style={containerStyle}>
      {/* Base (currently displayed) */}
      <div style={{ ...layerCommon, opacity: baseOpacity }}>
        <Page
          key={`${filename}-visible-${displayedPage}`}
          pageNumber={displayedPage}
          width={width}
          renderTextLayer={false}
          renderAnnotationLayer={false}
          loading={null}
        />
      </div>

      {/* Overlay (next) — only mounted during transitions */}
      {overlayPage != null && (
        <div style={{ ...layerCommon, opacity: overlayOpacity }}>
          <Page
            key={`${filename}-overlay-${overlayPage}`}
            pageNumber={overlayPage}
            width={width}
            renderTextLayer={false}
            renderAnnotationLayer={false}
            loading={null}
            onRenderSuccess={handleOverlayRendered}
          />
        </div>
      )}
    </div>
  );
}, (prev, next) => {
  // Only re-render if the desired page number or filename changes
  return prev.pageNumberDesired === next.pageNumberDesired && prev.filename === next.filename;
});

/** -------- Memoized PDF pane (uses SmoothPage) -------- */
const PdfPane = React.memo(function PdfPane({
  filename,
  pageNumber,
  onSetNumPages,
  onPrev,
  onNext
}) {
  const docUrl = useMemo(() => (filename ? `${API_BASE}/uploads/${filename}` : null), [filename]);

  const onDocumentLoadSuccess = useCallback(
    ({ numPages }) => onSetNumPages(numPages),
    [onSetNumPages]
  );

  if (!filename || !/\.pdf$/i.test(filename)) {
    return <p>No PDF preview available.</p>;
  }

  return (
    <>
      <Document
        key={filename} // reinit only when file changes
        file={{ url: docUrl }}
        onLoadSuccess={onDocumentLoadSuccess}
        onLoadError={(error) => console.error('PDF failed to load:', error)}
        loading={<p>Loading PDF...</p>}
        error={<p>Failed to load PDF. Please check backend URL.</p>}
        className="pdf-document-shell"
      >
        <SmoothPage
          width={400}
          filename={filename}
          pageNumberDesired={pageNumber}
        />
      </Document>

      <div className="pdf-controls" style={{ display: 'flex', alignItems: 'center', gap: 12, marginTop: 8 }}>
        <button disabled={pageNumber <= 1} onClick={onPrev}>Prev</button>
        <span style={{ fontSize: 12, color: '#6b7280' }}>Page {pageNumber}</span>
        <button onClick={onNext}>Next</button>
      </div>
    </>
  );
}, (prev, next) => {
  // prevent re-render unless the file or current page changes
  return prev.filename === next.filename && prev.pageNumber === next.pageNumber;
});

const DocumentQAPage = () => {
  const navigate = useNavigate();
  const { docId } = useParams();

  // Document state
  const [doc, setDoc] = useState(null);
  const [numPages, setNumPages] = useState(null);
  const [pageNumber, setPageNumber] = useState(1);

  // Chat state
  const [currentQuestion, setCurrentQuestion] = useState('');
  const [conversation, setConversation] = useState([]); // { role, content, time, message_id? }
  const [isLoading, setIsLoading] = useState(false);

  // Voice
  const { transcript, listening, resetTranscript, browserSupportsSpeechRecognition } = useSpeechRecognition();
  useEffect(() => {
    if (listening) setCurrentQuestion(transcript);
  }, [transcript, listening]);

  const tokenGuard = useCallback(() => {
    const token = localStorage.getItem('jwt_token');
    if (!token) {
      navigate('/login');
      return null;
    }
    // Ensure Authorization header is set
    axios.defaults.headers.common['Authorization'] = `Bearer ${token}`;
    return token;
  }, [navigate]);

  // Fetch document & conversation
  const fetchData = useCallback(async () => {
    const token = tokenGuard();
    if (!token) return;
    try {
      const response = await axios.get(`${API_BASE}/api/documents/${docId}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      setDoc(response.data);
      setConversation(response.data.conversation || []);
      setNumPages(null);  // reset until the Document loads and sets it
      setPageNumber(1);   // go to first page for new document
    } catch (error) {
      console.error("Failed to fetch document details:", error?.response?.data || error.message);
    }
  }, [docId, tokenGuard]);

  // Verify token validity immediately and set up automatic checks
  const { isAuthenticated } = useAuth();

  useEffect(() => {
    if (!isAuthenticated) {
      navigate('/login');
      return;
    }
    fetchData();
  }, [isAuthenticated, navigate, fetchData]);

  const onSetNumPages = useCallback((n) => setNumPages(n), []);
  const onPrevPage = useCallback(() => setPageNumber(p => Math.max(1, p - 1)), []);
  const onNextPage = useCallback(() => setPageNumber(p => (numPages ? Math.min(numPages, p + 1) : p + 1)), [numPages]);

  const handleAskQuestion = useCallback(async (e) => {
    e.preventDefault();
    if (!currentQuestion.trim() || isLoading || !doc) return;
    const token = tokenGuard();
    if (!token) return;

    const newQuestion = currentQuestion;
    const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

    // Optimistic user message
    setConversation(prev => [...prev, { role: 'user', content: newQuestion, time: timestamp }]);
    setCurrentQuestion("");
    resetTranscript();
    setIsLoading(true);

    try {
      const res = await axios.post(
        `${API_BASE}/api/ask`,
        { question: newQuestion, doc_id: Number(docId) },
        {
          headers: {
            Authorization: `Bearer ${token}`,
            'Content-Type': 'application/json',
          },
        }
      );

      const answer = res?.data?.answer ?? ' ';
      const messageId = res?.data?.message_id;
      const aiTimestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

      // Append assistant message with message_id (so feedback appears)
      setConversation(prev => [
        ...prev,
        { role: 'assistant', content: answer, time: aiTimestamp, message_id: messageId }
      ]);
    } catch (error) {
      console.error("Error fetching answer:", error?.response?.data || error.message);
      const backendMessage = error?.response?.data?.error || error?.response?.data?.message;
      const errorText = backendMessage || 'Sorry, I ran into an error.';
      setConversation(prev => [
        ...prev,
        {
          role: 'assistant',
          content: errorText,
          time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  }, [currentQuestion, isLoading, doc, tokenGuard, docId, resetTranscript]);

  const handleCopy = useCallback((text) => {
    navigator.clipboard.writeText(text);
    alert("Copied to clipboard!");
  }, []);

  return (
    <div className="qa-page-layout">
      <main className="qa-container">
        <div className="qa-left pdf-viewer">
          {doc?.filename ? (
            <PdfPane
              filename={doc.filename}
              pageNumber={pageNumber}
              onSetNumPages={onSetNumPages}
              onPrev={onPrevPage}
              onNext={onNextPage}
            />
          ) : (
            <p>Loading document...</p>
          )}
        </div>

        <div className="qa-right">
          <h3>Ask me any question!</h3>

          <div className="qa-history">
            {conversation.map((entry, index) => (
              <div key={index} className={`chat-message ${entry.role}`}>
                <div className={`avatar ${entry.role}-avatar`}>
                  {entry.role === 'user' ? 'You' : 'AI'}
                </div>
                <div>
                  <div className="message-content">
                    <ReactMarkdown>{entry.content}</ReactMarkdown>
                    {entry.role === 'assistant' && (
                      <button onClick={() => handleCopy(entry.content)} className="copy-btn" title="Copy">
                        <FiCopy />
                      </button>
                    )}
                  </div>

                  {/* Filled thumbs only for assistant messages WHEN message_id exists */}
                  {entry.role === 'assistant' && entry.message_id ? (
                    <FeedbackButtons messageId={entry.message_id} />
                  ) : null}

                  <div className="timestamp">{entry.time}</div>
                </div>
              </div>
            ))}

            {isLoading && (
              <div className="chat-message assistant">
                <div className="avatar assistant-avatar">AI</div>
                <div className="message-content">
                  <div className="typing-indicator">
                    <span></span><span></span><span></span>
                  </div>
                </div>
              </div>
            )}
          </div>

          <form className="qa-input-section" onSubmit={handleAskQuestion}>
            <input
              type="text"
              placeholder="Type or speak your question..."
              value={currentQuestion}
              onChange={(e) => setCurrentQuestion(e.target.value)}
              disabled={isLoading}
            />
            {browserSupportsSpeechRecognition && (
              <button
                type="button"
                onClick={listening ? SpeechRecognition.stopListening : SpeechRecognition.startListening}
                className="mic-btn"
                style={{ backgroundColor: listening ? '#ef4444' : '#6b21a8' }}
                title={listening ? "Stop listening" : "Start listening"}
              >
                {listening ? <FiMicOff /> : <FiMic />}
              </button>
            )}
            <button type="submit" className="qa-send-btn" disabled={isLoading}>➤</button>
          </form>
        </div>
      </main>
    </div>
  );
};

export default DocumentQAPage;

