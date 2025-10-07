// import React, { useState, useEffect } from 'react';
// import { useNavigate, useParams } from 'react-router-dom';
// import axios from 'axios';
// import { Document, Page, pdfjs } from 'react-pdf';
// import SpeechRecognition, { useSpeechRecognition } from 'react-speech-recognition';
// import { FiMic, FiMicOff, FiCopy } from 'react-icons/fi';
// import ReactMarkdown from 'react-markdown';
// import '../index.css';

// // Add this at the top of your file, after imports
// pdfjs.GlobalWorkerOptions.workerSrc = `//cdnjs.cloudflare.com/ajax/libs/pdf.js/${pdfjs.version}/pdf.worker.min.js`;
// pdfjs.GlobalWorkerOptions.workerSrc = `/pdf.worker.js`;

// const DocumentQAPage = () => {
//     const navigate = useNavigate();
//     const { docId } = useParams();
//     const [doc, setDoc] = useState(null);
//     const [numPages, setNumPages] = useState(null);
//     const [pageNumber, setPageNumber] = useState(1);
//     const [currentQuestion, setCurrentQuestion] = useState('');
//     const [conversation, setConversation] = useState([]);
//     const [isLoading, setIsLoading] = useState(false);
//     const { transcript, listening, resetTranscript, browserSupportsSpeechRecognition } = useSpeechRecognition();
//     console.log("Document object:", doc);
//     if (doc) {
//         console.log("Attempting to load PDF from URL:", `http://localhost:5001/uploads/${doc.filename}`);
//     }
//     const fetchData = async () => {
//         const token = localStorage.getItem('jwt_token');
//         if (!token) {
//             navigate('/login');
//             return;
//         }
//         try {
//             const response = await axios.get(`http://localhost:5001/api/documents/${docId}`, {
//                 headers: { 'Authorization': `Bearer ${token}` }
//             });
//             setDoc(response.data);
//             setConversation(response.data.conversation);
//         } catch (error) {
//             console.error("Failed to fetch document details:", error);
//         }
//     };
// // In src/pages/DocumentQAPage.jsx

// useEffect(() => {
//     const token = localStorage.getItem('jwt_token');
//     if (!token) {
//         // If no token exists, redirect to login
//         navigate('/login');
//         return;
//     }

//     // Fetch the document details using the token for authorization
//     axios.get(`http://localhost:5001/api/documents/${docId}`, {
//         headers: {
//             'Authorization': `Bearer ${token}`
//         }
//     }).then(response => {
//         setDoc(response.data);
//         setConversation(response.data.conversation);
//     }).catch(error => {
//         console.error("Failed to fetch document details:", error);
//         // Handle cases where the token might be expired
//         if (error.response && error.response.status === 401) {
//             navigate('/login');
//         }
//     });
// }, [docId, navigate]);
//     useEffect(() => {
//         fetchData();
//     }, [docId, navigate]);
    
//     function onDocumentLoadSuccess({ numPages }) {
//         setNumPages(numPages);
//     }
    
//     const handleAskQuestion = async (e) => {
//         e.preventDefault();
//         if (!currentQuestion.trim() || isLoading || !doc) return;

//         const token = localStorage.getItem('jwt_token');
//         if (!token) {
//             alert("Please log in to continue");
//             navigate('/login');
//             return;
//         }

//         const newQuestion = currentQuestion;
//         const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        
//         setConversation(prev => [...prev, { role: 'user', content: newQuestion, time: timestamp }]);
//         setCurrentQuestion("");
//         resetTranscript();
//         setIsLoading(true);

//         try {
//             const response = await axios.post(
//                 'http://localhost:5001/api/ask', 
//                 { 
//                     question: newQuestion, 
//                     doc_id: docId 
//                 },
//                 { 
//                     headers: { 
//                         'Authorization': `Bearer ${token}`,
//                         'Content-Type': 'application/json'
//                     } 
//                 }
//             );

//             if (response.status === 200) {
//                 await fetchData();
//             } else {
//                 throw new Error('Failed to get response from server');
//             }
//         } catch (error) {
//             console.error("Error processing question:", error);
//             const errorMessage = error.response?.data?.message || 'Sorry, I ran into an error processing your question.';
//             setConversation(prev => [...prev, { 
//                 role: 'assistant', 
//                 content: errorMessage, 
//                 time: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) 
//             }]);
//         } finally {
//             setIsLoading(false);
//         }
//     };

//     const handleLogout = () => {
//         localStorage.clear();
//         navigate('/login');
//     };

//     const handleCopy = async (text) => {
//         try {
//             await navigator.clipboard.writeText(text);
//             alert("Copied to clipboard!");
//         } catch (err) {
//             console.error("Failed to copy text:", err);
//             alert("Failed to copy text");
//         }
//     };

//     return (
//         <div className="qa-page-layout">
//             <header className="qa-header">
//                 <h1>SmartDocQ</h1>
//                 <button onClick={handleLogout} className="logout-btn">Logout</button>
//             </header>
//             <main className="qa-container">
//                 <div className="qa-left pdf-viewer">
//                     {doc?.filename ? (
//                         <>
//                             <Document file={`http://localhost:5001/uploads/${doc.filename}`} onLoadSuccess={onDocumentLoadSuccess}>
//                                 <Page pageNumber={pageNumber} width={400} />
//                             </Document>
//                             {numPages && (
//                                 <div className="pdf-controls">
//                                     <button disabled={pageNumber <= 1} onClick={() => setPageNumber(pageNumber - 1)}>Prev</button>
//                                     <span>Page {pageNumber} of {numPages}</span>
//                                     <button disabled={pageNumber >= numPages} onClick={() => setPageNumber(pageNumber + 1)}>Next</button>
//                                 </div>
//                             )}
//                         </>
//                     ) : (
//                         <p>Loading document...</p>
//                     )}
//                 </div>

//                 <div className="qa-right">
//                     <h3>Ask me any question!</h3>
//                     <div className="qa-history">
//                         {conversation.map((entry, index) => (
//                             <div key={index} className={`chat-message ${entry.role}`}>
//                                 <div className={`avatar ${entry.role}-avatar`}>
//                                     {entry.role === 'user' ? 'You' : 'AI'}
//                                 </div>
//                                 <div>
//                                     <div className="message-content">
//                                         <ReactMarkdown>{entry.content}</ReactMarkdown>
//                                         {entry.role === 'assistant' && (
//                                             <button onClick={() => handleCopy(entry.content)} className="copy-btn">
//                                                 <FiCopy />
//                                             </button>
//                                         )}
//                                     </div>
//                                     <div className="timestamp">{entry.time}</div>
//                                 </div>
//                             </div>
//                         ))}
//                         {isLoading && (
//                             <div className="chat-message assistant">
//                                 <div className="avatar assistant-avatar">AI</div>
//                                 <div className="message-content">
//                                     <div className="typing-indicator">
//                                         <span></span><span></span><span></span>
//                                     </div>
//                                 </div>
//                             </div>
//                         )}
//                     </div>

//                     <form className="qa-input-section" onSubmit={handleAskQuestion}>
//                         <input
//                             type="text"
//                             placeholder="Type or speak your question..."
//                             value={currentQuestion}
//                             onChange={(e) => setCurrentQuestion(e.target.value)}
//                             disabled={isLoading}
//                         />
//                         {browserSupportsSpeechRecognition && (
//                             <button 
//                                 type="button" 
//                                 onClick={listening ? SpeechRecognition.stopListening : SpeechRecognition.startListening}
//                                 className="mic-btn"
//                                 style={{ backgroundColor: listening ? '#ef4444' : '#6b21a8' }}
//                             >
//                                 {listening ? <FiMicOff /> : <FiMic />}
//                             </button>
//                         )}
//                         <button type="submit" className="qa-send-btn" disabled={isLoading}>➤</button>
//                     </form>
//                 </div>
//             </main>
//         </div>
//     );
// };

// export default DocumentQAPage;

import React, { useState, useEffect } from 'react';
import { useNavigate, useParams } from 'react-router-dom';
import axios from 'axios';

// Imports for PDF Viewer
import { Document, Page} from 'react-pdf';

import { pdfjs } from 'react-pdf';
pdfjs.GlobalWorkerOptions.workerSrc = `https://cdnjs.cloudflare.com/ajax/libs/pdf.js/2.16.105/pdf.worker.min.js`;


// Imports for Voice Search & Icons
import SpeechRecognition, { useSpeechRecognition } from 'react-speech-recognition';
import { FiMic, FiMicOff, FiCopy } from 'react-icons/fi';

// Import for rendering Markdown
import ReactMarkdown from 'react-markdown';

import '../index.css'; // Your main stylesheet

// Configure the PDF.js worker to use the local file

const DocumentQAPage = () => {
    const navigate = useNavigate();
    const { docId } = useParams();

    // State for document data
    const [doc, setDoc] = useState(null);
    const [numPages, setNumPages] = useState(null);
    const [pageNumber, setPageNumber] = useState(1);

    // State for chat
    const [currentQuestion, setCurrentQuestion] = useState('');
    const [conversation, setConversation] = useState([]);
    const [isLoading, setIsLoading] = useState(false);

    // --- Voice Search Hook Setup ---
    const { transcript, listening, resetTranscript, browserSupportsSpeechRecognition } = useSpeechRecognition();

    useEffect(() => {
        if (listening) {
        setCurrentQuestion(transcript);
        }
    }, [transcript, listening]);

    // Function to fetch document and conversation data from the backend
    const fetchData = async () => {
        const token = localStorage.getItem('jwt_token');
        if (!token) {
            navigate('/login');
            return;
        }
        try {
            const response = await axios.get(`http://localhost:5001/api/documents/${docId}`, {
                headers: { 'Authorization': `Bearer ${token}` }
            });
            setDoc(response.data);
            setConversation(response.data.conversation);
        } catch (error) {
            console.error("Failed to fetch document details:", error);
        }
    };

    // Load initial data when the component mounts
    useEffect(() => {
        fetchData();
    }, [docId]);
    
    function onDocumentLoadSuccess({ numPages }) {
        setNumPages(numPages);
    }
    
    const handleAskQuestion = async (e) => {
        e.preventDefault();
        if (!currentQuestion.trim() || isLoading || !doc) return;
        const token = localStorage.getItem('jwt_token');
        const newQuestion = currentQuestion;
        
        // Optimistically update UI with the user's new question
        const timestamp = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        setConversation(prev => [...prev, { role: 'user', content: newQuestion, time: timestamp }]);
        setCurrentQuestion("");
        resetTranscript();
        setIsLoading(true);

        try {
            // Send the question to the backend
            await axios.post(
                `http://localhost:5001/api/ask`,
                { question: newQuestion, doc_id: docId },
                {
                    headers: {
                        'Authorization': `Bearer ${token}`,
                        'Content-Type': 'application/json',
                    },
                }
            );
            // After the backend saves the Q&A, refetch the whole conversation
            fetchData();
        } catch (error) {
            console.error("Error fetching answer:", error);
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
    };

    const handleLogout = () => {
        localStorage.clear();
        navigate('/login');
    };

    const handleCopy = (text) => {
        navigator.clipboard.writeText(text);
        alert("Copied to clipboard!");
    };

    return (
        <div className="qa-page-layout">
            <main className="qa-container">
                <div className="qa-left pdf-viewer">
                    {doc?.filename ? (
                        <>
                            {/* <Document file={`http://localhost:5001/uploads/${doc.filename}`} onLoadSuccess={onDocumentLoadSuccess}>
                                <Page pageNumber={pageNumber} width={400} />
                            </Document> */}
                            <Document
                                file={{ url: `http://localhost:5001/uploads/${doc.filename}` }}
                                onLoadSuccess={onDocumentLoadSuccess}
                                onLoadError={error => console.error("PDF failed to load:", error)}
                                loading={<p>Loading PDF...</p>}
                                error={<p>Failed to load PDF. Please check backend URL.</p>}
                                >
                                <Page pageNumber={pageNumber} width={400} />
                            </Document>

                            {numPages && (
                                <div className="pdf-controls">
                                    <button disabled={pageNumber <= 1} onClick={() => setPageNumber(pageNumber - 1)}>Prev</button>
                                    <span>Page {pageNumber} of {numPages}</span>
                                    <button disabled={pageNumber >= numPages} onClick={() => setPageNumber(pageNumber + 1)}>Next</button>
                                </div>
                            )}
                        </>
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
                                            <button onClick={() => handleCopy(entry.content)} className="copy-btn">
                                                <FiCopy />
                                            </button>
                                        )}
                                    </div>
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