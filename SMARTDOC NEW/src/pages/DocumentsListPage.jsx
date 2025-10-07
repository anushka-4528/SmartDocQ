 
// import React from "react";
// import { useNavigate } from "react-router-dom";

// function DocumentsPage() {
//   const navigate = useNavigate();
//   const docs = JSON.parse(localStorage.getItem("uploadedDocs")) || [];

//   const handleDelete = (id) => {
//     const updatedDocs = docs.filter((doc) => doc.id !== id);
//     localStorage.setItem("uploadedDocs", JSON.stringify(updatedDocs));
//     window.location.reload();
//   };

//   return (
//     <div className="documents-container">
//       <h1 className="documents-title">📂 Uploaded Documents</h1>

//       {docs.length === 0 ? (
//         <p className="no-docs">No documents uploaded yet.</p>
//       ) : (
//         <div className="documents-grid">
//           {docs.map((doc) => (
//             <div key={doc.id} className="document-card">
//               <div>
//                 <p className="document-name">{doc.name}</p>
//                 <p className="document-meta">
//                   {new Date(doc.date).toLocaleString()} • {doc.type}
//                 </p>
//                 {doc.content && (
//       <p className="document-preview">
//         {doc.content.slice(0, 100)}...
//       </p>
//     )}
//               </div>

//               <div className="document-actions">
//                 <button
//                   className="view-btn"
//                   onClick={() =>
//                     navigate(`/qa/${doc.id}`, { state: { id: doc.id } })
//                   }
//                 >
//                   View
//                 </button>
//                 <button
//                   className="delete-btn"
//                   onClick={() => handleDelete(doc.id)}
//                 >
//                   Delete
//                 </button>
//               </div>
//             </div>
//           ))}
//         </div>
//       )}

//       <button className="back-btn" onClick={() => navigate("/upload")}>
//         ⬅ Back to Upload
//       </button>
//     </div>
//   );
// }

// export default DocumentsPage;
import React, { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import axios from "axios";

function DocumentsPage() {
  const navigate = useNavigate();
  const [docs, setDocs] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  useEffect(() => {
    const token = localStorage.getItem("jwt_token");
    if (!token) {
      navigate("/login");
      return;
    }
    axios
      .get("http://localhost:5001/api/documents", {
        headers: { Authorization: `Bearer ${token}` },
      })
      .then((res) => setDocs(res.data))
      .catch((err) => setError("Failed to load documents"))
      .finally(() => setLoading(false));
  }, [navigate]);

  const handleDelete = async (id) => {
    const token = localStorage.getItem("jwt_token");
    if (!token) {
      navigate("/login");
      return;
    }
    try {
      await axios.delete(`http://localhost:5001/api/documents/${id}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      // Refresh list
      setDocs((prev) => prev.filter((d) => d.id !== id));
    } catch (e) {
      setError("Failed to delete document");
    }
  };

  return (
    <div className="documents-container">
      <h1 className="documents-title">📂 Uploaded Documents</h1>

      {error && <p className="text-red-600">{error}</p>}
      {loading ? (
        <p>Loading...</p>
      ) : docs.length === 0 ? (
        <p className="no-docs">No documents uploaded yet.</p>
      ) : (
        <div className="documents-grid">
          {docs.map((doc) => (
            <div key={doc.id} className="document-card">
              <div>
                <p className="document-name">{doc.filename}</p>
                <p className="document-meta">
                  {doc.created_at ? new Date(doc.created_at).toLocaleString() : ""}
                </p>
                {doc.text && (
                  <p className="document-preview">{doc.text.slice(0, 100)}...</p>
                )}
              </div>

              <div className="document-actions">
                <button
                  className="view-btn"
                  onClick={() => navigate(`/qa/${doc.id}`)}
                >
                  View
                </button>
                <button className="delete-btn" onClick={() => handleDelete(doc.id)}>
                  Delete
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      <button className="back-btn" onClick={() => navigate("/upload")}>⬅ Back to Upload</button>
    </div>
  );
}

export default DocumentsPage;