import React, { useState, useEffect } from "react";
import diseaseInfo from "../data/diseaseInfo";

const API_URL = "https://tomato-platform-5.onrender.com";

function Home() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Fetch prediction history
  const fetchHistory = async () => {
    try {
      const response = await fetch(`${API_URL}/api/history`);

      if (!response.ok) {
        throw new Error("Unable to load prediction history");
      }

      const data = await response.json();

      if (data.success) {
        setHistory(data.history || []);
      }
    } catch (err) {
      console.error("History error:", err);
    }
  };

  useEffect(() => {
    fetchHistory();
  }, []);

  // Handle image selection
  const handleFileChange = (event) => {
    const selectedFile = event.target.files?.[0];

    setError("");
    setResult(null);

    if (!selectedFile) return;

    const allowedTypes = ["image/jpeg", "image/png", "image/webp"];

    if (!allowedTypes.includes(selectedFile.type)) {
      setError("Please select a JPG, PNG, or WEBP image.");
      event.target.value = "";
      return;
    }

    if (selectedFile.size > 5 * 1024 * 1024) {
      setError("Image size must be less than 5 MB.");
      event.target.value = "";
      return;
    }

    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
  };

  // Predict tomato disease
  const handlePredict = async () => {
    if (!file) {
      setError("Please select a tomato leaf image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_URL}/api/predict`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(
          data.detail || data.message || "Prediction failed."
        );
      }

      setResult(data);

      await fetchHistory();
    } catch (err) {
      console.error("Prediction error:", err);
      setError(
        err.message || "Unable to connect to the prediction server."
      );
    } finally {
      setLoading(false);
    }
  };

  // Reset form
  const handleReset = () => {
    if (preview) {
      URL.revokeObjectURL(preview);
    }

    setFile(null);
    setPreview("");
    setResult(null);
    setError("");

    const input = document.getElementById("tomato-image");
    if (input) input.value = "";
  };

  // Get disease information
  const getDiseaseInformation = () => {
    if (!result) return {};

    return result.disease_info || diseaseInfo[result.disease] || {};
  };

  const information = getDiseaseInformation();

  return (
    <div style={styles.container}>
      <header style={styles.header}>
        <h1 style={styles.heading}>
          🍅 Tomato AI Disease Detection
        </h1>

        <p style={styles.subtitle}>
          AI-powered tomato leaf disease identification platform
        </p>
      </header>

      <main style={styles.main}>
        {/* Image Upload Section */}
        <section style={styles.card}>
          <h2>Upload Tomato Leaf Image</h2>

          <p style={styles.description}>
            Upload a clear tomato leaf image to detect possible diseases.
          </p>

          <input
            id="tomato-image"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={handleFileChange}
            style={styles.input}
          />

          {preview && (
            <div style={styles.previewContainer}>
              <img
                src={preview}
                alt="Selected tomato leaf"
                style={styles.preview}
              />
            </div>
          )}

          {error && <p style={styles.error}>{error}</p>}

          <div style={styles.buttonContainer}>
            <button
              onClick={handlePredict}
              disabled={!file || loading}
              style={{
                ...styles.button,
                opacity: !file || loading ? 0.6 : 1,
              }}
            >
              {loading ? "Analyzing Image..." : "Predict Disease"}
            </button>

            <button onClick={handleReset} style={styles.resetButton}>
              Reset
            </button>
          </div>
        </section>

        {/* Prediction Result */}
        {result && (
          <section style={styles.card}>
            <h2>Prediction Result</h2>

            <div style={styles.resultBox}>
              <h3 style={styles.disease}>
                {String(result.disease || "").replace(/_/g, " ")}
              </h3>

              <p>
                Confidence Score:{" "}
                <strong>
                  {Number(result.confidence || 0).toFixed(2)}%
                </strong>
              </p>

              <p>{result.message}</p>
            </div>

            <h3>Disease Information</h3>

            <div style={styles.infoBox}>
              <h4>Description</h4>
              <p>
                {information.description || "Information unavailable."}
              </p>

              <h4>Symptoms</h4>
              <p>
                {information.symptoms || "Information unavailable."}
              </p>

              <h4>Prevention</h4>
              <p>
                {information.prevention || "Information unavailable."}
              </p>
            </div>

            <p style={styles.notice}>
              AI prediction is an initial screening result, not a confirmed
              agricultural diagnosis.
            </p>
          </section>
        )}

        {/* Prediction History */}
        <section style={styles.card}>
          <div style={styles.historyHeader}>
            <h2>Prediction History</h2>

            <button onClick={fetchHistory} style={styles.refreshButton}>
              Refresh
            </button>
          </div>

          {history.length === 0 ? (
            <p style={styles.description}>
              No prediction history available.
            </p>
          ) : (
            <div style={styles.tableContainer}>
              <table style={styles.table}>
                <thead>
                  <tr>
                    <th style={styles.th}>ID</th>
                    <th style={styles.th}>Disease</th>
                    <th style={styles.th}>Confidence</th>
                    <th style={styles.th}>Date</th>
                  </tr>
                </thead>

                <tbody>
                  {history.map((item) => (
                    <tr key={item.id}>
                      <td style={styles.td}>{item.id}</td>

                      <td style={styles.td}>
                        {String(item.disease || "").replace(/_/g, " ")}
                      </td>

                      <td style={styles.td}>
                        {Number(item.confidence || 0).toFixed(2)}%
                      </td>

                      <td style={styles.td}>
                        {item.created_at
                          ? new Date(item.created_at).toLocaleString()
                          : "N/A"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>

      <footer style={styles.footer}>
        <p>
          Tomato AI Disease Detection Platform | 2026–2027
        </p>
      </footer>
    </div>
  );
}

const styles = {
  container: {
    minHeight: "100vh",
    background: "#f1f5f9",
    fontFamily: "Arial, sans-serif",
    color: "#1e293b",
  },

  header: {
    background: "#14532d",
    color: "white",
    textAlign: "center",
    padding: "35px 15px",
  },

  heading: {
    margin: "0 0 10px",
    fontSize: "30px",
  },

  subtitle: {
    margin: 0,
    fontSize: "16px",
  },

  main: {
    maxWidth: "1000px",
    margin: "30px auto",
    padding: "0 15px",
  },

  card: {
    background: "white",
    padding: "25px",
    borderRadius: "12px",
    marginBottom: "25px",
    boxShadow: "0 3px 12px rgba(0,0,0,0.08)",
  },

  description: {
    color: "#64748b",
  },

  input: {
    display: "block",
    margin: "20px 0",
    padding: "10px",
    width: "100%",
  },

  previewContainer: {
    textAlign: "center",
    margin: "20px 0",
  },

  preview: {
    maxWidth: "100%",
    maxHeight: "300px",
    borderRadius: "10px",
    objectFit: "contain",
  },

  buttonContainer: {
    display: "flex",
    gap: "12px",
    flexWrap: "wrap",
    marginTop: "20px",
  },

  button: {
    background: "#15803d",
    color: "white",
    border: "none",
    padding: "12px 22px",
    borderRadius: "7px",
    cursor: "pointer",
    fontSize: "15px",
  },

  resetButton: {
    background: "#475569",
    color: "white",
    border: "none",
    padding: "12px 22px",
    borderRadius: "7px",
    cursor: "pointer",
  },

  error: {
    color: "#dc2626",
    fontWeight: "bold",
  },

  resultBox: {
    background: "#f0fdf4",
    border: "1px solid #bbf7d0",
    padding: "18px",
    borderRadius: "8px",
    marginBottom: "20px",
  },

  disease: {
    color: "#166534",
    fontSize: "23px",
  },

  infoBox: {
    background: "#f8fafc",
    padding: "18px",
    borderRadius: "8px",
  },

  notice: {
    color: "#64748b",
    fontSize: "13px",
    marginTop: "18px",
  },

  historyHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    flexWrap: "wrap",
    gap: "10px",
  },

  refreshButton: {
    background: "#2563eb",
    color: "white",
    border: "none",
    padding: "9px 15px",
    borderRadius: "6px",
    cursor: "pointer",
  },

  tableContainer: {
    overflowX: "auto",
  },

  table: {
    width: "100%",
    borderCollapse: "collapse",
    marginTop: "15px",
    minWidth: "550px",
  },

  th: {
    background: "#14532d",
    color: "white",
    padding: "12px",
    textAlign: "left",
  },

  td: {
    borderBottom: "1px solid #e2e8f0",
    padding: "12px",
  },

  footer: {
    background: "#14532d",
    color: "white",
    textAlign: "center",
    padding: "18px",
    marginTop: "40px",
  },
};

export default Home;