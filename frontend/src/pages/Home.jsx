```jsx
import { useState, useEffect, useCallback } from "react";
import diseaseInfo from "../data/diseaseInfo";

// Live Render backend URL
const API_URL = "https://tomato-platform-5.onrender.com";

function Home() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [error, setError] = useState("");
  const [historyError, setHistoryError] = useState("");

  const formatDisease = (name) =>
    name?.replace(/^Tomato_?/, "").replaceAll("_", " ").trim() || "Unknown";

  // Fetch prediction history
  const fetchHistory = useCallback(async () => {
    setHistoryLoading(true);
    setHistoryError("");

    try {
      const response = await fetch(`${API_URL}/api/history`);
      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error("Unable to load prediction history.");
      }

      setHistory(data.history || []);
    } catch (err) {
      setHistoryError(
        err.message || "Unable to connect to the backend."
      );
    } finally {
      setHistoryLoading(false);
    }
  }, []);

  // Load history when page opens
  useEffect(() => {
    fetchHistory();
  }, [fetchHistory]);

  // Clean up image preview URL
  useEffect(() => {
    return () => {
      if (preview) {
        URL.revokeObjectURL(preview);
      }
    };
  }, [preview]);

  // Handle image selection
  const handleImageChange = (event) => {
    const selectedFile = event.target.files[0];

    if (!selectedFile) return;

    if (!["image/jpeg", "image/png", "image/webp"].includes(selectedFile.type)) {
      setError("Please select a JPG, PNG or WEBP image.");
      return;
    }

    if (selectedFile.size > 5 * 1024 * 1024) {
      setError("Image size must be below 5 MB.");
      return;
    }

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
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

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Prediction failed. Please try again."
        );
      }

      if (!data.success) {
        throw new Error(data.message || "Prediction failed.");
      }

      setResult(data);

      // Refresh history after successful prediction
      await fetchHistory();

    } catch (err) {
      setError(err.message || "Unable to connect to the AI server.");
    } finally {
      setLoading(false);
    }
  };

  const selectedDisease = result
    ? diseaseInfo[result.disease]
    : null;

  return (
    <div style={styles.page}>

      {/* Header */}
      <header style={styles.header}>
        <h1>🍅 Tomato AI Platform</h1>
        <p>AI-Powered Tomato Disease Detection</p>
      </header>

      <main style={styles.container}>

        {/* Image Upload Section */}
        <section style={styles.section}>
          <h2>Tomato Leaf Disease Detection</h2>

          <p>
            Upload a tomato leaf image and let our AI model
            analyze the image.
          </p>

          <div style={styles.uploadBox}>
            <input
              type="file"
              accept="image/jpeg,image/png,image/webp"
              onChange={handleImageChange}
            />

            {preview && (
              <img
                src={preview}
                alt="Selected tomato leaf"
                style={styles.image}
              />
            )}

            <button
              onClick={handlePredict}
              disabled={loading || !file}
              style={{
                ...styles.button,
                opacity: loading || !file ? 0.6 : 1,
                cursor: loading || !file ? "not-allowed" : "pointer",
              }}
            >
              {loading ? "Analyzing..." : "Analyze Image"}
            </button>
          </div>

          {loading && (
            <p style={styles.info}>
              AI is analyzing your tomato leaf image...
            </p>
          )}

          {error && <div style={styles.error}>{error}</div>}
        </section>

        {/* Prediction Result */}
        {result && (
          <section style={styles.result}>
            <h2>Prediction Result</h2>

            <h3 style={styles.diseaseName}>
              {selectedDisease?.name || formatDisease(result.disease)}
            </h3>

            <p>
              Confidence Score:{" "}
              <strong>
                {Number(result.confidence).toFixed(2)}%
              </strong>
            </p>

            <p>{result.message}</p>

            {selectedDisease ? (
              <div style={styles.diseaseInfo}>
                <h2>Disease Information</h2>

                <div style={styles.infoCard}>
                  <h3>Description</h3>
                  <p>{selectedDisease.description}</p>
                </div>

                <div style={styles.infoCard}>
                  <h3>Symptoms</h3>
                  <p>{selectedDisease.symptoms}</p>
                </div>

                <div style={styles.infoCard}>
                  <h3>Prevention</h3>
                  <p>{selectedDisease.prevention}</p>
                </div>
              </div>
            ) : (
              <p style={styles.note}>
                Additional information is not available.
              </p>
            )}

            <p style={styles.note}>
              AI prediction is an initial screening result,
              not a confirmed agricultural diagnosis.
            </p>
          </section>
        )}

        {/* Prediction History */}
        <section style={styles.historySection}>
          <div style={styles.historyHeader}>
            <h2>📋 Prediction History</h2>

            <button
              onClick={fetchHistory}
              disabled={historyLoading}
              style={styles.refreshButton}
            >
              {historyLoading ? "Loading..." : "↻ Refresh"}
            </button>
          </div>

          <p>
            Total saved predictions: <strong>{history.length}</strong>
          </p>

          {historyError && (
            <div style={styles.error}>{historyError}</div>
          )}

          {historyLoading && (
            <p style={styles.info}>
              Loading prediction history...
            </p>
          )}

          {!historyLoading && history.length === 0 && !historyError && (
            <p>No prediction history available yet.</p>
          )}

          {history.length > 0 && (
            <div style={styles.tableWrapper}>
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
                        {formatDisease(item.disease)}
                      </td>

                      <td style={styles.td}>
                        {Number(item.confidence).toFixed(2)}%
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

      {/* Footer */}
      <footer style={styles.footer}>
        Tomato AI Platform | Powered by MobileNetV2
      </footer>

    </div>
  );
}

// CSS Styles
const styles = {
  page: {
    minHeight: "100vh",
    background: "#f0fdf4",
    fontFamily: "Arial, sans-serif",
    color: "#14532d",
  },

  header: {
    background: "#166534",
    color: "white",
    textAlign: "center",
    padding: "25px",
  },

  container: {
    maxWidth: "900px",
    margin: "35px auto",
    padding: "20px",
  },

  section: {
    padding: "25px",
    background: "white",
    borderRadius: "15px",
    boxShadow: "0 4px 15px rgba(0,0,0,0.08)",
    textAlign: "center",
  },

  uploadBox: {
    marginTop: "25px",
    padding: "20px",
    border: "2px dashed #16a34a",
    borderRadius: "12px",
  },

  image: {
    display: "block",
    width: "100%",
    maxWidth: "350px",
    maxHeight: "300px",
    objectFit: "contain",
    margin: "20px auto",
    borderRadius: "10px",
  },

  button: {
    background: "#15803d",
    color: "white",
    border: "none",
    padding: "13px 25px",
    borderRadius: "8px",
    marginTop: "20px",
    fontSize: "16px",
  },

  result: {
    marginTop: "25px",
    padding: "25px",
    background: "#dcfce7",
    borderRadius: "12px",
    textAlign: "center",
  },

  diseaseName: {
    color: "#166534",
    fontSize: "24px",
  },

  diseaseInfo: {
    marginTop: "25px",
    textAlign: "left",
  },

  infoCard: {
    background: "white",
    padding: "15px",
    marginTop: "12px",
    borderRadius: "10px",
    borderLeft: "4px solid #16a34a",
  },

  historySection: {
    marginTop: "30px",
    padding: "25px",
    background: "white",
    borderRadius: "15px",
    boxShadow: "0 4px 15px rgba(0,0,0,0.08)",
  },

  historyHeader: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    flexWrap: "wrap",
    gap: "10px",
  },

  refreshButton: {
    background: "#166534",
    color: "white",
    border: "none",
    padding: "10px 16px",
    borderRadius: "7px",
    cursor: "pointer",
  },

  tableWrapper: {
    width: "100%",
    overflowX: "auto",
    marginTop: "20px",
  },

  table: {
    width: "100%",
    borderCollapse: "collapse",
    textAlign: "left",
    fontSize: "14px",
  },

  th: {
    background: "#166534",
    color: "white",
    padding: "12px",
    whiteSpace: "nowrap",
  },

  td: {
    padding: "12px",
    borderBottom: "1px solid #dcfce7",
  },

  error: {
    marginTop: "20px",
    padding: "15px",
    background: "#fee2e2",
    color: "#991b1b",
    borderRadius: "8px",
  },

  info: {
    marginTop: "20px",
    color: "#166534",
  },

  note: {
    fontSize: "13px",
    color: "#475569",
    marginTop: "20px",
  },

  footer: {
    textAlign: "center",
    padding: "20px",
    color: "#166534",
  },
};

export default Home;
```