import { useMemo, useState } from "react";
import HistoryPage from "./components/HistoryPage";
import ResultCard from "./components/ResultCard";
import UploadPanel from "./components/UploadPanel";

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:5001";

const DETECTION_TABS = [
  { id: "image", label: "Image" },
  { id: "video", label: "Video" },
  { id: "audio", label: "Audio" },
];

export default function App() {
  const [page, setPage] = useState("home");
  const [activeType, setActiveType] = useState("image");
  const [selectedFile, setSelectedFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const selectedTab = useMemo(
    () => DETECTION_TABS.find((tab) => tab.id === activeType),
    [activeType]
  );

  const onTabSwitch = (tabId) => {
    setActiveType(tabId);
    setSelectedFile(null);
    setResult(null);
    setError("");
  };

  const runDetection = async () => {
    if (!selectedFile) {
      setError("Please upload a file first.");
      return;
    }

    try {
      setLoading(true);
      setError("");
      setResult(null);

      const formData = new FormData();
      formData.append("file", selectedFile);

      const response = await fetch(`${API_BASE}/detect/${activeType}`, {
        method: "POST",
        body: formData,
      });

      const json = await response.json();
      if (!response.ok) {
        throw new Error(json.error || "Detection failed");
      }

      setResult(json);
    } catch (requestError) {
      setError(requestError.message || "Unexpected error occurred");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen px-4 py-8 text-slate-100 sm:px-8">
      <div className="mx-auto max-w-5xl space-y-6">
        <header className="card flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h1 className="text-2xl font-bold text-cyan-300 drop-shadow-[0_0_10px_rgba(34,211,238,0.45)] sm:text-3xl">
              TruthGuard AI
            </h1>
            <p className="mt-2 text-sm text-slate-300/90 sm:text-base">
              AI-powered deepfake detection for images, videos, and audio with explainability insights.
            </p>
          </div>
          <div className="flex gap-2">
            <button
              className={`rounded-lg border px-4 py-2 text-sm font-medium transition ${
                page === "home"
                  ? "border-cyan-300/70 bg-cyan-400/90 text-slate-950 shadow-[0_0_14px_rgba(34,211,238,0.45)]"
                  : "border-fuchsia-400/35 bg-slate-900/80 text-slate-100 hover:border-cyan-400/50"
              }`}
              onClick={() => setPage("home")}
            >
              Detection
            </button>
            <button
              className={`rounded-lg border px-4 py-2 text-sm font-medium transition ${
                page === "history"
                  ? "border-cyan-300/70 bg-cyan-400/90 text-slate-950 shadow-[0_0_14px_rgba(34,211,238,0.45)]"
                  : "border-fuchsia-400/35 bg-slate-900/80 text-slate-100 hover:border-cyan-400/50"
              }`}
              onClick={() => setPage("history")}
            >
              History
            </button>
          </div>
        </header>

        {page === "history" ? (
          <HistoryPage apiBase={API_BASE} />
        ) : (
          <>
            <section className="card">
              <div className="mb-4 flex flex-wrap gap-2">
                {DETECTION_TABS.map((tab) => (
                  <button
                    key={tab.id}
                    onClick={() => onTabSwitch(tab.id)}
                    className={`rounded-lg border px-4 py-2 text-sm font-medium transition ${
                      activeType === tab.id
                        ? "border-cyan-300/70 bg-cyan-400/90 text-slate-950 shadow-[0_0_14px_rgba(34,211,238,0.45)]"
                        : "border-fuchsia-400/35 bg-slate-900/80 text-slate-200 hover:border-cyan-400/50"
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <UploadPanel
                mediaType={selectedTab?.label || "Image"}
                file={selectedFile}
                onFileSelected={setSelectedFile}
              />

              <div className="mt-4 flex items-center gap-3">
                <button
                  onClick={runDetection}
                  disabled={loading}
                  className="cyber-btn"
                >
                  {loading ? "Analyzing..." : `Detect ${selectedTab?.label}`}
                </button>
                {loading && (
                  <div className="h-6 w-6 animate-spin rounded-full border-2 border-fuchsia-300 border-t-transparent" />
                )}
              </div>

              {error && <p className="mt-3 text-sm text-rose-400">{error}</p>}
            </section>

            {result && <ResultCard result={result} apiBase={API_BASE} />}
          </>
        )}
      </div>
    </div>
  );
}
