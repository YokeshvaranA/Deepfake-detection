import { useEffect, useState } from "react";

export default function HistoryPage({ apiBase }) {
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [riskFilter, setRiskFilter] = useState("ALL");

  const RISK_FILTERS = ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"];

  useEffect(() => {
    const fetchHistory = async () => {
      try {
        setLoading(true);
        const response = await fetch(`${apiBase}/history`);
        const json = await response.json();
        if (!response.ok) throw new Error(json.error || "Failed to load history");
        setItems(json);
      } catch (requestError) {
        setError(requestError.message || "Unexpected error");
      } finally {
        setLoading(false);
      }
    };

    fetchHistory();
  }, [apiBase]);

  const filteredItems = items.filter((row) => {
    if (riskFilter === "ALL") return true;
    return row.details?.java_summary?.risk_level === riskFilter;
  });

  return (
    <section className="card">
      <h2 className="mb-4 text-xl font-semibold text-cyan-300 drop-shadow-[0_0_8px_rgba(34,211,238,0.4)]">
        Detection History
      </h2>

      <div className="mb-4 flex flex-wrap gap-2">
        {RISK_FILTERS.map((level) => (
          <button
            key={level}
            onClick={() => setRiskFilter(level)}
            className={`rounded-lg border px-3 py-1 text-xs font-semibold transition ${
              riskFilter === level
                ? "border-cyan-300/70 bg-cyan-400/90 text-slate-950 shadow-[0_0_14px_rgba(34,211,238,0.45)]"
                : "border-fuchsia-400/35 bg-slate-900/80 text-slate-200 hover:border-cyan-400/50"
            }`}
          >
            {level}
          </button>
        ))}
      </div>

      {loading && <p className="text-cyan-200">Loading history...</p>}
      {error && <p className="text-rose-400">{error}</p>}

      {!loading && !error && (
        <div className="overflow-x-auto">
          <table className="min-w-full border-collapse text-sm">
            <thead>
              <tr className="border-b border-cyan-400/30 text-left text-cyan-100">
                <th className="p-2">Type</th>
                <th className="p-2">Filename</th>
                <th className="p-2">Prediction</th>
                <th className="p-2">Confidence</th>
                <th className="p-2">Time</th>
                <th className="p-2">Java Summary</th>
                <th className="p-2">Date</th>
              </tr>
            </thead>
            <tbody>
              {filteredItems.map((row) => (
                <tr key={row.id} className="border-b border-fuchsia-400/20 text-slate-200">
                  <td className="p-2 capitalize">{row.media_type}</td>
                  <td className="p-2">{row.filename}</td>
                  <td className={`p-2 font-semibold ${row.prediction === "Fake" ? "text-rose-400" : "text-emerald-400"}`}>
                    {row.prediction}
                  </td>
                  <td className="p-2">{row.confidence}%</td>
                  <td className="p-2">{row.processing_time}</td>
                  <td className="p-2">
                    {row.details?.java_summary
                      ? `${row.details.java_summary.verdict} • ${row.details.java_summary.risk_level}`
                      : "N/A"}
                  </td>
                  <td className="p-2">{new Date(row.created_at).toLocaleString()}</td>
                </tr>
              ))}
              {filteredItems.length === 0 && (
                <tr>
                  <td className="p-3 text-cyan-200/70" colSpan={7}>
                    No detection history for selected risk filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
