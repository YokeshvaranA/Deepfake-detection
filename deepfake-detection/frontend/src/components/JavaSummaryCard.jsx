import { useEffect, useMemo, useState } from "react";

export default function JavaSummaryCard({ probabilities, apiBase }) {
  const [summary, setSummary] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const payload = useMemo(() => {
    if (!probabilities) return null;
    const realProbability = Number(probabilities.Real ?? 0);
    const fakeProbability = Number(probabilities.Fake ?? 0);
    return {
      real_probability: realProbability,
      fake_probability: fakeProbability,
    };
  }, [probabilities]);

  useEffect(() => {
    if (!payload) return;

    const fetchJavaSummary = async () => {
      try {
        setLoading(true);
        setError("");
        setSummary(null);

        const response = await fetch(`${apiBase}/java/summary`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });

        const json = await response.json();
        if (!response.ok) {
          throw new Error(json.error || "Failed to get Java summary");
        }

        setSummary(json);
      } catch (requestError) {
        setError(requestError.message || "Failed to get Java summary");
      } finally {
        setLoading(false);
      }
    };

    fetchJavaSummary();
  }, [apiBase, payload]);

  return (
    <div className="rounded-lg border border-fuchsia-400/35 bg-slate-900/70 p-4 shadow-[0_0_12px_rgba(217,70,239,0.2)]">
      <p className="mb-2 text-sm text-fuchsia-200">Java Summary (Risk Engine)</p>

      {loading && <p className="text-cyan-100">Computing Java summary...</p>}
      {error && <p className="text-rose-400">{error}</p>}

      {summary && !loading && !error && (
        <div className="grid gap-3 sm:grid-cols-3">
          <div className="cyber-chip p-3">
            <p className="text-xs text-fuchsia-200/80">Verdict</p>
            <p className="text-lg font-bold text-cyan-200">{summary.verdict}</p>
          </div>
          <div className="cyber-chip p-3">
            <p className="text-xs text-fuchsia-200/80">Confidence</p>
            <p className="text-lg font-bold text-cyan-200">{summary.confidence}%</p>
          </div>
          <div className="cyber-chip p-3">
            <p className="text-xs text-fuchsia-200/80">Risk Level</p>
            <p className="text-lg font-bold text-cyan-200">{summary.risk_level}</p>
          </div>
        </div>
      )}
    </div>
  );
}
