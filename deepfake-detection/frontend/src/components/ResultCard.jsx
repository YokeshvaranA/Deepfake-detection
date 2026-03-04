import ProbabilityChart from "./charts/ProbabilityChart";
import JavaSummaryCard from "./JavaSummaryCard";

export default function ResultCard({ result, apiBase }) {
  const prediction = result?.prediction || "Unknown";
  const confidence =
    result?.confidence !== undefined && result?.confidence !== null
      ? Number(result.confidence).toFixed(2)
      : "0.00";
  const processingTime = result?.processing_time || "N/A";
  const confidenceClass =
    prediction === "Fake"
      ? "text-rose-400"
      : prediction === "Uncertain"
        ? "text-amber-300"
        : "text-emerald-400";

  return (
    <section className="card space-y-4">
      <h2 className="text-xl font-semibold text-cyan-300 drop-shadow-[0_0_8px_rgba(34,211,238,0.4)]">
        Detection Result
      </h2>

      <div className="grid gap-3 sm:grid-cols-3">
        <div className="cyber-chip p-3">
          <p className="text-xs text-fuchsia-200/80">Prediction</p>
          <p className={`text-lg font-bold ${confidenceClass}`}>{prediction}</p>
        </div>
        <div className="cyber-chip p-3">
          <p className="text-xs text-fuchsia-200/80">Confidence</p>
          <p className="text-lg font-bold">{confidence}%</p>
        </div>
        <div className="cyber-chip p-3">
          <p className="text-xs text-fuchsia-200/80">Processing Time</p>
          <p className="text-lg font-bold">{processingTime}</p>
        </div>
      </div>

      {result.probabilities && <ProbabilityChart probabilities={result.probabilities} />}

      {result.probabilities && prediction !== "Uncertain" && (
        <JavaSummaryCard probabilities={result.probabilities} apiBase={apiBase} />
      )}

      {result.gradcam_url && (
        <div>
          <p className="mb-2 text-sm text-cyan-200">Grad-CAM Explainability</p>
          <img
            src={`${apiBase}${result.gradcam_url}`}
            alt="GradCAM"
            className="max-h-72 rounded-lg border border-cyan-400/40 shadow-[0_0_14px_rgba(34,211,238,0.2)]"
          />
        </div>
      )}
    </section>
  );
}
