import {
  ArcElement,
  CategoryScale,
  Chart as ChartJS,
  Legend,
  LinearScale,
  BarElement,
  Tooltip,
} from "chart.js";
import { Bar } from "react-chartjs-2";

ChartJS.register(CategoryScale, LinearScale, BarElement, ArcElement, Tooltip, Legend);

export default function ProbabilityChart({ probabilities }) {
  const labels = Object.keys(probabilities);
  const values = Object.values(probabilities);

  const data = {
    labels,
    datasets: [
      {
        label: "Probability (%)",
        data: values,
        backgroundColor: ["rgba(34, 211, 238, 0.75)", "rgba(217, 70, 239, 0.75)"],
        borderColor: ["rgb(34, 211, 238)", "rgb(217, 70, 239)"],
        borderWidth: 1,
      },
    ],
  };

  const options = {
    responsive: true,
    plugins: {
      legend: { labels: { color: "#bae6fd" } },
    },
    scales: {
      x: { ticks: { color: "#bae6fd" }, grid: { color: "rgba(34,211,238,0.2)" } },
      y: {
        beginAtZero: true,
        max: 100,
        ticks: { color: "#bae6fd" },
        grid: { color: "rgba(217,70,239,0.2)" },
      },
    },
  };

  return (
    <div className="rounded-lg border border-cyan-400/30 bg-slate-900/70 p-4 shadow-[0_0_12px_rgba(34,211,238,0.18)]">
      <p className="mb-2 text-sm text-cyan-100">Prediction Probability Graph</p>
      <Bar data={data} options={options} />
    </div>
  );
}
