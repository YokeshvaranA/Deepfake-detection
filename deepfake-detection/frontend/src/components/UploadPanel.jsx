import { useMemo, useRef, useState } from "react";

const ACCEPT_MAP = {
  Image: "image/*",
  Video: "video/*",
  Audio: "audio/*",
};

export default function UploadPanel({ mediaType, file, onFileSelected }) {
  const inputRef = useRef(null);
  const [dragging, setDragging] = useState(false);

  const previewUrl = useMemo(() => {
    if (!file) return "";
    return URL.createObjectURL(file);
  }, [file]);

  const acceptType = ACCEPT_MAP[mediaType] || "*/*";

  const selectFile = (selected) => {
    if (!selected) return;
    onFileSelected(selected);
  };

  return (
    <div className="space-y-4">
      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          selectFile(event.dataTransfer.files?.[0]);
        }}
        onClick={() => inputRef.current?.click()}
        className={`cursor-pointer rounded-xl border-2 border-dashed p-8 text-center transition ${
          dragging
            ? "border-cyan-300 bg-cyan-950/20 shadow-[0_0_18px_rgba(34,211,238,0.35)]"
            : "border-fuchsia-400/30 bg-slate-900/70 hover:border-cyan-400/45"
        }`}
      >
        <p className="font-medium text-cyan-100">Drag and drop {mediaType.toLowerCase()} file here</p>
        <p className="mt-1 text-sm text-fuchsia-200/70">or click to browse</p>
        <input
          ref={inputRef}
          type="file"
          accept={acceptType}
          className="hidden"
          onChange={(event) => selectFile(event.target.files?.[0])}
        />
      </div>

      {file && (
        <div className="rounded-xl border border-cyan-400/30 bg-slate-900/70 p-4 shadow-[0_0_14px_rgba(34,211,238,0.2)]">
          <p className="mb-3 text-sm text-cyan-100">Selected: {file.name}</p>

          {mediaType === "Image" && <img src={previewUrl} alt="Preview" className="max-h-56 rounded-lg" />}

          {mediaType === "Video" && (
            <video controls className="max-h-56 rounded-lg">
              <source src={previewUrl} />
            </video>
          )}

          {mediaType === "Audio" && (
            <audio controls className="w-full">
              <source src={previewUrl} />
            </audio>
          )}
        </div>
      )}
    </div>
  );
}
