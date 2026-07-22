// ---------------------------------------------------------------
// Tab switching
// ---------------------------------------------------------------
const tabButtons = document.querySelectorAll(".tab-btn");
const panels = document.querySelectorAll(".panel");

tabButtons.forEach(btn => {
  btn.addEventListener("click", () => {
    tabButtons.forEach(b => b.classList.remove("active"));
    panels.forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`${btn.dataset.tab}-panel`).classList.add("active");
    stopWebcam(); // stop camera if switching away
  });
});

// ---------------------------------------------------------------
// Shared UI helpers
// ---------------------------------------------------------------
const resultsSection = document.getElementById("results");
const resultImage = document.getElementById("resultImage");
const detectionsList = document.getElementById("detectionsList");
const suggestionsList = document.getElementById("suggestionsList");
const disclaimerText = document.getElementById("disclaimerText");
const loadingBox = document.getElementById("loading");
const errorBox = document.getElementById("errorBox");

function showLoading(show) {
  loadingBox.hidden = !show;
  if (show) {
    resultsSection.hidden = true;
    errorBox.hidden = true;
  }
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.hidden = false;
}

function renderResults(data) {
  resultImage.src = data.annotated_image;
  disclaimerText.textContent = data.disclaimer;

  detectionsList.innerHTML = "";
  if (data.detections && data.detections.length > 0) {
    const heading = document.createElement("h3");
    heading.style.fontFamily = "'Space Grotesk', sans-serif";
    heading.style.fontSize = "0.95rem";
    heading.style.margin = "0 0 0.5rem";
    heading.textContent = "Detections";
    detectionsList.appendChild(heading);

    data.detections.forEach(d => {
      const item = document.createElement("div");
      item.className = "detection-item";
      item.innerHTML = `<span>${d.class_name}</span><span class="conf">${d.confidence}%</span>`;
      detectionsList.appendChild(item);
    });
  } else {
    const msg = document.createElement("div");
    msg.className = "no-detection-msg";
    msg.textContent = data.message || "No fracture detected.";
    detectionsList.appendChild(msg);
  }

  suggestionsList.innerHTML = "";
  (data.suggestions || []).forEach(s => {
    const card = document.createElement("div");
    card.className = "suggestion-card";

    const careItems = (s.immediate_care || []).map(i => `<li>${i}</li>`).join("");
    const exerciseItems = (s.exercises || []).map(i => `<li>${i}</li>`).join("");

    card.innerHTML = `
      <h3>${s.class_name}</h3>
      <p>${s.summary}</p>
      <span class="label">Immediate care</span>
      <ul>${careItems}</ul>
      <span class="label">Typical treatment</span>
      <p>${s.treatment}</p>
      <span class="label">Suggested exercises (once cleared by a doctor)</span>
      <ul>${exerciseItems}</ul>
    `;
    suggestionsList.appendChild(card);
  });

  resultsSection.hidden = false;
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

// ---------------------------------------------------------------
// Upload flow
// ---------------------------------------------------------------
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("fileInput");
const uploadPreview = document.getElementById("uploadPreview");
const analyzeUploadBtn = document.getElementById("analyzeUploadBtn");
let selectedFile = null;

dropzone.addEventListener("click", () => fileInput.click());

dropzone.addEventListener("dragover", e => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", e => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length > 0) {
    handleFileSelect(e.dataTransfer.files[0]);
  }
});

fileInput.addEventListener("change", () => {
  if (fileInput.files.length > 0) handleFileSelect(fileInput.files[0]);
});

function handleFileSelect(file) {
  if (!file.type.startsWith("image/")) {
    showError("Please select a valid image file.");
    return;
  }
  selectedFile = file;
  uploadPreview.src = URL.createObjectURL(file);
  uploadPreview.hidden = false;
  analyzeUploadBtn.disabled = false;
}

analyzeUploadBtn.addEventListener("click", async () => {
  if (!selectedFile) return;
  showLoading(true);
  try {
    const formData = new FormData();
    formData.append("image", selectedFile);
    const res = await fetch("/predict/upload", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed.");
    renderResults(data);
  } catch (err) {
    showError(err.message);
  } finally {
    showLoading(false);
  }
});

// ---------------------------------------------------------------
// Webcam flow
// ---------------------------------------------------------------
const webcamVideo = document.getElementById("webcamVideo");
const webcamCanvas = document.getElementById("webcamCanvas");
const startWebcamBtn = document.getElementById("startWebcamBtn");
const captureBtn = document.getElementById("captureBtn");
const stopWebcamBtn = document.getElementById("stopWebcamBtn");
let webcamStream = null;

startWebcamBtn.addEventListener("click", async () => {
  try {
    webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
    webcamVideo.srcObject = webcamStream;
    startWebcamBtn.disabled = true;
    captureBtn.disabled = false;
    stopWebcamBtn.disabled = false;
  } catch (err) {
    showError("Could not access the camera: " + err.message);
  }
});

stopWebcamBtn.addEventListener("click", stopWebcam);

function stopWebcam() {
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  webcamVideo.srcObject = null;
  startWebcamBtn.disabled = false;
  captureBtn.disabled = true;
  stopWebcamBtn.disabled = true;
}

captureBtn.addEventListener("click", async () => {
  if (!webcamStream) return;

  webcamCanvas.width = webcamVideo.videoWidth;
  webcamCanvas.height = webcamVideo.videoHeight;
  const ctx = webcamCanvas.getContext("2d");
  ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);
  const dataUrl = webcamCanvas.toDataURL("image/jpeg", 0.9);

  showLoading(true);
  try {
    const res = await fetch("/predict/webcam", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: dataUrl }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Analysis failed.");
    renderResults(data);
  } catch (err) {
    showError(err.message);
  } finally {
    showLoading(false);
  }
});
