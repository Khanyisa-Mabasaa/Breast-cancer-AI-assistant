const form = document.querySelector("#predictionForm");
const uploadForm = document.querySelector("#uploadForm");
const resultBox = document.querySelector("#resultBox");
const loading = document.querySelector("#loading");
const fillSampleBtn = document.querySelector("#fillSampleBtn");
const chatForm = document.querySelector("#chatForm");
const chatMessages = document.querySelector("#chatMessages");

function setLoading(isLoading) {
  loading.classList.toggle("hidden", !isLoading);
}

function renderResults(payload) {
  const results = payload.results || [];
  if (!results.length) {
    resultBox.innerHTML = "<div class='empty-state'>No prediction rows were returned.</div>";
    return;
  }

  const first = results[0];
  const accuracy = payload.metrics?.accuracy;
  const extraRows = results.length > 1 ? `<p>${results.length} rows predicted from the CSV. Showing the first row here.</p>` : "";
  resultBox.innerHTML = `
    <div class="result-card">
      <div class="result-title">
        <span>${first.prediction}</span>
        <span>${Math.round(first.confidence * 1000) / 10}%</span>
      </div>
      <div class="confidence-bar"><span style="width:${Math.round(first.confidence * 100)}%"></span></div>
      <p>Benign probability: ${Math.round(first.probability_benign * 1000) / 10}%</p>
      <p>Malignant probability: ${Math.round(first.probability_malignant * 1000) / 10}%</p>
      ${accuracy ? `<p>Saved test accuracy: ${Math.round(accuracy * 1000) / 10}%</p>` : ""}
      ${extraRows}
      <p>${payload.disclaimer}</p>
    </div>
  `;
}

function renderError(message) {
  resultBox.innerHTML = `<div class="result-card"><strong>Could not complete request</strong><p>${message}</p></div>`;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  setLoading(true);
  const payload = Object.fromEntries(new FormData(form).entries());
  Object.keys(payload).forEach((key) => {
    payload[key] = Number(payload[key]);
  });

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Prediction failed.");
    renderResults(data);
  } catch (error) {
    renderError(error.message);
  } finally {
    setLoading(false);
  }
});

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  setLoading(true);
  const file = document.querySelector("#csvFile").files[0];
  const payload = new FormData();
  payload.append("file", file);

  try {
    const response = await fetch("/upload", {
      method: "POST",
      body: payload,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Upload failed.");
    renderResults(data);
  } catch (error) {
    renderError(error.message);
  } finally {
    setLoading(false);
  }
});

fillSampleBtn.addEventListener("click", () => {
  for (const [feature, value] of Object.entries(window.FEATURE_DEFAULTS || {})) {
    const input = form.elements.namedItem(feature);
    if (input) input.value = value;
  }
});

function addChatMessage(text, className) {
  const div = document.createElement("div");
  div.className = className;
  div.textContent = text;
  chatMessages.appendChild(div);
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const input = document.querySelector("#chatQuestion");
  const question = input.value.trim();
  if (!question) return;

  addChatMessage(question, "user-message");
  input.value = "";
  addChatMessage("Thinking...", "assistant-message");
  const pending = chatMessages.lastElementChild;

  try {
    const payload = new FormData();
    payload.append("question", question);
    const response = await fetch("/chat", {
      method: "POST",
      body: payload,
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Chat failed.");
    pending.textContent = data.answer;
  } catch (error) {
    pending.textContent = error.message;
  }
});
