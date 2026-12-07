import { PhoneMic } from "./phone-mic.js";
import { readResume } from "./resume.js";

const $ = (id) => document.getElementById(id);
const phases = {
  idle: "Ready to start",
  preparing: "Preparing your interview…",
  greeting: "Getting started…",
  asking: "HR-D2 is speaking",
  listening: "Listening…",
  acknowledging: "Considering your answer…",
  paused: "Paused",
  closing: "Preparing your feedback…",
  done: "Your interview is complete",
};
const lastSession = "hrd2-session";
const controls = "hrd2-answer-controls";
const operatorPhases = {
  repeat: ["asking", "listening"],
  pause: ["asking", "listening", "acknowledging"],
  resume: ["paused"],
  skip: ["asking", "listening", "acknowledging"],
  end: ["greeting", "asking", "listening", "acknowledging", "paused"],
  reset: Object.keys(phases).filter((name) => name !== "idle"),
};
const operatorButtons = document.querySelectorAll("[data-op]");
let sessionId = localStorage.getItem(lastSession) || "";
let saved = JSON.parse(sessionStorage.getItem(controls) || "null");
let screen = "setup";
let phase = "idle";
let online = false;
let starting = false;
let importing = false;
let openingMic = false;
let finishing = false;
let answerOptionsEdited = false;
let phone = null;
let capture = null;

function message(id, text) {
  const element = $(id);
  element.textContent = text;
  element.hidden = !text;
}

function show(next) {
  screen = next;
  for (const id of ["setup", "session", "feedback"]) $(id).hidden = id !== next;
  window.scrollTo(0, 0);
  const heading = $(next).querySelector("h1");
  heading.tabIndex = -1;
  heading.focus({ preventScroll: true });
  render();
}

function render() {
  const automatic = $("auto-continue").checked;
  $("silence-row").hidden = !automatic;
  $("silence").disabled = !automatic;
  $("manual-hint").hidden = automatic;
  $("import-pdf").disabled = importing;
  $("select-mic").disabled = openingMic;
  $("select-mic").textContent = phone ? "Use robot mic" : "Use phone mic";
  $("start").disabled = starting || importing || openingMic || !online;
  $("start").textContent = starting ? "Starting…" : "Start interview";

  const phoneSession = saved?.audioSource === "phone";
  const recording = screen === "session" && online && phase === "listening" && capture?.active;
  const manual = saved?.autoContinue === false;
  $("finish").hidden = phase !== "listening" || !manual;
  $("finish").disabled = !recording || finishing || (phoneSession && !phone?.connected);
  $("finish").textContent = finishing ? "Submitting…" : "Continue";
  $("reconnect-mic").hidden = !phoneSession || phone?.connected || ["done", "idle"].includes(phase);
  $("reconnect-mic").disabled = openingMic;
  message("audio-status", phoneSession && !["done", "idle"].includes(phase)
    ? phone?.connected
      ? recording ? "Using your phone microphone." : "Phone microphone connected."
      : "Connect your phone microphone to answer."
    : "");
  let phaseText = phases[phase] || phases.idle;
  if (phase === "listening" && capture) {
    if (!capture.active) phaseText = "Transcribing your answer…";
    else if (capture.limit_reached) phaseText = "Recording limit reached. Tap Continue.";
  }
  $("phase").textContent = phaseText;
  phone?.setTurn(recording && phone?.connected && phoneSession && !capture.limit_reached
    ? capture.turn_id : 0);

  for (const button of operatorButtons) {
    button.disabled = !online || !operatorPhases[button.dataset.op].includes(phase);
  }
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("The robot is unreachable. Check your Wi-Fi connection and try again.");
  }
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({}));
    throw new Error(typeof detail === "string" ? detail : "Something went wrong. Try again.");
  }
  return response.status === 204 ? null : response.json();
}

$("auto-continue").onchange = () => {
  answerOptionsEdited = true;
  render();
};
$("silence").oninput = () => { answerOptionsEdited = true; };
$("import-pdf").onclick = () => $("pdf").click();
$("pdf").onchange = async () => {
  const [file] = $("pdf").files;
  $("pdf").value = "";
  if (!file) return;
  importing = true;
  $("resume").readOnly = true;
  message("pdf-status", "Reading PDF…");
  render();
  try {
    const result = await readResume(file, $("resume").maxLength);
    $("resume").value = result.text;
    message("pdf-status", result.truncated
      ? "Imported the first 20,000 characters. Review the text below."
      : "Text imported. You can edit it before starting.");
  } catch (error) {
    message("pdf-status", error.message || "Could not read this PDF. Paste the résumé text instead.");
  } finally {
    importing = false;
    $("resume").readOnly = false;
    render();
  }
};

async function openPhoneMic(errorId) {
  openingMic = true;
  message(errorId, "");
  render();
  const mic = new PhoneMic();
  try {
    await mic.open();
    phone?.close();
    phone = mic;
    return true;
  } catch (error) {
    message(errorId, error.name === "NotAllowedError"
      ? "Microphone access was denied. Allow it in your browser settings and try again."
      : error.message || "Could not open the phone microphone.");
    return false;
  } finally {
    openingMic = false;
    render();
  }
}

function closePhoneMic() {
  phone?.close();
  phone = null;
  message("mic-status", "Using the robot’s microphone.");
}

$("select-mic").onclick = async () => {
  if (phone) closePhoneMic();
  else if (await openPhoneMic("mic-status")) {
    message("mic-status", "Phone microphone selected.");
  }
  render();
};

function connectPhone() {
  phone.connect(sessionId, saved.key, (connected) => {
    if (!connected) {
      finishing = false;
      message("session-error", "Phone microphone disconnected. Reconnect to keep answering.");
    } else message("session-error", "");
    render();
  }, (result) => {
    if (!result.accepted && capture?.turn_id === result.turn_id && capture.active) {
      finishing = false;
      message("session-error", "This answer is no longer recording.");
      render();
    }
  });
}

$("reconnect-mic").onclick = async () => {
  if (await openPhoneMic("session-error")) connectPhone();
};

$("intake").onsubmit = async (event) => {
  event.preventDefault();
  if (starting || importing || openingMic) return;
  starting = true;
  message("start-error", "");
  render();
  const autoContinue = $("auto-continue").checked;
  const audioSource = phone ? "phone" : "robot";
  const settings = {
    role: $("role").value,
    question_count: Number($("count").value),
    tone: $("tone").value,
    followups_per_question: Number($("followups").value),
    reasoning: $("reasoning").checked,
    strictness: $("strictness").value,
    auto_continue: autoContinue,
    audio_source: audioSource,
  };
  if (autoContinue) settings.answer_silence_s = $("silence").valueAsNumber;
  try {
    const response = await request("/api/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: $("name").value, resume_text: $("resume").value, settings }),
    });
    sessionId = response.session_id;
    saved = { sessionId, key: response.answer_key, autoContinue, audioSource };
    localStorage.setItem(lastSession, sessionId);
    sessionStorage.setItem(controls, JSON.stringify(saved));
    capture = null;
    finishing = false;
    phase = "preparing";
    message("robot-line", "");
    message("session-error", "");
    $("transcript").hidden = true;
    $("transcript").open = false;
    $("transcript-lines").replaceChildren();
    show("session");
    if (phone) connectPhone();
    getStatus();
  } catch (error) {
    message("start-error", error.message);
  } finally {
    starting = false;
    render();
  }
};

$("finish").onclick = async () => {
  if (finishing || !capture?.active || !saved) return;
  const turnId = capture.turn_id;
  finishing = true;
  message("session-error", "");
  render();
  try {
    if (capture.audio_source === "phone") {
      if (!phone?.connected) throw new Error("Reconnect your phone microphone and try again.");
      phone.finish(turnId);
      return;
    }
    await request(`/api/session/${encodeURIComponent(sessionId)}/answer/${turnId}/finish`, {
      method: "POST",
      headers: { "X-Answer-Key": saved.key },
    });
  } catch (error) {
    if (capture?.turn_id === turnId && capture.active) {
      finishing = false;
      message("session-error", error.message);
      render();
    }
  }
};

for (const button of operatorButtons) {
  button.onclick = async () => {
    try {
      message("session-error", "");
      await request("/api/operator/" + button.dataset.op, { method: "POST" });
    } catch (error) {
      message("session-error", error.message);
    }
  };
}

function append(parent, tag, text, className) {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  parent.append(element);
  return element;
}

function recordLine(who, text) {
  const line = append($("transcript-lines"), "p", "");
  append(line, "strong", who + " ");
  line.append(text);
  $("transcript").hidden = false;
}

function drawReport(report) {
  const root = $("report");
  root.replaceChildren();
  append(root, "h2", report.headline);
  for (const [title, items] of [
    ["What went well", report.coaching_strengths?.length ? report.coaching_strengths : report.strengths],
    ["What to work on", report.coaching_improvements?.length ? report.coaching_improvements : report.improvements],
  ]) {
    if (!items?.length) continue;
    const group = append(root, "div", "", "report-group");
    append(group, "h3", title);
    const list = append(group, "ul", "");
    for (const item of items) append(list, "li", item);
  }
  const metrics = [
    ["Average answer", report.avg_answer_s, "s"],
    ["Thinking time", report.avg_thinking_s, "s"],
    ["Pace", report.avg_wpm, "words/min"],
    ["Filler words", report.fillers_per_min, "per min"],
  ].filter(([, value]) => value != null);
  if (metrics.length) {
    const group = append(root, "div", "", "report-group");
    append(group, "h3", "Delivery");
    const list = append(group, "dl", "", "metrics");
    for (const [label, value, unit] of metrics) {
      const stat = append(list, "div", "", "metric");
      append(stat, "dt", label);
      append(stat, "dd", `${Math.round(value * 10) / 10} ${unit}`);
    }
  }
  if (report.turns?.length) {
    const turns = append(root, "div", "", "turns report-group");
    append(turns, "h3", "Review your answers");
    for (const turn of report.turns) {
      const detail = append(turns, "details", "");
      append(detail, "summary", turn.prompt);
      append(detail, "p", turn.answer_text ?? "No answer recorded.", "muted");
    }
  }
}

async function showReport(id) {
  try {
    const { report } = await request("/api/report/" + encodeURIComponent(id));
    if (id !== sessionId || (screen === "setup" && !saved)) return;
    closePhoneMic();
    drawReport(report);
    message("report-error", "");
    $("delete").hidden = false;
    show("feedback");
  } catch (error) {
    if (screen === "session" && phase === "done") message("session-error", error.message);
  }
}

$("delete").onclick = async () => {
  const button = $("delete");
  button.disabled = true;
  try {
    await request("/api/session/" + encodeURIComponent(sessionId), { method: "DELETE" });
    forgetSession();
    $("report").textContent = "Session deleted.";
    message("report-error", "");
    button.hidden = true;
  } catch (error) {
    message("report-error", error.message);
  } finally {
    button.disabled = false;
  }
};

function forgetSession() {
  localStorage.removeItem(lastSession);
  sessionStorage.removeItem(controls);
  saved = capture = null;
  sessionId = "";
  phase = "idle";
}

$("new-session").onclick = () => {
  forgetSession();
  for (const id of ["name", "role", "resume"]) $(id).value = "";
  message("pdf-status", "");
  show("setup");
};

function updatePhase(next) {
  phase = next;
  if (phase !== "listening") capture = null;
  if (next === "idle" && screen === "session") {
    closePhoneMic();
    forgetSession();
    show("setup");
  } else if (next === "done" && screen === "session") {
    closePhoneMic();
    showReport(sessionId);
  }
  render();
}

function updateCapture(event) {
  if (event.session_id !== sessionId) return;
  if (!capture || capture.turn_id !== event.turn_id || !event.active) finishing = false;
  capture = event;
  render();
}

function connectEvents() {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(`${scheme}//${location.host}/api/events`);
  socket.onopen = () => {
    online = true;
    $("connection").dataset.ready = "true";
    $("connection").textContent = "Robot connected";
    getStatus();
    render();
  };
  socket.onmessage = ({ data }) => {
    const event = JSON.parse(data);
    if (screen !== "session") return;
    if (event.type === "phase") updatePhase(event.phase);
    else if (event.type === "robot") {
      message("robot-line", event.text);
      recordLine("HR-D2", event.text);
    } else if (event.type === "answer") recordLine("You", event.text);
    else if (event.type === "capture") updateCapture(event);
    else if (event.type === "report" && event.session_id === sessionId && phase === "done") {
      showReport(sessionId);
    }
  };
  socket.onclose = () => {
    online = false;
    $("connection").dataset.ready = "false";
    $("connection").textContent = "Reconnecting…";
    render();
    window.setTimeout(connectEvents, 1500);
  };
}

let initialized = false;
async function getStatus() {
  try {
    const status = await request("/api/status");
    if (!initialized && !answerOptionsEdited) {
      $("silence").value = status.answer_silence_s;
      $("auto-continue").checked = status.auto_continue;
      initialized = true;
    }
    if (screen === "session" && status.session_id === sessionId) {
      updatePhase(status.phase);
      if (status.capture) updateCapture(status.capture);
    }
    render();
  } catch {
    render();
  }
}

if (saved?.sessionId === sessionId) {
  show("session");
  phase = "preparing";
} else if (sessionId) {
  saved = { sessionId };
  showReport(sessionId);
}
connectEvents();
render();
