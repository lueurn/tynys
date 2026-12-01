// A small screening log kept only on this phone (localStorage).
//
// It stores the RESULT of each screening, never the audio, names or answers,
// so the health worker can count how many people were screened and referred
// (and a pilot study can export the numbers as CSV).

const KEY = "tynys.log.v1";
const MAX_ENTRIES = 2000;

export function loadLog() {
  try {
    const parsed = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];      // storage blocked or corrupted: start empty
  }
}

export function addToLog(entry) {
  try {
    const log = loadLog();
    log.push(entry);
    localStorage.setItem(KEY, JSON.stringify(log.slice(-MAX_ENTRIES)));
  } catch {
    /* private mode or storage full: the log is a convenience, not essential */
  }
}

export function clearLog() {
  try { localStorage.removeItem(KEY); } catch { /* nothing to do */ }
}

/** One entry per screening, built from a screening result. */
export function logEntry(result, modelVersion) {
  return {
    time: new Date().toISOString(),
    model_version: modelVersion,
    status: result.status,
    model: result.model || "",
    level: result.level || "",
    refer: result.refer === undefined ? "" : result.refer ? 1 : 0,
    risk_logit: typeof result.riskLogit === "number" ? Number(result.riskLogit.toFixed(4)) : "",
    n_coughs: result.nCoughs ?? "",
  };
}

export function logToCsv(log) {
  const columns = ["time", "model_version", "status", "model", "level", "refer", "risk_logit", "n_coughs"];
  const quote = (v) => {
    const s = String(v ?? "");
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  return [columns.join(","), ...log.map((row) => columns.map((c) => quote(row[c])).join(","))].join("\n") + "\n";
}
