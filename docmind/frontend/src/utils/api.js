/**
 * api.js — Centralised API helpers for DocMind frontend.
 *
 * Set VITE_API_URL in frontend/.env.local to override the backend URL.
 */

export const apiBase =
  (typeof import.meta !== "undefined" && import.meta.env?.VITE_API_URL) ||
  "http://localhost:8000";

/** Upload a document. Backend auto-resets before indexing. */
export async function uploadDocument(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${apiBase}/api/upload`, { method: "POST", body: form });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Upload failed: ${res.status}`);
  }
  return res.json();
}

/**
 * Query the indexed document.
 * @param {string} query
 * @param {Array}  chatHistory  Prior turns: [{role, content}, ...]
 */
export async function queryDocument(query, chatHistory = []) {
  const res = await fetch(`${apiBase}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, chat_history: chatHistory }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Query failed: ${res.status}`);
  }
  return res.json();
}

/**
 * Explicitly reset the backend (clear index + active document).
 * Use POST — avoids CORS preflight issues that DELETE can trigger.
 */
export async function resetIndex() {
  const res = await fetch(`${apiBase}/api/reset`, { method: "POST" });
  if (!res.ok) throw new Error(`Reset failed: ${res.status}`);
  return res.json();
}

/**
 * Get current index status.
 * Returns: { indexed_chunks, has_documents, active_document, ready_for_upload, message }
 */
export async function getStatus() {
  const res = await fetch(`${apiBase}/api/status`);
  if (!res.ok) throw new Error(`Status check failed: ${res.status}`);
  return res.json();
}
