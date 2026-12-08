/**
 * Typed API client for the Friday FastAPI backend.
 *
 * Base URL is read from VITE_API_BASE_URL (set in .env).
 * Falls back to http://localhost:8000 so the app works without a .env file.
 */

import type { ChatRequest, ChatResponse, HealthResponse } from '../types/api';

const BASE_URL = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? 'http://localhost:8000';

/** Map HTTP status codes to user-facing messages. */
function errorMessage(status: number, detail?: string): string {
  if (detail) return detail;
  switch (status) {
    case 422: return 'Your question was invalid. Please check the input and try again.';
    case 500: return 'An unexpected server error occurred. Please try again.';
    case 502: return 'Document retrieval failed. The knowledge base may be unavailable.';
    case 503: return 'The Ollama service is unreachable. Make sure Ollama is running and the model is pulled.';
    default:  return `Request failed with status ${status}.`;
  }
}

/** Raise a structured error from a non-OK response. */
async function handleError(res: Response): Promise<never> {
  let detail: string | undefined;
  try {
    const body = await res.json() as { detail?: string | { msg: string }[] };
    if (typeof body.detail === 'string') {
      detail = body.detail;
    } else if (Array.isArray(body.detail)) {
      // Pydantic 422 validation errors â€” join all messages.
      detail = body.detail.map((d) => d.msg).join('; ');
    }
  } catch {
    // Response body was not JSON; leave detail undefined.
  }
  const err = new Error(errorMessage(res.status, detail));
  (err as Error & { status: number }).status = res.status;
  throw err;
}

/** GET /health */
export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${BASE_URL}/health`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal: AbortSignal.timeout(5000),
  });
  if (!res.ok) await handleError(res);
  return res.json() as Promise<HealthResponse>;
}

/** POST /api/chat */
export async function sendMessage(request: ChatRequest): Promise<ChatResponse> {
  const res = await fetch(`${BASE_URL}/api/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(request),
  });
  if (!res.ok) await handleError(res);
  return res.json() as Promise<ChatResponse>;
}
