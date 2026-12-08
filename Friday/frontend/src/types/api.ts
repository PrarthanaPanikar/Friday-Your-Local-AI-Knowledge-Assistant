// Types that mirror the FastAPI backend schemas exactly.

export interface SourceOut {
  file_name: string;
  file_type: string;
  pages: number[];
}

// Phase 7A: Retrieval transparency
export interface RetrievedChunkOut {
  chunk_id: string;
  text: string;
  rank: number;
  source: string;
  file_name: string;
  file_type: string;
  page: number | null;
  distance: number;
  similarity: number;
}

export interface SourceDetailOut {
  file_name: string;
  file_type: string;
  pages: number[];
  retrieved_chunk_count: number;
  source_share: number;
  chunk_ids: string[];
}

export interface RetrievalDetailsOut {
  retrieved_chunk_count: number;
  chunks: RetrievedChunkOut[];
  sources: SourceDetailOut[];
}

export interface ChatRequest {
  question: string;
}

export interface ChatResponse {
  answer: string;
  sources: SourceOut[];
  model: string;
  retrieval_details?: RetrievalDetailsOut;
}

export interface OllamaHealth {
  available: boolean;
  model_ready: boolean;
  models: string[];
}

export interface RagHealth {
  available: boolean;
  indexed_chunks: number;
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  ollama: OllamaHealth;
  rag: RagHealth;
}

// ---- Frontend-only types ------------------------------------------------

export type MessageRole = 'user' | 'assistant' | 'error';

export interface ChatMessage {
  id: string;
  role: MessageRole;
  content: string;
  sources?: SourceOut[];
  model?: string;
  retrieval_details?: RetrievalDetailsOut;
  timestamp: Date;
}

export type HealthStatus = 'checking' | 'ok' | 'degraded' | 'unreachable';

export interface ApiError {
  status: number;
  message: string;
}
