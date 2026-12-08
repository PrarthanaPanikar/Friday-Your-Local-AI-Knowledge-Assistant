/**
 * Polls GET /health every 30 seconds and exposes the current status.
 * Returns 'unreachable' if the fetch throws (network error, timeout).
 */

import { useEffect, useState, useCallback } from 'react';
import { fetchHealth } from '../api/client';
import type { HealthResponse, HealthStatus } from '../types/api';

const POLL_INTERVAL_MS = 30_000;

export interface UseHealthResult {
  status: HealthStatus;
  detail: HealthResponse | null;
  refresh: () => void;
}

export function useHealth(): UseHealthResult {
  const [status, setStatus] = useState<HealthStatus>('checking');
  const [detail, setDetail] = useState<HealthResponse | null>(null);

  const check = useCallback(async () => {
    setStatus('checking');
    try {
      const data = await fetchHealth();
      setDetail(data);
      setStatus(data.status === 'ok' ? 'ok' : 'degraded');
    } catch {
      setDetail(null);
      setStatus('unreachable');
    }
  }, []);

  useEffect(() => {
    void check();
    const id = setInterval(() => void check(), POLL_INTERVAL_MS);
    return () => clearInterval(id);
  }, [check]);

  return { status, detail, refresh: check };
}
