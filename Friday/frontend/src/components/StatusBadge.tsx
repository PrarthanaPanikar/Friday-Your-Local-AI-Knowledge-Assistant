/**
 * Shows a coloured dot + label for the backend health status.
 */

import React from 'react';
import type { HealthStatus } from '../types/api';

interface Props {
  status: HealthStatus;
  onClick?: () => void;
}

const CONFIG: Record<HealthStatus, { dot: string; label: string }> = {
  checking:   { dot: 'bg-yellow-400 animate-pulse', label: 'Checkingâ€¦' },
  ok:         { dot: 'bg-green-400',                label: 'Connected' },
  degraded:   { dot: 'bg-orange-400',               label: 'Degraded' },
  unreachable:{ dot: 'bg-red-500',                  label: 'Unreachable' },
};

export const StatusBadge: React.FC<Props> = ({ status, onClick }) => {
  const { dot, label } = CONFIG[status];
  return (
    <button
      onClick={onClick}
      title="Click to refresh backend status"
      className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-surface-raised border border-surface-border hover:border-accent transition-colors text-sm text-muted hover:text-white"
    >
      <span className={`w-2 h-2 rounded-full ${dot}`} />
      <span>{label}</span>
    </button>
  );
};
