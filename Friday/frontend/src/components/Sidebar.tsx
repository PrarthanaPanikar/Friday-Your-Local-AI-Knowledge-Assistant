/**
 * Left sidebar with the app logo, new-chat button, and health status.
 */

import React from 'react';
import { StatusBadge } from './StatusBadge';
import type { HealthStatus, HealthResponse } from '../types/api';

interface Props {
  healthStatus: HealthStatus;
  healthDetail: HealthResponse | null;
  onNewChat: () => void;
  onRefreshHealth: () => void;
  isOpen: boolean;
  onClose: () => void;
}

export const Sidebar: React.FC<Props> = ({
  healthStatus,
  healthDetail,
  onNewChat,
  onRefreshHealth,
  isOpen,
  onClose,
}) => {
  return (
    <>
      {/* Mobile overlay */}
      {isOpen && (
        <div
          className="fixed inset-0 bg-black/50 z-20 md:hidden"
          onClick={onClose}
        />
      )}

      {/* Sidebar panel */}
      <aside
        className={`
          fixed md:static inset-y-0 left-0 z-30
          flex flex-col w-64 h-full
          bg-surface-raised border-r border-surface-border
          transform transition-transform duration-200
          ${isOpen ? 'translate-x-0' : '-translate-x-full md:translate-x-0'}
        `}
      >
        {/* Logo */}
        <div className="flex items-center gap-3 px-4 py-5 border-b border-surface-border">
          <div className="w-8 h-8 rounded-lg bg-accent/20 border border-accent/40 flex items-center justify-center">
            <span className="text-accent font-bold text-sm">F</span>
          </div>
          <div>
            <p className="text-white font-semibold text-sm">Friday</p>
            <p className="text-muted text-xs">AI Assistant</p>
          </div>
        </div>

        {/* New chat */}
        <div className="p-3">
          <button
            onClick={() => { onNewChat(); onClose(); }}
            className="w-full flex items-center gap-2 px-3 py-2.5 rounded-lg border border-surface-border hover:border-accent/50 hover:bg-surface-card text-white text-sm transition-colors"
          >
            <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M12 5v14M5 12h14" strokeLinecap="round" />
            </svg>
            New chat
          </button>
        </div>

        {/* Spacer */}
        <div className="flex-1" />

        {/* Health panel */}
        <div className="p-4 border-t border-surface-border">
          <p className="text-xs text-muted uppercase tracking-wide mb-2 font-medium">Backend</p>
          <StatusBadge status={healthStatus} onClick={onRefreshHealth} />

          {healthDetail && (
            <div className="mt-3 space-y-1.5">
              <HealthRow
                label="Ollama"
                ok={healthDetail.ollama.available}
                detail={healthDetail.ollama.model_ready ? 'Model ready' : 'Model not ready'}
              />
              <HealthRow
                label="RAG index"
                ok={healthDetail.rag.available}
                detail={`${healthDetail.rag.indexed_chunks} chunks`}
              />
              {healthDetail.ollama.models.length > 0 && (
                <p className="text-xs text-muted/60 font-mono pt-1">
                  {healthDetail.ollama.models[0]}
                </p>
              )}
            </div>
          )}
        </div>
      </aside>
    </>
  );
};

const HealthRow: React.FC<{ label: string; ok: boolean; detail: string }> = ({ label, ok, detail }) => (
  <div className="flex items-center justify-between text-xs">
    <span className="text-muted">{label}</span>
    <span className={ok ? 'text-green-400' : 'text-orange-400'}>{detail}</span>
  </div>
);
