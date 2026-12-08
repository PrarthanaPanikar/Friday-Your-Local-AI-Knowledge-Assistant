/**
 * Displays source document references below an assistant answer.
 */

import React from 'react';
import type { SourceOut } from '../types/api';

interface Props {
  sources: SourceOut[];
  model?: string;
}

function fileIcon(fileType: string): string {
  switch (fileType.toLowerCase()) {
    case 'pdf':  return 'ðŸ“„';
    case 'txt':  return 'ðŸ“';
    case 'md':   return 'ðŸ“‹';
    default:     return 'ðŸ“';
  }
}

export const SourceList: React.FC<Props> = ({ sources, model }) => {
  if (sources.length === 0 && !model) return null;

  return (
    <div className="mt-3 pt-3 border-t border-surface-border">
      {sources.length > 0 && (
        <>
          <p className="text-xs text-muted mb-2 font-medium uppercase tracking-wide">
            Sources
          </p>
          <ul className="flex flex-wrap gap-2">
            {sources.map((s, i) => (
              <li
                key={i}
                className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-surface border border-surface-border text-xs text-muted"
              >
                <span>{fileIcon(s.file_type)}</span>
                <span className="font-mono">{s.file_name}</span>
                {s.pages.length > 0 && (
                  <span className="text-muted/60">
                    p.{s.pages.join(', ')}
                  </span>
                )}
              </li>
            ))}
          </ul>
        </>
      )}
      {model && (
        <p className="mt-2 text-xs text-muted/60">
          Model: <span className="font-mono">{model}</span>
        </p>
      )}
    </div>
  );
};
