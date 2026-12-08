/**
 * Phase 7A: Retrieval Details Panel
 *
 * Displays retrieved chunks and source-level retrieval summary below an
 * assistant response. Users can expand to see individual chunk text and
 * retrieval scores.
 */

import React, { useState } from 'react';
import type { RetrievalDetailsOut, RetrievedChunkOut, SourceDetailOut } from '../types/api';

interface Props {
  details: RetrievalDetailsOut;
}

function fileIcon(fileType: string): string {
  switch (fileType.toLowerCase()) {
    case 'pdf':  return 'ðŸ“„';
    case 'txt':  return 'ðŸ“';
    case 'md':   return 'ðŸ“‹';
    case 'docx': return 'ðŸ“˜';
    default:     return 'ðŸ“';
  }
}

/**
 * Formats similarity value with context. Similarity ranges from -1 to 1,
 * where higher values indicate more relevant (less distant) chunks.
 */
function formatSimilarity(similarity: number): string {
  return `${(similarity * 100).toFixed(0)}%`;
}

/**
 * Individual chunk detail row (expandable).
 */
const ChunkRow: React.FC<{ chunk: RetrievedChunkOut }> = ({ chunk }) => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="border-l-2 border-surface-border pl-3 py-2 text-sm">
      <div
        className="flex items-center justify-between cursor-pointer hover:bg-surface/50 p-2 rounded"
        onClick={() => setExpanded(!expanded)}
      >
        <div className="flex items-center gap-2 flex-1">
          <span className="text-muted text-xs font-mono">#{chunk.rank}</span>
          <span className="text-xs text-muted/80">
            {chunk.file_name}
            {chunk.page !== null && <span> (p.{chunk.page})</span>}
          </span>
          <span className="text-xs font-mono text-primary ml-auto">
            {formatSimilarity(chunk.similarity)}
          </span>
        </div>
        <span className="text-muted ml-2">{expanded ? 'â–¼' : 'â–¶'}</span>
      </div>

      {expanded && (
        <div className="mt-2 p-2 bg-surface/50 rounded text-xs space-y-1">
          <div>
            <p className="text-muted/60 text-xs font-medium">Chunk ID</p>
            <p className="font-mono text-muted text-xs break-all">{chunk.chunk_id}</p>
          </div>
          <div>
            <p className="text-muted/60 text-xs font-medium">Retrieved Text</p>
            <p className="text-muted/80 leading-relaxed max-h-20 overflow-y-auto">
              {chunk.text}
            </p>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs">
            <div>
              <p className="text-muted/60 font-medium">Distance</p>
              <p className="text-muted">{chunk.distance.toFixed(4)}</p>
            </div>
            <div>
              <p className="text-muted/60 font-medium">Similarity</p>
              <p className="text-muted">{chunk.similarity.toFixed(4)}</p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

/**
 * Source-level summary card showing aggregated retrieval info.
 */
const SourceCard: React.FC<{ source: SourceDetailOut }> = ({ source }) => {
  return (
    <div className="p-2 rounded border border-surface-border bg-surface/30 text-xs space-y-1">
      <div className="flex items-center gap-2">
        <span>{fileIcon(source.file_type)}</span>
        <span className="font-mono font-medium flex-1">{source.file_name}</span>
        <span className="text-muted/60">{source.retrieved_chunk_count} chunk(s)</span>
      </div>
      <div className="flex items-center justify-between text-muted/70">
        <span>Retrieved chunk share</span>
        <span className="font-mono">{source.source_share.toFixed(1)}%</span>
      </div>
      {source.pages.length > 0 && (
        <div className="text-muted/70">
          <span>Pages: </span>
          <span className="font-mono">{source.pages.join(', ')}</span>
        </div>
      )}
    </div>
  );
};

/**
 * Main component: collapsible "Sources & Retrieval Details" panel.
 */
export const RetrievalDetails: React.FC<Props> = ({ details }) => {
  const [expanded, setExpanded] = useState(false);

  if (!details || details.retrieved_chunk_count === 0) {
    return null;
  }

  return (
    <div className="mt-4 pt-3 border-t border-surface-border">
      <button
        onClick={() => setExpanded(!expanded)}
        className="flex items-center gap-2 text-xs text-muted font-medium uppercase tracking-wide hover:text-primary transition-colors"
      >
        {expanded ? 'â–¼' : 'â–¶'}
        <span>Sources & Retrieval Details</span>
        <span className="text-muted/60 text-xs">({details.retrieved_chunk_count} chunk{details.retrieved_chunk_count !== 1 ? 's' : ''})</span>
      </button>

      {expanded && (
        <div className="mt-3 space-y-4">
          {/* Source-level summary */}
          <div>
            <p className="text-xs text-muted font-medium mb-2">Source Summary</p>
            <div className="grid grid-cols-1 gap-2">
              {details.sources.map((source, i) => (
                <SourceCard key={i} source={source} />
              ))}
            </div>
          </div>

          {/* Chunk-level details */}
          <div>
            <p className="text-xs text-muted font-medium mb-2">Retrieved Chunks (ranked by relevance)</p>
            <div className="space-y-1">
              {details.chunks.map((chunk, i) => (
                <ChunkRow key={i} chunk={chunk} />
              ))}
            </div>
          </div>

          {/* Legend */}
          <div className="text-xs text-muted/60 border-t border-surface-border pt-2 space-y-1">
            <p>
              <strong>Similarity:</strong> Cosine similarity to query (higher % = more relevant)
            </p>
            <p>
              <strong>Distance:</strong> Cosine distance metric (0â€“2; lower = more similar)
            </p>
            <p>
              <strong>Chunk Share:</strong> Percentage of total retrieved chunks from each source
            </p>
          </div>
        </div>
      )}
    </div>
  );
};
