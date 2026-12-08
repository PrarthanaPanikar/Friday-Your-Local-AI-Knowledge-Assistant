/**
 * Empty-state screen shown before the first message is sent.
 */

import React from 'react';

const SUGGESTIONS = [
  'What is supervised learning?',
  'Explain the transformer attention mechanism.',
  'What are the main types of neural networks?',
  'What is Deep Learning?',
  'Summarize the key ideas in machine learning.',
];

interface Props {
  onSuggestion: (text: string) => void;
}

export const WelcomeScreen: React.FC<Props> = ({ onSuggestion }) => (
  <div className="flex flex-col items-center justify-center h-full px-6 text-center">
    <div className="w-16 h-16 rounded-2xl bg-accent/20 border border-accent/40 flex items-center justify-center mb-4">
      <span className="text-accent font-bold text-2xl">F</span>
    </div>
    <h1 className="text-white text-xl font-semibold mb-1">Friday</h1>
    <p className="text-muted text-sm mb-8 max-w-xs">
      Your local AI assistant. Ask anything about your indexed documents.
    </p>

    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 w-full max-w-lg">
      {SUGGESTIONS.map((s) => (
        <button
          key={s}
          onClick={() => onSuggestion(s)}
          className="px-4 py-3 rounded-xl border border-surface-border bg-surface-raised hover:border-accent/50 hover:bg-surface-card text-sm text-muted hover:text-white transition-colors text-left"
        >
          {s}
        </button>
      ))}
    </div>
  </div>
);
