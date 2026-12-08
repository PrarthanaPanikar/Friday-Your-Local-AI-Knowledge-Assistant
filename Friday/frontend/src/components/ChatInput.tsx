/**
 * Text input area at the bottom of the chat.
 * - Enter sends the message.
 * - Shift+Enter inserts a newline.
 * - Disabled while a response is loading.
 */

import React, { useRef, useCallback, useEffect } from 'react';

interface Props {
  onSubmit: (text: string) => void;
  isLoading: boolean;
  disabled?: boolean;
}

export const ChatInput: React.FC<Props> = ({ onSubmit, isLoading, disabled }) => {
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Auto-resize the textarea as the user types.
  const resize = useCallback(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = 'auto';
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, []);

  useEffect(() => {
    resize();
  }, [resize]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  const handleSubmit = () => {
    const el = textareaRef.current;
    if (!el) return;
    const value = el.value.trim();
    if (!value || isLoading || disabled) return;
    onSubmit(value);
    el.value = '';
    resize();
  };

  const isDisabled = isLoading || disabled;

  return (
    <div className="border-t border-surface-border bg-surface px-4 py-4">
      <div className="max-w-3xl mx-auto">
        <div className={`flex items-end gap-3 rounded-xl border ${
          isDisabled ? 'border-surface-border opacity-60' : 'border-surface-border hover:border-accent/50 focus-within:border-accent'
        } bg-surface-raised transition-colors p-3`}>
          <textarea
            ref={textareaRef}
            rows={1}
            disabled={isDisabled}
            placeholder={isLoading ? 'Friday is thinkingâ€¦' : 'Ask Friday anything about your documentsâ€¦'}
            onKeyDown={handleKeyDown}
            onChange={resize}
            className="flex-1 resize-none bg-transparent text-white text-sm placeholder-muted outline-none leading-relaxed"
            style={{ minHeight: '1.5rem' }}
          />
          <button
            onClick={handleSubmit}
            disabled={isDisabled}
            className={`flex-shrink-0 w-9 h-9 rounded-lg flex items-center justify-center transition-colors ${
              isDisabled
                ? 'bg-surface-border text-muted cursor-not-allowed'
                : 'bg-accent hover:bg-accent-hover text-white cursor-pointer'
            }`}
            title="Send (Enter)"
          >
            {isLoading ? (
              <svg className="w-4 h-4 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
              </svg>
            ) : (
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                <path d="M22 2L11 13" />
                <path d="M22 2L15 22l-4-9-9-4 20-7z" />
              </svg>
            )}
          </button>
        </div>
        <p className="mt-1.5 text-center text-xs text-muted/50">
          Enter to send Â· Shift+Enter for new line
        </p>
      </div>
    </div>
  );
};
