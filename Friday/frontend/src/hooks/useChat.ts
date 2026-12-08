/**
 * Manages chat message state and communicates with POST /api/chat.
 */

import { useState, useCallback } from 'react';
import { sendMessage } from '../api/client';
import type { ChatMessage } from '../types/api';

function uid(): string {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export interface UseChatResult {
  messages: ChatMessage[];
  isLoading: boolean;
  submit: (question: string) => Promise<void>;
  clearHistory: () => void;
}

export function useChat(): UseChatResult {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isLoading, setIsLoading] = useState(false);

  const submit = useCallback(async (question: string) => {
    const trimmed = question.trim();
    if (!trimmed || isLoading) return;

    // Append the user's message immediately.
    const userMsg: ChatMessage = {
      id: uid(),
      role: 'user',
      content: trimmed,
      timestamp: new Date(),
    };
    setMessages((prev) => [...prev, userMsg]);
    setIsLoading(true);

    try {
      const response = await sendMessage({ question: trimmed });

      const assistantMsg: ChatMessage = {
        id: uid(),
        role: 'assistant',
        content: response.answer,
        sources: response.sources,
        model: response.model,
        retrieval_details: response.retrieval_details,
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, assistantMsg]);
    } catch (err: unknown) {
      const message =
        err instanceof Error
          ? err.message
          : 'An unexpected error occurred.';
      const errorMsg: ChatMessage = {
        id: uid(),
        role: 'error',
        content: message,
        timestamp: new Date(),
      };
      setMessages((prev) => [...prev, errorMsg]);
    } finally {
      setIsLoading(false);
    }
  }, [isLoading]);

  const clearHistory = useCallback(() => {
    setMessages([]);
  }, []);

  return { messages, isLoading, submit, clearHistory };
}
