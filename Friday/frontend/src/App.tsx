/**
 * Root application component.
 *
 * Layout:
 *   â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¬â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
 *   â”‚  Sidebar  â”‚  Chat area                         â”‚
 *   â”‚           â”‚  â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”  â”‚
 *   â”‚  Logo     â”‚  â”‚  Message history             â”‚  â”‚
 *   â”‚  New chat â”‚  â”‚                              â”‚  â”‚
 *   â”‚           â”‚  â”‚                              â”‚  â”‚
 *   â”‚  Health   â”‚  â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜  â”‚
 *   â”‚           â”‚  Input bar                         â”‚
 *   â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”´â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
 */

import React, { useRef, useEffect, useState, useCallback } from 'react';
import { Sidebar } from './components/Sidebar';
import { ChatMessage } from './components/ChatMessage';
import { ChatInput } from './components/ChatInput';
import { LoadingDots } from './components/LoadingDots';
import { WelcomeScreen } from './components/WelcomeScreen';
import { useChat } from './hooks/useChat';
import { useHealth } from './hooks/useHealth';

const App: React.FC = () => {
  const { messages, isLoading, submit, clearHistory } = useChat();
  const { status: healthStatus, detail: healthDetail, refresh: refreshHealth } = useHealth();
  const bottomRef = useRef<HTMLDivElement>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);

  // Auto-scroll to the latest message.
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const handleSuggestion = useCallback((text: string) => {
    void submit(text);
  }, [submit]);

  return (
    <div className="flex h-screen bg-surface text-white overflow-hidden">
      {/* Sidebar */}
      <Sidebar
        healthStatus={healthStatus}
        healthDetail={healthDetail}
        onNewChat={clearHistory}
        onRefreshHealth={refreshHealth}
        isOpen={sidebarOpen}
        onClose={() => setSidebarOpen(false)}
      />

      {/* Main chat panel */}
      <div className="flex flex-col flex-1 min-w-0">
        {/* Mobile top bar */}
        <header className="md:hidden flex items-center gap-3 px-4 py-3 border-b border-surface-border">
          <button
            onClick={() => setSidebarOpen(true)}
            className="text-muted hover:text-white transition-colors"
            title="Open sidebar"
          >
            <svg className="w-5 h-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M4 6h16M4 12h16M4 18h16" strokeLinecap="round" />
            </svg>
          </button>
          <span className="text-white font-semibold text-sm">Friday</span>
        </header>

        {/* Message history */}
        <div className="flex-1 overflow-y-auto px-4 py-6">
          {messages.length === 0 ? (
            <WelcomeScreen onSuggestion={handleSuggestion} />
          ) : (
            <div className="max-w-3xl mx-auto">
              {messages.map((msg) => (
                <ChatMessage key={msg.id} message={msg} />
              ))}
              {isLoading && (
                <div className="flex justify-start mb-4">
                  <div className="rounded-2xl rounded-bl-sm bg-surface-card border border-surface-border">
                    <LoadingDots />
                  </div>
                </div>
              )}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        {/* Input bar */}
        <ChatInput
          onSubmit={(text) => void submit(text)}
          isLoading={isLoading}
          disabled={healthStatus === 'unreachable'}
        />
      </div>
    </div>
  );
};

export default App;
