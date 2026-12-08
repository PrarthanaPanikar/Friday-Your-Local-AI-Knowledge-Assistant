/**
 * Renders a single chat message bubble.
 * - User messages: right-aligned, accent background.
 * - Assistant messages: left-aligned, card background, Markdown rendered.
 * - Error messages: left-aligned, red-tinted, plain text.
 */

import React from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import type { Components } from 'react-markdown';
import { CodeBlock } from './CodeBlock';
import { SourceList } from './SourceList';
import { RetrievalDetails } from './RetrievalDetails';
import type { ChatMessage as ChatMessageType } from '../types/api';

interface Props {
  message: ChatMessageType;
}

// Custom renderer map for react-markdown.
const markdownComponents: Components = {
  code(props) {
    const { children, className } = props;
    const match = /language-(\w+)/.exec(className ?? '');
    const isBlock = match !== null;
    const text = String(children).replace(/\n$/, '');

    if (isBlock) {
      return <CodeBlock language={match?.[1]}>{text}</CodeBlock>;
    }
    return (
      <code className="px-1.5 py-0.5 rounded bg-surface-raised font-mono text-sm text-accent border border-surface-border">
        {text}
      </code>
    );
  },
  // Open links in a new tab (answers may include URLs).
  a(props) {
    const { href, children } = props;
    return (
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        className="text-accent hover:text-accent-hover underline underline-offset-2"
      >
        {children}
      </a>
    );
  },
  // Style blockquotes
  blockquote(props) {
    return (
      <blockquote className="border-l-4 border-accent/40 pl-4 my-2 text-muted italic">
        {props.children}
      </blockquote>
    );
  },
  // Tables
  table(props) {
    return (
      <div className="overflow-x-auto my-3">
        <table className="min-w-full text-sm border border-surface-border rounded">
          {props.children}
        </table>
      </div>
    );
  },
  th(props) {
    return (
      <th className="px-3 py-2 bg-surface-raised border-b border-surface-border text-left font-medium">
        {props.children}
      </th>
    );
  },
  td(props) {
    return (
      <td className="px-3 py-2 border-b border-surface-border">
        {props.children}
      </td>
    );
  },
};

export const ChatMessage: React.FC<Props> = ({ message }) => {
  if (message.role === 'user') {
    return (
      <div className="flex justify-end mb-4">
        <div className="max-w-[75%] px-4 py-3 rounded-2xl rounded-br-sm bg-accent/20 border border-accent/30 text-white text-sm leading-relaxed">
          {message.content}
        </div>
      </div>
    );
  }

  if (message.role === 'error') {
    return (
      <div className="flex justify-start mb-4">
        <div className="max-w-[75%] px-4 py-3 rounded-2xl rounded-bl-sm bg-red-900/30 border border-red-700/50 text-red-300 text-sm leading-relaxed">
          <span className="font-medium">âš  Error: </span>
          {message.content}
        </div>
      </div>
    );
  }

  // Assistant message.
  return (
    <div className="flex justify-start mb-4">
      <div className="max-w-[85%] w-full px-4 py-3 rounded-2xl rounded-bl-sm bg-surface-card border border-surface-border text-white text-sm leading-relaxed">
        {/* Avatar row */}
        <div className="flex items-center gap-2 mb-2">
          <span className="w-5 h-5 rounded-full bg-accent/20 border border-accent/40 flex items-center justify-center text-accent text-xs">
            F
          </span>
          <span className="text-xs text-muted font-medium">Friday</span>
        </div>

        {/* Markdown body */}
        <div className="prose prose-invert prose-sm max-w-none
          prose-p:my-1 prose-ul:my-1 prose-ol:my-1 prose-li:my-0
          prose-headings:text-white prose-headings:font-semibold">
          <ReactMarkdown remarkPlugins={[remarkGfm]} components={markdownComponents}>
            {message.content}
          </ReactMarkdown>
        </div>

        {/* Sources and model info */}
        <SourceList sources={message.sources ?? []} model={message.model} />

        {/* Phase 7A: Retrieval details (expandable) */}
        {message.retrieval_details && (
          <RetrievalDetails details={message.retrieval_details} />
        )}
      </div>
    </div>
  );
};
