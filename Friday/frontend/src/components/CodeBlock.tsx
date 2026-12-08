/**
 * Syntax-highlighted code block used inside Markdown rendering.
 */

import React from 'react';
import { Prism as SyntaxHighlighter } from 'react-syntax-highlighter';
import { oneDark } from 'react-syntax-highlighter/dist/esm/styles/prism';

interface Props {
  language?: string;
  children: string;
}

export const CodeBlock: React.FC<Props> = ({ language = 'text', children }) => (
  <SyntaxHighlighter
    language={language}
    style={oneDark}
    customStyle={{
      margin: '0.5rem 0',
      borderRadius: '0.5rem',
      fontSize: '0.85em',
      border: '1px solid #30363d',
    }}
    PreTag="div"
  >
    {children}
  </SyntaxHighlighter>
);
