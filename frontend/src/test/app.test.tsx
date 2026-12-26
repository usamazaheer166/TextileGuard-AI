import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { LoginPage } from '../pages/LoginPage';
import { DecisionBadge, DefectBadge, prettyClass } from '../components/ui';
import { AuthProvider } from '../lib/auth';

describe('TextileGuard AI Frontend Core UI', () => {
  it('formats defect classes and renders badges cleanly', () => {
    expect(prettyClass('needle_mark')).toBe('Needle Mark');
    expect(prettyClass('missing_yarn')).toBe('Missing Yarn');
    render(
      <div>
        <DecisionBadge decision="reject" overridden />
        <DefectBadge name="hole" count={2} />
      </div>
    );
    expect(screen.getByText(/reject/i)).toBeInTheDocument();
    expect(screen.getByText(/\(OVR\)/i)).toBeInTheDocument();
    expect(screen.getByText('Hole')).toBeInTheDocument();
    expect(screen.getByText('2')).toBeInTheDocument();
  });

  it('renders industrial login page with validation inputs and demo account selectors', () => {
    const qc = new QueryClient();
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve(new Response('{}', { status: 401 }))));
    render(
      <QueryClientProvider client={qc}>
        <AuthProvider>
          <MemoryRouter>
            <LoginPage />
          </MemoryRouter>
        </AuthProvider>
      </QueryClientProvider>
    );
    expect(screen.getByText('TextileGuard AI')).toBeInTheDocument();
    expect(screen.getByPlaceholderText('admin@textileguard.ai')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Fill Admin Demo/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Sign In to Platform/i })).toBeInTheDocument();
  });
});
