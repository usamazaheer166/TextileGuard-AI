import React, { createContext, useContext, useEffect, useState } from 'react';

export type ThemeId = 'obsidian-cyan' | 'midnight-violet' | 'emerald-foundry' | 'arctic-light';

export interface ThemeMeta {
  id: ThemeId;
  name: string;
  tagline: string;
  swatch: string;
  isLight?: boolean;
}

export const THEMES: ThemeMeta[] = [
  { id: 'obsidian-cyan', name: 'Obsidian Cyan', tagline: 'Precision Industrial Dark', swatch: '#06B6D4' },
  { id: 'midnight-violet', name: 'Midnight Violet', tagline: 'Executive AI Studio', swatch: '#8B5CF6' },
  { id: 'emerald-foundry', name: 'Emerald Foundry', tagline: 'Factory Telemetry Carbon', swatch: '#10B981' },
  { id: 'arctic-light', name: 'Arctic Pro', tagline: 'Crisp Laboratory Light', swatch: '#0284C7', isLight: true },
];

const THEME_KEY = 'tg_theme_v2';

interface ThemeCtx {
  theme: ThemeId;
  setTheme: (id: ThemeId) => void;
  meta: ThemeMeta;
}

const ThemeContext = createContext<ThemeCtx | null>(null);

export function ThemeProvider({ children }: { children: React.ReactNode }) {
  const [theme, setThemeState] = useState<ThemeId>(() => {
    const saved = localStorage.getItem(THEME_KEY) as ThemeId | null;
    return THEMES.some((t) => t.id === saved) ? (saved as ThemeId) : 'obsidian-cyan';
  });

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem(THEME_KEY, theme);
  }, [theme]);

  const setTheme = (id: ThemeId) => setThemeState(id);
  const meta = THEMES.find((t) => t.id === theme) || THEMES[0];

  return <ThemeContext.Provider value={{ theme, setTheme, meta }}>{children}</ThemeContext.Provider>;
}

export function useTheme() {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used inside ThemeProvider');
  return ctx;
}
