"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Modern, cohesive, mobile-first Streamlit CSS design system for RunningManager.
"""

from __future__ import annotations

import streamlit as st

_THEME_CSS = """
<style>
  :root {
    --rm-accent: #F97316;
    --rm-accent-soft: rgba(249, 115, 22, 0.14);
    --rm-surface: var(--secondary-background-color, rgba(148, 163, 184, 0.12));
    --rm-border: rgba(100, 116, 139, 0.24);
    --rm-muted: #64748B;
  }
  html, body, [data-testid="stAppViewContainer"] {
    overflow-x: hidden;
  }
  .block-container {
    padding-top: 1.25rem;
    padding-bottom: 2.5rem;
    max-width: 1440px;
  }
  .rm-kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 12px;
    margin: 0.4rem 0 1rem 0;
  }
  .rm-kpi-card {
    background: var(--rm-surface);
    border: 1px solid var(--rm-border);
    border-radius: 10px;
    padding: 12px 14px;
    color: var(--text-color, inherit);
    min-width: 0;
  }
  .rm-kpi-label {
    font-size: 0.78rem;
    color: var(--rm-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
    font-weight: 600;
  }
  .rm-kpi-value {
    font-size: 1.35rem;
    font-weight: 700;
    line-height: 1.2;
    color: var(--text-color, inherit);
    word-break: break-word;
  }
  .rm-kpi-sub {
    font-size: 0.78rem;
    color: var(--rm-muted);
    margin-top: 3px;
  }
  .rm-badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    border: 1px solid rgba(249, 115, 22, 0.35);
    background: var(--rm-accent-soft);
    color: #EA580C;
  }
  .rm-card {
    background: var(--rm-surface);
    border: 1px solid var(--rm-border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    color: var(--text-color, inherit);
  }
  .rm-card-header {
    font-weight: 700;
    font-size: 0.92rem;
    margin-bottom: 4px;
  }
  .rm-card-meta {
    font-size: 0.8rem;
    color: var(--rm-muted);
    margin-bottom: 6px;
  }

  .rm-mobile-nav-marker {
    display: none;
  }

  /* Desktop (> 768px): native Streamlit top navigation is visible, hide mobile quick-nav */
  @media (min-width: 769px) {
    [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .rm-mobile-nav-marker) {
      display: none !important;
    }
  }

  /* Touch-friendly mobile-first adaptation (phones <= 768px) */
  @media (max-width: 768px) {
    .block-container {
      padding-top: 3.7rem !important;
      padding-left: 0.75rem !important;
      padding-right: 0.75rem !important;
      padding-bottom: 2rem !important;
    }
    h1 {
      font-size: 1.55rem !important;
      line-height: 1.2 !important;
      padding-top: 0.2rem !important;
      padding-bottom: 0.35rem !important;
    }
    h2 {
      font-size: 1.2rem !important;
    }
    h3 {
      font-size: 1.05rem !important;
    }
    .rm-kpi-grid {
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 8px;
      margin: 0.25rem 0 0.75rem 0;
    }
    .rm-kpi-card {
      padding: 9px 11px;
      border-radius: 10px;
    }
    .rm-kpi-card:last-child:nth-child(odd) {
      grid-column: 1 / -1;
    }
    .rm-kpi-label {
      font-size: 0.7rem;
      margin-bottom: 2px;
    }
    .rm-kpi-value {
      font-size: 1.12rem;
    }
    .rm-kpi-sub {
      font-size: 0.72rem;
    }
    .rm-card {
      padding: 11px 13px;
      margin-bottom: 8px;
    }
    /* Ensure comfortable >= 44px touch targets for interactive controls */
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-tertiary"] {
      min-height: 44px;
    }
    /* Keep segmented_control tabs in a single smooth horizontal scroll strip */
    [data-testid="stButtonGroup"] {
      flex-wrap: nowrap !important;
      overflow-x: auto !important;
      -webkit-overflow-scrolling: touch;
      scrollbar-width: none;
      max-width: 100%;
      padding-bottom: 2px;
    }
    [data-testid="stButtonGroup"]::-webkit-scrollbar {
      display: none;
    }
    [data-testid="stButtonGroup"] button {
      flex: 0 0 auto !important;
      white-space: nowrap !important;
      min-height: 40px !important;
      padding-left: 12px !important;
      padding-right: 12px !important;
    }
    /* Tighter vertical rhythm between stacked Streamlit blocks on mobile */
    [data-testid="stVerticalBlock"] {
      gap: 0.6rem;
    }
    /* Prevent dataframes and embedded charts from causing horizontal page scroll */
    [data-testid="stDataFrame"],
    [data-testid="stElementContainer"] iframe {
      max-width: 100% !important;
    }
  }
</style>
"""


def apply_theme() -> None:
    """Inject the unified RunningManager CSS design system once per page run."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)
