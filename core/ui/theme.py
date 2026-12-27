"""Copyright (C) 2025 Pierre Marrec
SPDX-License-Identifier: GPL-3.0-or-later

Modern, cohesive Streamlit CSS design system for RunningManager.
"""

from __future__ import annotations

import streamlit as st

_THEME_CSS = """
<style>
  :root {
    --rm-accent: #F97316;
    --rm-accent-soft: rgba(249, 115, 22, 0.14);
    --rm-surface: rgba(30, 41, 59, 0.55);
    --rm-border: rgba(148, 163, 184, 0.18);
    --rm-muted: #94A3B8;
  }
  .block-container {
    padding-top: 1.4rem;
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
  }
  .rm-kpi-label {
    font-size: 0.78rem;
    color: var(--rm-muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin-bottom: 4px;
  }
  .rm-kpi-value {
    font-size: 1.35rem;
    font-weight: 700;
    line-height: 1.2;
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
    border: 1px solid var(--rm-border);
    background: var(--rm-accent-soft);
    color: var(--rm-accent);
  }
  .rm-card {
    background: var(--rm-surface);
    border: 1px solid var(--rm-border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
  }
</style>
"""


def apply_theme() -> None:
    """Inject the unified RunningManager CSS design system once per page run."""
    st.markdown(_THEME_CSS, unsafe_allow_html=True)
