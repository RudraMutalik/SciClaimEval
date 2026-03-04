"""Parse table evidence from LaTeX/HTML source into structured text."""

from __future__ import annotations

import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


class TableParser:
    """Converts LaTeX or HTML table files into a Markdown representation
    that can be fed to an LLM as text, avoiding reliance on vision for
    structured tabular data."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def parse(self, path: Path) -> str | None:
        """Return a Markdown-formatted table string, or None on failure."""
        if not path or not path.exists():
            return None
        suffix = path.suffix.lower()
        try:
            raw = path.read_text(encoding="utf-8", errors="replace")
            if suffix == ".tex":
                return self._parse_latex(raw)
            elif suffix in (".html", ".htm"):
                return self._parse_html(raw)
            elif suffix == ".json":
                return self._parse_json(raw)
            else:
                logger.debug("Unsupported table format: %s", suffix)
                return None
        except Exception:
            logger.warning("Failed to parse table %s", path, exc_info=True)
            return None

    # ------------------------------------------------------------------
    # LaTeX parsing
    # ------------------------------------------------------------------

    def _parse_latex(self, tex: str) -> str:
        """Best-effort LaTeX tabular → Markdown conversion."""
        # Extract content between \begin{tabular}...\end{tabular}
        match = re.search(
            r"\\begin\{tabular[*x]?\}.*?\n?(.*?)\\end\{tabular[*x]?\}",
            tex,
            re.DOTALL,
        )
        if not match:
            # Try tabularx, tabulary, longtable
            for env in ("tabularx", "tabulary", "longtable"):
                match = re.search(
                    rf"\\begin\{{{env}\}}.*?\n?(.*?)\\end\{{{env}\}}",
                    tex,
                    re.DOTALL,
                )
                if match:
                    break
        if not match:
            # Fallback: return cleaned raw LaTeX
            return self._clean_latex_fallback(tex)

        body = match.group(1)
        return self._tabular_to_markdown(body)

    def _tabular_to_markdown(self, body: str) -> str:
        # Remove \hline, \toprule, \midrule, \bottomrule, \cline, \cmidrule
        body = re.sub(r"\\(hline|toprule|midrule|bottomrule)\b", "", body)
        body = re.sub(r"\\c(line|midrule)\{[^}]*\}", "", body)
        # Remove \multicolumn{n}{align}{text} → text
        body = re.sub(
            r"\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", body
        )
        # Remove \multirow{n}{*}{text} → text
        body = re.sub(r"\\multirow\{\d+\}\{[^}]*\}\{([^}]*)\}", r"\1", body)
        # Remove \textbf, \textit, \emph wrappers
        body = re.sub(r"\\text(?:bf|it|rm|sc)\{([^}]*)\}", r"\1", body)
        body = re.sub(r"\\emph\{([^}]*)\}", r"\1", body)
        body = re.sub(r"\\(?:bf|it|rm)\b\s*", "", body)
        # Remove \color commands
        body = re.sub(r"\\color\{[^}]*\}", "", body)
        # Remove remaining simple commands like \%, \$, etc.
        body = body.replace("\\%", "%").replace("\\$", "$")
        # Remove \makecell and similar
        body = re.sub(r"\\makecell(?:\[[^\]]*\])?\{([^}]*)\}", r"\1", body)

        # Split into rows by \\
        rows_raw = re.split(r"\\\\", body)
        rows: list[list[str]] = []
        for r in rows_raw:
            r = r.strip()
            if not r:
                continue
            cells = [c.strip() for c in r.split("&")]
            rows.append(cells)

        if not rows:
            return body.strip()

        return self._rows_to_markdown(rows)

    @staticmethod
    def _rows_to_markdown(rows: list[list[str]]) -> str:
        # Normalise column count
        max_cols = max(len(r) for r in rows)
        for r in rows:
            while len(r) < max_cols:
                r.append("")

        # Build markdown table
        lines: list[str] = []
        header = rows[0]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("| " + " | ".join(["---"] * max_cols) + " |")
        for row in rows[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    @staticmethod
    def _clean_latex_fallback(tex: str) -> str:
        # Strip preamble / document wrappers
        tex = re.sub(r"\\documentclass.*?\n", "", tex)
        tex = re.sub(r"\\usepackage.*?\n", "", tex)
        tex = re.sub(r"\\begin\{document\}|\\end\{document\}", "", tex)
        return tex.strip()

    # ------------------------------------------------------------------
    # HTML parsing
    # ------------------------------------------------------------------

    def _parse_html(self, html: str) -> str:
        """Best-effort HTML table → Markdown conversion."""
        rows: list[list[str]] = []
        # Find all <tr>...</tr>
        tr_blocks = re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL | re.IGNORECASE)
        for tr in tr_blocks:
            cells: list[str] = []
            # Match <th> or <td>
            cell_matches = re.findall(
                r"<(?:th|td)[^>]*>(.*?)</(?:th|td)>", tr, re.DOTALL | re.IGNORECASE
            )
            for cell in cell_matches:
                # Strip inner HTML tags
                text = re.sub(r"<[^>]+>", "", cell).strip()
                text = re.sub(r"\s+", " ", text)
                cells.append(text)
            if cells:
                rows.append(cells)

        if not rows:
            # Fallback: strip all tags
            return re.sub(r"<[^>]+>", " ", html).strip()

        return self._rows_to_markdown(rows)

    # ------------------------------------------------------------------
    # JSON parsing
    # ------------------------------------------------------------------

    def _parse_json(self, raw: str) -> str:
        """Parse a JSON-formatted table (schema: id, caption, columns, rows)."""
        import json

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return raw.strip()

        if isinstance(data, dict):
            cols = data.get("columns") or data.get("column_names") or []
            cell_rows = data.get("rows") or data.get("data") or []
            caption = data.get("caption", "")
            rows = []
            if cols:
                rows.append([str(c) for c in cols])
            for r in cell_rows:
                if isinstance(r, list):
                    rows.append([str(c) for c in r])
                elif isinstance(r, dict):
                    rows.append([str(r.get(c, "")) for c in cols])
            md = self._rows_to_markdown(rows) if rows else raw.strip()
            if caption:
                md = f"**{caption}**\n\n{md}"
            return md

        return raw.strip()
