"""Bloomberg Terminal TUI — Textual + Plotext."""

from __future__ import annotations

import re
from datetime import datetime
import zoneinfo

import plotext as plt
from rich import box
from rich.columns import Columns
from rich.console import Group as RichGroup
from rich.markdown import Markdown as RichMarkdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import (
    Button, DataTable, Footer, Header, Input, Static,
    TabbedContent, TabPane,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def _market_status() -> str:
    et = zoneinfo.ZoneInfo("America/New_York")
    now = datetime.now(et)
    if now.weekday() >= 5:
        return "CLOSED (Weekend)"
    o = now.replace(hour=9, minute=30, second=0, microsecond=0)
    c = now.replace(hour=16, minute=0, second=0, microsecond=0)
    if o <= now < c:
        return "MARKET OPEN"
    return "PRE-MARKET" if now < o else "AFTER-HOURS"


BLM_ORANGE  = "#f0a500"
BLM_GREEN   = "#00cc44"
BLM_RED     = "#cc2200"
BLM_DIM     = "#555555"
BLM_TEXT    = "#cccccc"
BLM_PANEL   = "#0d0d0d"
BLM_BORDER  = "#f0a500"


def _fmt_pct(val: float) -> Text:
    style = f"bold {BLM_GREEN}" if val > 0 else (f"bold {BLM_RED}" if val < 0 else f"bold {BLM_DIM}")
    sign = "+" if val > 0 else ""
    return Text(f"{sign}{val:.2f}%", style=style)


def _price_chart(df, width: int = 100, height: int = 24) -> Text:
    """Render a Plotext price line chart and return as ANSI-parsed Rich Text."""
    if df is None or df.empty:
        return Text("")
    plt.clf()
    plt.theme("dark")
    plt.canvas_color("black")
    plt.axes_color("black")
    plt.ticks_color("dim")
    prices = df["Close"].tolist()
    color = "green" if prices[-1] >= prices[0] else "red"
    plt.plot(prices, color=color, marker="hd")
    plt.plotsize(width, height)
    plt.xfrequency(0)
    plt.yfrequency(4)
    return Text.from_ansi(plt.build())


def _sector_chart(sector_data: dict, bar_width: int = 40) -> Text:
    """Render sector performance as a Rich Text horizontal bar chart."""
    if not sector_data:
        return Text("")
    items = sorted(sector_data.items(), key=lambda x: x[1]["change_pct"])
    values = [d["change_pct"] for _, d in items]
    max_abs = max(abs(v) for v in values) if values else 1.0

    t = Text()
    t.append("SECTOR PERFORMANCE\n", style=f"bold {BLM_ORANGE}")
    t.append("─" * (bar_width + 24) + "\n", style=BLM_DIM)
    for (sector, data), val in zip(items, values):
        name = sector[:14].ljust(14)
        color = BLM_GREEN if val >= 0 else BLM_RED
        sign = "+" if val > 0 else ""
        pct_str = f"{sign}{val:.2f}%".rjust(8)
        bars = max(1, int(abs(val) / max_abs * bar_width))
        bar = "█" * bars
        t.append(f" {name} ", style=BLM_DIM)
        t.append(f"{bar:<{bar_width}}", style=f"bold {color}")
        t.append(pct_str + "\n", style=f"bold {color}")
    return t


# ── Overview Tab ──────────────────────────────────────────────────────────────

class OverviewPane(Vertical):
    def compose(self) -> ComposeResult:
        yield Static("[dim]Loading indices...[/dim]", id="ov-index-bar")
        with Horizontal(id="ov-main"):
            yield Static("[dim]Loading sectors...[/dim]", id="ov-sector-chart")
            with Vertical(id="ov-movers"):
                yield Static("", id="ov-gainers")
                yield Static("", id="ov-losers")
        with VerticalScroll(id="ov-commentary-scroll"):
            yield Static("[dim]Generating market analysis...[/dim]", id="ov-commentary")

    def on_mount(self) -> None:
        self.load_overview()

    @work(thread=True)
    def load_overview(self) -> None:
        from data.market import get_index_data, get_sector_performance, get_top_movers
        from analysis.reports import generate_market_overview

        index_data, sector_data, movers = {}, {}, {"gainers": [], "losers": []}

        def upd(wid: str, content) -> None:
            try:
                self.app.call_from_thread(self.query_one(wid, Static).update, content)
            except Exception:
                pass

        # Indices
        try:
            index_data = get_index_data()
            parts = []
            for d in index_data.values():
                t = Text()
                t.append(f" {d['name']} ", style=f"bold {BLM_ORANGE}")
                t.append(f"{d['price']:,.2f} ", style="bold white")
                sign = "+" if d["change_pct"] > 0 else ""
                chg_style = f"bold {BLM_GREEN}" if d["change_pct"] > 0 else f"bold {BLM_RED}"
                t.append(f"{sign}{d['change_pct']:.2f}%", style=chg_style)
                parts.append(Panel(t, box=box.SQUARE, border_style=BLM_BORDER,
                                   expand=True, padding=(0, 1)))
            upd("#ov-index-bar", Columns(parts, expand=True))
        except Exception as e:
            upd("#ov-index-bar", f"[{BLM_RED}]Index error: {e}[/{BLM_RED}]")

        # Sectors
        try:
            sector_data = get_sector_performance()
            try:
                bar_w = max(20, self.query_one("#ov-sector-chart").size.width - 28)
            except Exception:
                bar_w = 40
            upd("#ov-sector-chart", _sector_chart(sector_data, bar_width=bar_w))
        except Exception as e:
            upd("#ov-sector-chart", f"[red]{e}[/red]")

        # Movers
        try:
            movers = get_top_movers()
            for key, wid, title in [
                ("gainers", "#ov-gainers", "TOP GAINERS"),
                ("losers",  "#ov-losers",  "TOP LOSERS"),
            ]:
                t = Table(title=title, box=box.SIMPLE_HEAVY,
                          title_style=f"bold {BLM_ORANGE}",
                          header_style=f"{BLM_DIM} bold",
                          border_style=BLM_DIM)
                t.add_column("TICKER", style="bold white")
                t.add_column("PRICE",  justify="right", style=BLM_TEXT)
                t.add_column("CHG",    justify="right")
                for m in movers.get(key, []):
                    t.add_row(m["ticker"], f"${m['price']:.2f}", _fmt_pct(m["change_pct"]))
                upd(wid, t)
        except Exception:
            pass

        # AI commentary — only generate if the model is already loaded.
        # On first launch the warm-up worker handles all commentary panel
        # messages; don't overwrite them here.
        import analysis.llm as _llm_mod
        if _llm_mod._pipe is not None:
            try:
                text = generate_market_overview(index_data, sector_data, movers)
                upd("#ov-commentary", RichMarkdown(text))
            except Exception as e:
                upd("#ov-commentary", f"[red]AI error: {e}[/red]")


# ── Analyze Tab ───────────────────────────────────────────────────────────────

class AnalyzePane(Vertical):
    def compose(self) -> ComposeResult:
        with Horizontal(id="an-input-row"):
            yield Input(placeholder="Ticker (e.g. AAPL)", id="an-ticker")
            yield Button("Analyze", id="an-btn", variant="primary")
        with Horizontal(id="an-main"):
            yield Static("[dim]Enter a ticker above to begin.[/dim]", id="an-chart")
            with VerticalScroll(id="an-fund-scroll"):
                yield Static("", id="an-fundamentals")
        with VerticalScroll(id="an-sentiment-scroll"):
            yield Static("", id="an-sentiment-summary")
            yield Static("", id="an-sentiment-headlines")
        with VerticalScroll(id="an-analysis-scroll"):
            yield Static("[dim]AI analysis will appear here.[/dim]", id="an-analysis")

    def _chart_dims(self) -> tuple[int, int]:
        try:
            s = self.query_one("#an-chart").size
            return max(40, s.width - 4), max(12, s.height - 6)
        except Exception:
            return 100, 24

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "an-btn":
            ticker = self.query_one("#an-ticker", Input).value.strip().upper()
            if ticker:
                self.run_analysis(ticker, *self._chart_dims())

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "an-ticker":
            ticker = event.value.strip().upper()
            if ticker:
                self.run_analysis(ticker, *self._chart_dims())

    @work(thread=True)
    def run_analysis(self, ticker: str, chart_w: int = 100, chart_h: int = 24) -> None:
        from data.market import get_stock_data, get_fundamentals, calculate_rsi
        from data.news import fetch_stock_news
        from analysis.sentiment import analyze_sentiment, aggregate_sentiment
        from analysis.reports import generate_stock_analysis
        from ui.charts import format_large_number, format_pct

        def upd(wid: str, content) -> None:
            try:
                self.app.call_from_thread(self.query_one(wid, Static).update, content)
            except Exception:
                pass

        upd("#an-chart", "[dim]Fetching price data...[/dim]")
        upd("#an-fundamentals", "[dim]Loading...[/dim]")
        upd("#an-sentiment-summary", "")
        upd("#an-sentiment-headlines", "[dim]Loading sentiment...[/dim]")
        upd("#an-analysis", "[dim]Generating analysis... (first call loads the model — ~30s if not yet cached)[/dim]")

        try:
            df = get_stock_data(ticker, period="3mo")
            fund = get_fundamentals(ticker)
        except Exception as e:
            upd("#an-chart", f"[red]Error fetching {ticker}: {e}[/red]")
            return

        if df.empty:
            upd("#an-chart", f"[red]No data found for '{ticker}'. Check the ticker symbol.[/red]")
            return

        # Price header + Plotext chart
        current = df["Close"].iloc[-1]
        prev = df["Close"].iloc[-2] if len(df) >= 2 else current
        change = current - prev
        change_pct = (change / prev * 100) if prev else 0
        sign = "+" if change_pct > 0 else ""
        header_style = "bold green" if change_pct > 0 else "bold red"
        header = Text()
        header.append(f"{ticker}  ", style="bold white")
        header.append(f"${current:.2f}  ", style="bold white")
        header.append(f"{sign}{change:.2f} ({sign}{change_pct:.2f}%)\n", style=header_style)
        header.append(f"H: ${df['High'].iloc[-1]:.2f}  L: ${df['Low'].iloc[-1]:.2f}  "
                      f"Vol: {df['Volume'].iloc[-1]:,.0f}", style="dim white")
        upd("#an-chart", RichGroup(header, _price_chart(df, width=chart_w, height=chart_h)))

        # Fundamentals table
        rsi_series = calculate_rsi(df)
        rsi_val = f"{rsi_series.iloc[-1]:.1f}" if not rsi_series.empty else "N/A"
        short_pct = fund.get("short_pct_float")
        short_ratio = fund.get("short_ratio")
        short_str = (
            f"{short_pct * 100:.1f}%"
            + (f" ({short_ratio:.1f}d)" if short_ratio else "")
            if short_pct else "N/A"
        )
        f_table = Table(
            title=fund.get('name', ticker)[:22].upper(),
            box=box.SIMPLE_HEAVY,
            title_style=f"bold {BLM_ORANGE}",
            header_style=BLM_DIM,
            border_style=BLM_DIM,
            show_header=False,
        )
        f_table.add_column("Metric", style=f"bold {BLM_DIM}", min_width=14)
        f_table.add_column("Value",  justify="right", min_width=14, style=BLM_TEXT)
        def _fv(val, prefix="", suffix="") -> str:
            return "N/A" if val is None else f"{prefix}{val}{suffix}"

        for m, v in [
            ("Sector",    fund.get("sector") or "N/A"),
            ("Mkt Cap",   format_large_number(fund.get("market_cap"))),
            ("P/E",       _fv(fund.get("pe_ratio"))),
            ("Fwd P/E",   _fv(fund.get("forward_pe"))),
            ("EPS",       _fv(fund.get("eps"), prefix="$")),
            ("Revenue",   format_large_number(fund.get("revenue"))),
            ("Margin",    format_pct(fund.get("profit_margin"))),
            ("Beta",      _fv(fund.get("beta"))),
            ("RSI(14)",   rsi_val),
            ("52W High",  _fv(fund.get("52w_high"), prefix="$")),
            ("52W Low",   _fv(fund.get("52w_low"), prefix="$")),
            ("50D Avg",   _fv(fund.get("50d_avg"), prefix="$")),
            ("200D Avg",  _fv(fund.get("200d_avg"), prefix="$")),
            ("Short",     short_str),
            ("Target",    _fv(fund.get("target_price"), prefix="$")),
            ("Rec",       (fund.get("recommendation") or "N/A").upper()),
            ("Earnings",  str(fund.get("earnings_date") or "N/A")),
        ]:
            f_table.add_row(m, str(v))
        upd("#an-fundamentals", f_table)

        # Sentiment
        news, agg = [], {}
        try:
            news = fetch_stock_news(ticker, company_name=fund.get("name", ""))
            sentiments = analyze_sentiment(news)
            agg = aggregate_sentiment(sentiments)

            overall = agg.get("overall", "neutral")
            style_map = {
                "positive": f"bold {BLM_GREEN}",
                "negative": f"bold {BLM_RED}",
                "neutral":  f"bold {BLM_DIM}",
            }
            overall_style = style_map.get(overall, f"bold {BLM_DIM}")
            pos, neg, neu = agg.get("positive", 0), agg.get("negative", 0), agg.get("neutral", 0)

            bar = Text()
            bar.append("▲" * pos, style=f"bold {BLM_GREEN}")
            bar.append("─" * neu, style=BLM_DIM)
            bar.append("▼" * neg, style=f"bold {BLM_RED}")
            summary = Text()
            summary.append(f"SENTIMENT: {overall.upper()}  ", style=overall_style)
            summary.append(f"SCORE: {agg.get('score', 0):+.2f}  ", style=BLM_TEXT)
            summary.append(f"▲{pos}  ─{neu}  ▼{neg}\n", style=BLM_DIM)
            summary.append_text(bar)
            upd("#an-sentiment-summary", summary)

            h_table = Table(box=box.SIMPLE_HEAVY, show_header=True,
                            header_style=f"bold {BLM_ORANGE}",
                            border_style=BLM_DIM)
            h_table.add_column("SENT", min_width=6)
            h_table.add_column("CONF", justify="right", min_width=5, style=BLM_DIM)
            h_table.add_column("HEADLINE", min_width=50, style=BLM_TEXT)
            for i, s in enumerate(sentiments[:8]):
                if i >= len(news):
                    break
                sent = s.get("sentiment", "neutral")
                h_table.add_row(
                    Text(sent[:3].upper(), style=style_map.get(sent, f"bold {BLM_DIM}")),
                    f"{s.get('confidence', 0):.0%}",
                    news[i].get("title", "")[:60],
                )
            upd("#an-sentiment-headlines", h_table)
        except Exception as e:
            upd("#an-sentiment-headlines", f"[red]Sentiment error: {e}[/red]")

        # AI analysis — streamed token by token so the user sees output immediately
        try:
            from analysis.llm import ask_llm_stream
            from analysis.reports import _market_context, ANALYST_SYSTEM

            mo3_ret = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
            price_summary = (
                f"Current: ${current:.2f} | 3mo return: {mo3_ret:+.1f}% | RSI(14): {rsi_val}"
            )

            prompt = generate_stock_analysis.__doc__ and ""  # just get the prompt
            # Build the same prompt that generate_stock_analysis would use
            news_block = "\n".join(
                f"- {n.get('title', '')}" for n in (news or [])[:8]
            ) or "No recent news."
            sentiment_line = (
                f"Sentiment: {agg.get('overall','neutral').upper()} "
                f"(score {agg.get('score', 0):+.2f}, "
                f"{agg.get('positive',0)}↑ {agg.get('negative',0)}↓ {agg.get('neutral',0)}→)"
                if agg else "Sentiment: unavailable"
            )
            fund_block = (
                f"Sector: {fund.get('sector','N/A')} | Mkt Cap: {fund.get('market_cap','N/A')} | "
                f"P/E: {fund.get('pe_ratio','N/A')} | Fwd P/E: {fund.get('forward_pe','N/A')} | "
                f"EPS: {fund.get('eps','N/A')} | Beta: {fund.get('beta','N/A')} | "
                f"Target: ${fund.get('target_price','N/A')} | Rec: {(fund.get('recommendation') or 'N/A').upper()}"
            )
            analysis_prompt = (
                f"{_market_context()}\n\n"
                f"Ticker: {ticker} — {fund.get('name', ticker)}\n"
                f"Price data: {price_summary}\n"
                f"Fundamentals: {fund_block}\n"
                f"{sentiment_line}\n\n"
                f"Recent headlines:\n{news_block}\n\n"
                f"Write a comprehensive analyst report covering: performance, "
                f"valuation, risks, bull case, bear case, and recommendation."
            )

            accumulated = ""
            upd("#an-analysis", "[dim]▌[/dim]")
            for token in ask_llm_stream(analysis_prompt, system=ANALYST_SYSTEM):
                accumulated += token
                upd("#an-analysis", accumulated + "[dim]▌[/dim]")
            upd("#an-analysis", RichMarkdown(accumulated))
        except Exception as e:
            upd("#an-analysis", f"[red]Analysis error: {e}[/red]")


# ── Watchlist Tab ─────────────────────────────────────────────────────────────

class WatchlistPane(Vertical):
    def compose(self) -> ComposeResult:
        with Horizontal(id="wl-input-row"):
            yield Input(placeholder="Add ticker...", id="wl-input")
            yield Button("Add", id="wl-add-btn", variant="success")
            yield Button("Remove Selected", id="wl-remove-btn", variant="error")
            yield Button("Refresh", id="wl-refresh-btn")
        yield DataTable(id="wl-table", cursor_type="row")
        yield Static("", id="wl-stats")

    def on_mount(self) -> None:
        t = self.query_one("#wl-table", DataTable)
        t.add_columns("Ticker", "Name", "Price", "Change", "Sparkline", "Earnings")
        self.load_watchlist()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "wl-add-btn":
            self._add_ticker()
        elif event.button.id == "wl-remove-btn":
            self._remove_selected()
        elif event.button.id == "wl-refresh-btn":
            self.load_watchlist()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "wl-input":
            self._add_ticker()

    def _add_ticker(self) -> None:
        ticker = self.query_one("#wl-input", Input).value.strip().upper()
        if ticker:
            from data.watchlist import add_to_watchlist
            add_to_watchlist(ticker)
            self.query_one("#wl-input", Input).value = ""
            self.load_watchlist()

    def _remove_selected(self) -> None:
        table = self.query_one("#wl-table", DataTable)
        if table.row_count == 0:
            return
        row = table.get_row_at(table.cursor_row)
        if row:
            ticker = str(row[0])
            from data.watchlist import remove_from_watchlist
            remove_from_watchlist(ticker)
            self.load_watchlist()

    @work(thread=True)
    def load_watchlist(self) -> None:
        from data.watchlist import load_watchlist
        from data.market import get_stock_data, get_fundamentals
        from ui.charts import sparkline

        tickers = load_watchlist()
        rows = []
        for t in tickers:
            try:
                df = get_stock_data(t, period="3mo")
                fund = get_fundamentals(t)
                if not df.empty and len(df) >= 2:
                    current = df["Close"].iloc[-1]
                    prev = df["Close"].iloc[-2]
                    change_pct = (current - prev) / prev * 100
                    chart = sparkline(df["Close"].tolist()[-20:])
                else:
                    current, change_pct, chart = 0.0, 0.0, ""
                sign = "+" if change_pct > 0 else ""
                pct_text = Text(f"{sign}{change_pct:.2f}%",
                                style="bold green" if change_pct > 0 else "bold red")
                rows.append((
                    t,
                    fund.get("name", t)[:20],
                    f"${current:.2f}",
                    pct_text,
                    chart,
                    str(fund.get("earnings_date", "N/A") or "N/A"),
                    t,  # row key
                ))
            except Exception:
                rows.append((t, t, "-", "-", "", "N/A", t))

        # Build portfolio summary
        pct_vals = []
        for r in rows:
            try:
                pct_text = r[3]
                val = float(str(pct_text).replace("+", "").replace("%", ""))
                pct_vals.append((r[0], val))
            except Exception:
                pass

        def _update() -> None:
            table = self.query_one("#wl-table", DataTable)
            table.clear()
            for *cells, key in rows:
                table.add_row(*cells, key=key)

            # Portfolio stats bar
            if pct_vals:
                gainers = sum(1 for _, v in pct_vals if v > 0)
                losers  = sum(1 for _, v in pct_vals if v < 0)
                best    = max(pct_vals, key=lambda x: x[1])
                worst   = min(pct_vals, key=lambda x: x[1])
                stats = Table.grid(padding=(0, 2))
                stats.add_column(style="dim white")
                stats.add_column(style="bold white")
                stats.add_row("Portfolio",  f"{len(rows)} stocks")
                stats.add_row("Gainers / Losers",
                              Text.assemble(
                                  (str(gainers), "bold green"), " up  ",
                                  (str(losers), "bold red"), " down",
                              ))
                stats.add_row("Best",  Text(f"{best[0]}  +{best[1]:.2f}%",  style="bold green"))
                stats.add_row("Worst", Text(f"{worst[0]}  {worst[1]:+.2f}%", style="bold red"))
                try:
                    self.query_one("#wl-stats", Static).update(
                        Panel(stats, title="PORTFOLIO SUMMARY",
                              border_style=BLM_ORANGE, padding=(0, 1))
                    )
                except Exception:
                    pass

        try:
            self.app.call_from_thread(_update)
        except Exception:
            pass


# ── Scanner Tab ───────────────────────────────────────────────────────────────

class ScannerPane(Vertical):
    def compose(self) -> ComposeResult:
        with Horizontal(id="sc-btn-row"):
            yield Button("Scan Watchlist", id="sc-scan-btn", variant="primary")
            yield Static("  Press Scan to detect signals across your watchlist.", id="sc-status")
        yield DataTable(id="sc-table", cursor_type="row")
        with VerticalScroll(id="sc-commentary-scroll"):
            yield Static("", id="sc-commentary")

    def on_mount(self) -> None:
        t = self.query_one("#sc-table", DataTable)
        t.add_columns("Ticker", "Signal", "Description", "Severity")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "sc-scan-btn":
            self.run_scan()

    @work(thread=True)
    def run_scan(self) -> None:
        from data.watchlist import load_watchlist
        from data.news import fetch_stock_news
        from analysis.sentiment import analyze_sentiment, aggregate_sentiment
        from analysis.signals import scan_ticker
        from analysis.reports import generate_signal_analysis

        def upd_status(msg: str) -> None:
            try:
                self.app.call_from_thread(self.query_one("#sc-status", Static).update, f"  {msg}")
            except Exception:
                pass

        def upd_commentary(content) -> None:
            try:
                self.app.call_from_thread(self.query_one("#sc-commentary", Static).update, content)
            except Exception:
                pass

        tickers = load_watchlist()
        if not tickers:
            upd_status("[yellow]Watchlist is empty.[/yellow]")
            return

        upd_status(f"[dim]Scanning {len(tickers)} stocks...[/dim]")

        all_signals = []
        for t in tickers:
            upd_status(f"[dim]Scanning {t}...[/dim]")
            try:
                news = fetch_stock_news(t, days=3)
                sentiments = analyze_sentiment(news[:5])
                score = aggregate_sentiment(sentiments).get("score", 0.0)
            except Exception:
                score = 0.0
            try:
                all_signals.extend(scan_ticker(t, sentiment_score=score))
            except Exception:
                pass

        severity_style = {"high": "bold red", "medium": "bold yellow", "low": "dim white"}

        def _update_table() -> None:
            table = self.query_one("#sc-table", DataTable)
            table.clear()
            for s in all_signals:
                sev = s.get("severity", "medium")
                table.add_row(
                    s["ticker"],
                    s["type"].replace("_", " ").title(),
                    s["description"][:62],
                    Text(sev.upper(), style=severity_style.get(sev, "bold yellow")),
                )

        try:
            self.app.call_from_thread(_update_table)
        except Exception:
            pass

        if all_signals:
            upd_status(f"[green]{len(all_signals)} signal(s) detected.[/green]")
            upd_commentary("[dim]Generating AI analysis...[/dim]")
            try:
                commentary = generate_signal_analysis(all_signals)
                upd_commentary(RichMarkdown(commentary))
            except Exception as e:
                upd_commentary(f"[red]{e}[/red]")
        else:
            upd_status("[green]Scan complete — no significant signals.[/green]")
            upd_commentary("")


# ── Ask Tab ───────────────────────────────────────────────────────────────────

class AskPane(Vertical):
    def compose(self) -> ComposeResult:
        with Horizontal(id="ask-input-row"):
            yield Input(
                placeholder="Ask anything... (e.g. Is NVDA overbought?)",
                id="ask-input",
            )
            yield Button("Ask", id="ask-btn", variant="primary")
        with VerticalScroll(id="ask-response-scroll"):
            yield Static(
                "[dim]Ask the AI analyst anything about the market or specific stocks.[/dim]",
                id="ask-response",
            )

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "ask-btn":
            q = self.query_one("#ask-input", Input).value.strip()
            if q:
                self.run_ask(q)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "ask-input":
            q = event.value.strip()
            if q:
                self.run_ask(q)

    @work(thread=True)
    def run_ask(self, question: str) -> None:
        from data.market import get_fundamentals, get_stock_data, calculate_rsi, get_index_data
        from analysis.reports import _market_context, ANALYST_SYSTEM
        from ui.charts import format_large_number

        def upd(content) -> None:
            try:
                self.app.call_from_thread(self.query_one("#ask-response", Static).update, content)
            except Exception:
                pass

        upd("[dim]Thinking... (first call loads the model — ~30s if not yet cached)[/dim]")

        _stop = {
            "A", "I", "AN", "THE", "IS", "IT", "IN", "AT", "OR", "AND", "FOR",
            "ARE", "WAS", "BE", "TO", "OF", "DO", "SO", "IF", "MY", "BY", "UP",
            "US", "AI", "ON", "ME", "WE", "HE", "SHE", "AS", "NO", "GO",
            "CPI", "GDP", "PE", "EPS", "ETF", "IPO", "RSI", "MA", "EMA",
        }
        tickers = [t for t in re.findall(r"\b[A-Z]{1,5}\b", question) if t not in _stop][:3]

        context_parts: list[str] = []
        if tickers:
            for ticker in tickers:
                try:
                    fund = get_fundamentals(ticker)
                    df = get_stock_data(ticker, period="3mo")
                    if df.empty:
                        continue
                    current = df["Close"].iloc[-1]
                    mo3_ret = (current / df["Close"].iloc[0] - 1) * 100
                    rsi_series = calculate_rsi(df)
                    rsi_val = f"{rsi_series.iloc[-1]:.1f}" if not rsi_series.empty else "N/A"
                    short_pct = fund.get("short_pct_float")
                    short_str = f", short: {short_pct*100:.1f}%" if short_pct else ""
                    context_parts.append(
                        f"{ticker} ({fund.get('name', ticker)}):\n"
                        f"  Price: ${current:.2f} | 3mo: {mo3_ret:+.1f}% | RSI: {rsi_val}\n"
                        f"  P/E: {fund.get('pe_ratio','N/A')} | Fwd P/E: {fund.get('forward_pe','N/A')}"
                        f" | Beta: {fund.get('beta','N/A')}\n"
                        f"  Target: ${fund.get('target_price','N/A')}"
                        f" | Rec: {fund.get('recommendation','N/A')}{short_str}"
                    )
                except Exception:
                    continue
        else:
            try:
                index_data = get_index_data()
                for d in index_data.values():
                    context_parts.append(f"{d['name']}: {d['price']:.2f} ({d['change_pct']:+.2f}%)")
            except Exception:
                pass

        context = "\n".join(context_parts) or "No specific data retrieved."
        prompt = (
            f"{_market_context()}\n\n"
            f"User question: {question}\n\n"
            f"Live market data:\n{context}\n\n"
            f"Answer directly and concisely as a senior market analyst. "
            f"Reference the data above where relevant."
        )

        # Stream tokens so the user sees the response build word-by-word
        try:
            from analysis.llm import ask_llm_stream
            accumulated = ""
            upd("[dim]▌[/dim]")
            for token in ask_llm_stream(prompt, system=ANALYST_SYSTEM):
                accumulated += token
                upd(accumulated + "[dim]▌[/dim]")
            upd(RichMarkdown(accumulated))
        except Exception as e:
            upd(f"[red]{e}[/red]")


# ── Main App ──────────────────────────────────────────────────────────────────

class StockAnalystApp(App):
    """FinSight — Bloomberg Terminal TUI."""

    TITLE = "FINSIGHT"
    CSS = """
    Screen {
        background: #000000;
    }
    Header {
        background: #000000;
        color: #f0a500;
        border-bottom: solid #f0a500;
    }
    Footer {
        background: #0d0d0d;
        color: #444444;
    }
    Tab {
        background: #000000;
        color: #444444;
        padding: 0 2;
    }
    Tab.-active {
        background: #0d0d0d;
        color: #f0a500;
    }
    Button {
        border: tall #333333;
        color: #cccccc;
    }
    Button.-primary {
        background: #7a5200;
        color: #f0a500;
        border: tall #f0a500;
    }
    Button.-primary:hover {
        background: #f0a500;
        color: #000000;
    }
    Button.-success {
        background: #003311;
        color: #00cc44;
        border: tall #00cc44;
    }
    Button.-success:hover {
        background: #00cc44;
        color: #000000;
    }
    Button.-error {
        background: #330000;
        color: #cc2200;
        border: tall #cc2200;
    }
    Button.-error:hover {
        background: #cc2200;
        color: #ffffff;
    }
    Input {
        background: #0d0d0d;
        color: #cccccc;
        border: tall #333333;
    }
    Input:focus {
        border: tall #f0a500;
        color: white;
    }
    DataTable {
        background: #000000;
        color: #cccccc;
    }
    DataTable > .datatable--header {
        background: #0d0d0d;
        color: #f0a500;
        text-style: bold;
    }
    DataTable > .datatable--cursor {
        background: #1a0e00;
        color: #f0a500;
    }
    DataTable > .datatable--even-row {
        background: #050505;
    }
    TabbedContent {
        height: 1fr;
    }
    ContentSwitcher {
        height: 1fr;
    }
    TabPane {
        padding: 0 1;
        height: 1fr;
        background: #000000;
    }

    /* ── Overview ── */
    OverviewPane { height: 1fr; }

    #ov-index-bar {
        height: auto;
        margin-bottom: 1;
    }
    #ov-main {
        height: auto;
        margin-bottom: 1;
    }
    #ov-sector-chart {
        height: auto;
        width: 50%;
        border: solid #f0a500;
        background: #0d0d0d;
        padding: 1 1;
    }
    #ov-movers {
        height: auto;
        width: 50%;
        padding-left: 1;
    }
    #ov-gainers {
        height: auto;
        border: solid #f0a500;
        background: #0d0d0d;
        padding: 0 1;
        margin-bottom: 1;
    }
    #ov-losers {
        height: auto;
        border: solid #f0a500;
        background: #0d0d0d;
        padding: 0 1;
    }
    #ov-commentary-scroll {
        height: 1fr;
        min-height: 10;
        border: solid #f0a500;
        background: #0d0d0d;
        padding: 0 1;
    }

    /* ── Analyze ── */
    AnalyzePane { height: 1fr; }

    #an-input-row {
        height: 3;
        margin-bottom: 1;
    }
    #an-ticker { width: 1fr; }
    #an-btn { width: 12; margin-left: 1; }
    #an-main { height: auto; margin-bottom: 1; }
    #an-chart {
        height: auto;
        width: 60%;
        border: solid #f0a500;
        background: #0d0d0d;
        padding: 0 1;
    }
    #an-fund-scroll {
        height: auto;
        width: 40%;
        border: solid #f0a500;
        background: #0d0d0d;
        margin-left: 1;
    }
    #an-sentiment-scroll {
        height: auto;
        min-height: 6;
        border: solid #f0a500;
        background: #0d0d0d;
        margin-bottom: 1;
        padding: 0 1;
    }
    #an-analysis-scroll {
        height: 1fr;
        border: solid #f0a500;
        background: #0d0d0d;
        padding: 0 1;
    }

    /* ── Watchlist ── */
    WatchlistPane { height: 1fr; }

    #wl-input-row {
        height: 3;
        margin-bottom: 1;
    }
    #wl-input { width: 1fr; }
    #wl-table {
        height: 1fr;
        border: solid #f0a500;
    }
    #wl-stats {
        height: auto;
        background: #0d0d0d;
        margin-top: 1;
        padding: 0 1;
    }

    /* ── Scanner ── */
    ScannerPane { height: 1fr; }

    #sc-btn-row {
        height: 3;
        margin-bottom: 1;
    }
    #sc-status { width: 1fr; margin-top: 1; }
    #sc-table {
        height: 1fr;
        min-height: 10;
        border: solid #f0a500;
    }
    #sc-commentary-scroll {
        height: 1fr;
        min-height: 10;
        border: solid #f0a500;
        background: #0d0d0d;
        margin-top: 1;
        padding: 0 1;
    }

    /* ── Ask ── */
    AskPane { height: 1fr; }

    #ask-input-row {
        height: 3;
        margin-bottom: 1;
    }
    #ask-input { width: 1fr; }
    #ask-btn { width: 8; margin-left: 1; }
    #ask-response-scroll {
        height: 1fr;
        border: solid #f0a500;
        background: #0d0d0d;
        padding: 1;
    }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("ctrl+c", "quit", "Quit", show=False),
        Binding("r", "refresh_overview", "Refresh Overview"),
    ]

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        with TabbedContent():
            with TabPane("Overview [1]", id="tab-overview"):
                yield OverviewPane()
            with TabPane("Analyze [2]", id="tab-analyze"):
                yield AnalyzePane()
            with TabPane("Watchlist [3]", id="tab-watchlist"):
                yield WatchlistPane()
            with TabPane("Scanner [4]", id="tab-scanner"):
                yield ScannerPane()
            with TabPane("Ask AI [5]", id="tab-ask"):
                yield AskPane()
        yield Footer()

    def on_mount(self) -> None:
        self.sub_title = _market_status()
        self.set_focus(None)   # keep focus on the app so global key bindings (r, q) always fire
        self._warm_up_models()

    @work(thread=True)
    def _warm_up_models(self) -> None:
        """Pre-load both ML models in the background on startup.

        Writes progress directly into the Overview commentary panel so the
        user can see what's happening without needing toast notifications.
        """
        def set_commentary(msg: str) -> None:
            try:
                self.query_one("#ov-commentary", Static).update(msg)
            except Exception:
                pass

        try:
            self.call_from_thread(set_commentary,
                f"[dim]⏳ Loading sentiment classifier (iPwnds/finsentiment-distilbert)...[/dim]")
            from analysis.sentiment import _get_pipe as _get_sent_pipe
            _get_sent_pipe()

            self.call_from_thread(set_commentary,
                f"[dim]⏳ Loading analyst model (iPwnds/finanalyst-qwen1.5b) — this takes ~60-90s on first run...[/dim]")
            from analysis.llm import _get_pipe as _get_llm_pipe
            _get_llm_pipe()

            self.call_from_thread(set_commentary,
                f"[bold {BLM_GREEN}]✓ Models ready.[/bold {BLM_GREEN}] "
                f"Press [bold {BLM_ORANGE}]r[/bold {BLM_ORANGE}] to generate AI market commentary.")
        except Exception as e:
            self.call_from_thread(set_commentary, f"[red]Model load error: {e}[/red]")

    def action_refresh_overview(self) -> None:
        import analysis.llm as _llm_mod
        if _llm_mod._pipe is None:
            # Models still loading — tell the user instead of silently doing nothing
            try:
                self.query_one("#ov-commentary", Static).update(
                    f"[yellow]⏳ Models are still loading — please wait, "
                    f"then press [bold {BLM_ORANGE}]r[/bold {BLM_ORANGE}] again.[/yellow]"
                )
            except Exception:
                pass
            return
        # Give immediate feedback before the LLM generation starts (~30-60s)
        try:
            self.query_one("#ov-commentary", Static).update(
                f"[dim]⏳ Generating AI market commentary...[/dim]"
            )
        except Exception:
            pass
        try:
            self.query_one(OverviewPane).load_overview()
        except Exception:
            pass
