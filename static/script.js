/* ═══════════════════════════════════════════════════════════
   TrendSense AI — Dashboard Interactive Logic
   Plotly.js charts, API integration, animations
   ═══════════════════════════════════════════════════════════ */

// ── State ─────────────────────────────────────────────────
let currentTicker = '';
let analysisData = null;

// ── Plotly Theme ──────────────────────────────────────────
const PLOTLY_LAYOUT = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Inter, sans-serif', color: '#8888a0', size: 11 },
    margin: { t: 20, r: 20, b: 40, l: 60 },
    xaxis: {
        gridcolor: 'rgba(255,255,255,0.04)',
        linecolor: 'rgba(255,255,255,0.06)',
        tickfont: { size: 10 },
    },
    yaxis: {
        gridcolor: 'rgba(255,255,255,0.04)',
        linecolor: 'rgba(255,255,255,0.06)',
        tickfont: { size: 10 },
    },
    showlegend: true,
    legend: { bgcolor: 'rgba(0,0,0,0)', font: { size: 10, color: '#8888a0' } },
};

const PLOTLY_CONFIG = {
    displayModeBar: false,
    responsive: true,
};


// ── Utilities ─────────────────────────────────────────────

function showLoading(text = 'Analyzing market data...') {
    document.getElementById('loading-text').textContent = text;
    document.getElementById('loading-overlay').style.display = 'flex';
}

function hideLoading() {
    document.getElementById('loading-overlay').style.display = 'none';
}

function showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transform = 'translateX(40px)';
        toast.style.transition = '0.3s ease';
        setTimeout(() => toast.remove(), 300);
    }, 4000);
}

function formatPct(val) {
    return (val * 100).toFixed(2) + '%';
}

function formatMoney(val) {
    return '$' + val.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}


// ── Enter Key Support ─────────────────────────────────────
document.getElementById('ticker-input').addEventListener('keydown', (e) => {
    if (e.key === 'Enter') runAnalysis();
});


// ── Analysis Pipeline ─────────────────────────────────────

async function runAnalysis() {
    const input = document.getElementById('ticker-input');
    const ticker = input.value.trim().toUpperCase();

    if (!ticker) {
        showToast('Please enter a ticker symbol', 'error');
        input.focus();
        return;
    }

    currentTicker = ticker;
    showLoading(`Analyzing ${ticker}... Training ML model`);

    try {
        const res = await fetch(`/api/analyze/${ticker}`);
        const data = await res.json();

        if (!data.success) {
            throw new Error(data.error || 'Analysis failed');
        }

        analysisData = data;
        renderResults(data);
        document.getElementById('backtest-btn').disabled = false;
        showToast(`Analysis complete for ${ticker}`, 'success');
    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
        console.error(err);
    } finally {
        hideLoading();
    }
}


// ── Render Results ────────────────────────────────────────

function renderResults(data) {
    // Hide landing, show results
    document.getElementById('landing').style.display = 'none';
    document.getElementById('results').style.display = 'grid';
    document.getElementById('backtest-results').style.display = 'none';

    const signal = data.signal;
    const prediction = data.prediction;
    const chart = data.chart_data;

    // ── Signal Card ──────────────────────────────────────
    document.getElementById('result-ticker').textContent = data.ticker;

    const badge = document.getElementById('signal-badge');
    badge.textContent = signal.signal;
    badge.className = 'signal-badge ' + signal.signal.toLowerCase();

    document.getElementById('prediction-value').textContent = signal.prediction;
    document.getElementById('confidence-value').textContent = formatPct(signal.confidence);
    document.getElementById('accuracy-value').textContent = formatPct(data.model.accuracy);
    document.getElementById('date-value').textContent = signal.timestamp;

    // Confirmations
    const list = document.getElementById('confirmation-list');
    list.innerHTML = '';
    if (signal.supporting_indicators && signal.supporting_indicators.length > 0) {
        signal.supporting_indicators.forEach(ind => {
            const li = document.createElement('li');
            li.textContent = ind;
            list.appendChild(li);
        });
        document.getElementById('confirmations').style.display = 'block';
    } else {
        document.getElementById('confirmations').style.display = 'none';
    }

    // ── Probability Bars ─────────────────────────────────
    const probBars = document.getElementById('prob-bars');
    probBars.innerHTML = '';
    const probs = prediction.probabilities;
    const probOrder = ['Uptrend', 'Sideways', 'Downtrend'];
    probOrder.forEach(cls => {
        const p = probs[cls] || 0;
        const cssClass = cls.toLowerCase();
        probBars.innerHTML += `
            <div class="prob-row">
                <span class="prob-label">${cls}</span>
                <div class="prob-bar-bg">
                    <div class="prob-bar-fill ${cssClass}" style="width: 0%"></div>
                </div>
                <span class="prob-pct">${(p * 100).toFixed(1)}%</span>
            </div>
        `;
    });

    // Animate bars
    requestAnimationFrame(() => {
        setTimeout(() => {
            probOrder.forEach((cls, i) => {
                const bar = probBars.querySelectorAll('.prob-bar-fill')[i];
                bar.style.width = ((probs[cls] || 0) * 100).toFixed(1) + '%';
            });
        }, 100);
    });

    // ── Candlestick Chart ────────────────────────────────
    renderCandlestick(chart);

    // ── RSI Chart ────────────────────────────────────────
    renderRSI(chart);

    // ── MACD Chart ───────────────────────────────────────
    renderMACD(chart);

    // ── Feature Importance ───────────────────────────────
    renderFeatureImportance(data.model.feature_importances);

    // ── Indicator Table ──────────────────────────────────
    renderIndicatorTable(signal.indicator_summary);
}


// ── Candlestick Chart ─────────────────────────────────────

function renderCandlestick(chart) {
    const traces = [
        {
            type: 'candlestick',
            x: chart.dates,
            open: chart.open,
            high: chart.high,
            low: chart.low,
            close: chart.close,
            name: 'OHLC',
            increasing: { line: { color: '#10b981' }, fillcolor: '#10b981' },
            decreasing: { line: { color: '#ef4444' }, fillcolor: '#ef4444' },
        },
    ];

    if (chart.sma_20 && chart.sma_20.length) {
        traces.push({
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: chart.sma_20,
            name: 'SMA 20',
            line: { color: '#6366f1', width: 1.5 },
        });
    }

    if (chart.sma_50 && chart.sma_50.length) {
        traces.push({
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: chart.sma_50,
            name: 'SMA 50',
            line: { color: '#f59e0b', width: 1.5 },
        });
    }

    if (chart.bb_upper && chart.bb_upper.length) {
        traces.push({
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: chart.bb_upper,
            name: 'BB Upper',
            line: { color: 'rgba(139,92,246,0.4)', width: 1, dash: 'dot' },
        });
        traces.push({
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: chart.bb_lower,
            name: 'BB Lower',
            line: { color: 'rgba(139,92,246,0.4)', width: 1, dash: 'dot' },
            fill: 'tonexty',
            fillcolor: 'rgba(139,92,246,0.04)',
        });
    }

    const layout = {
        ...PLOTLY_LAYOUT,
        xaxis: { ...PLOTLY_LAYOUT.xaxis, rangeslider: { visible: false } },
        yaxis: { ...PLOTLY_LAYOUT.yaxis, title: 'Price ($)' },
    };

    Plotly.newPlot('candlestick-chart', traces, layout, PLOTLY_CONFIG);
}


// ── RSI Chart ─────────────────────────────────────────────

function renderRSI(chart) {
    if (!chart.rsi || !chart.rsi.length) return;

    const traces = [
        {
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: chart.rsi,
            name: 'RSI',
            line: { color: '#6366f1', width: 2 },
            fill: 'tozeroy',
            fillcolor: 'rgba(99,102,241,0.08)',
        },
        {
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: Array(chart.dates.length).fill(70),
            name: 'Overbought',
            line: { color: 'rgba(239,68,68,0.5)', width: 1, dash: 'dash' },
        },
        {
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: Array(chart.dates.length).fill(30),
            name: 'Oversold',
            line: { color: 'rgba(16,185,129,0.5)', width: 1, dash: 'dash' },
        },
    ];

    const layout = {
        ...PLOTLY_LAYOUT,
        yaxis: { ...PLOTLY_LAYOUT.yaxis, range: [0, 100], title: 'RSI' },
    };

    Plotly.newPlot('rsi-chart', traces, layout, PLOTLY_CONFIG);
}


// ── MACD Chart ────────────────────────────────────────────

function renderMACD(chart) {
    if (!chart.macd || !chart.macd.length) return;

    const histogram = chart.macd.map((m, i) => m - (chart.macd_signal[i] || 0));
    const colors = histogram.map(v => v >= 0 ? 'rgba(16,185,129,0.6)' : 'rgba(239,68,68,0.6)');

    const traces = [
        {
            type: 'bar',
            x: chart.dates, y: histogram,
            name: 'Histogram',
            marker: { color: colors },
        },
        {
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: chart.macd,
            name: 'MACD',
            line: { color: '#6366f1', width: 1.5 },
        },
        {
            type: 'scatter', mode: 'lines',
            x: chart.dates, y: chart.macd_signal,
            name: 'Signal',
            line: { color: '#f59e0b', width: 1.5 },
        },
    ];

    const layout = {
        ...PLOTLY_LAYOUT,
        yaxis: { ...PLOTLY_LAYOUT.yaxis, title: 'MACD' },
        barmode: 'relative',
    };

    Plotly.newPlot('macd-chart', traces, layout, PLOTLY_CONFIG);
}


// ── Feature Importance ────────────────────────────────────

function renderFeatureImportance(importances) {
    if (!importances) return;

    const entries = Object.entries(importances).slice(0, 10).reverse();
    const names = entries.map(e => e[0]);
    const values = entries.map(e => e[1]);

    const traces = [{
        type: 'bar',
        x: values,
        y: names,
        orientation: 'h',
        marker: {
            color: values.map((v, i) =>
                `rgba(${99 + i * 10}, ${102 + i * 5}, 241, ${0.5 + i * 0.05})`
            ),
            line: { color: 'rgba(99,102,241,0.8)', width: 1 },
        },
    }];

    const layout = {
        ...PLOTLY_LAYOUT,
        xaxis: { ...PLOTLY_LAYOUT.xaxis, title: 'Importance' },
        yaxis: { ...PLOTLY_LAYOUT.yaxis, tickfont: { family: 'JetBrains Mono, monospace', size: 10 } },
        showlegend: false,
    };

    Plotly.newPlot('feature-chart', traces, layout, PLOTLY_CONFIG);
}


// ── Indicator Table ───────────────────────────────────────

function renderIndicatorTable(indicators) {
    const container = document.getElementById('indicator-table');
    container.innerHTML = '';

    if (!indicators) return;

    Object.entries(indicators).forEach(([key, val]) => {
        container.innerHTML += `
            <div class="indicator-item">
                <span class="indicator-name">${key}</span>
                <span class="indicator-val">${typeof val === 'number' ? val.toFixed(4) : val}</span>
            </div>
        `;
    });
}


// ── Backtest ──────────────────────────────────────────────

async function runBacktest() {
    if (!currentTicker) {
        showToast('Run analysis first', 'error');
        return;
    }

    showLoading(`Backtesting ${currentTicker}...`);

    try {
        const res = await fetch(`/api/backtest/${currentTicker}`);
        const data = await res.json();

        if (!data.success) throw new Error(data.error || 'Backtest failed');

        renderBacktest(data.backtest);
        showToast(`Backtest complete for ${currentTicker}`, 'success');
    } catch (err) {
        showToast(`Error: ${err.message}`, 'error');
        console.error(err);
    } finally {
        hideLoading();
    }
}


// ── Render Backtest ───────────────────────────────────────

function renderBacktest(bt) {
    document.getElementById('backtest-results').style.display = 'grid';

    // ── Metrics ──────────────────────────────────────────
    const metrics = [
        { icon: '💰', label: 'Final Value', value: formatMoney(bt.final_value), cls: bt.total_return >= 0 ? 'positive' : 'negative' },
        { icon: '📈', label: 'Strategy Return', value: formatPct(bt.total_return), cls: bt.total_return >= 0 ? 'positive' : 'negative' },
        { icon: '📊', label: 'Benchmark Return', value: formatPct(bt.benchmark_return), cls: bt.benchmark_return >= 0 ? 'positive' : 'negative' },
        { icon: '📐', label: 'Sharpe Ratio', value: bt.sharpe_ratio.toFixed(2), cls: bt.sharpe_ratio >= 1 ? 'positive' : '' },
        { icon: '⚠️', label: 'Max Drawdown', value: formatPct(bt.max_drawdown), cls: 'negative' },
        { icon: '🎯', label: 'Win Rate', value: formatPct(bt.win_rate), cls: bt.win_rate >= 0.5 ? 'positive' : '' },
        { icon: '🔄', label: 'Total Trades', value: bt.total_trades, cls: '' },
        { icon: '✅', label: 'Winning', value: bt.winning_trades, cls: 'positive' },
        { icon: '❌', label: 'Losing', value: bt.losing_trades, cls: 'negative' },
    ];

    const grid = document.getElementById('metrics-grid');
    grid.innerHTML = metrics.map(m => `
        <div class="metric-card">
            <div class="metric-icon">${m.icon}</div>
            <div class="metric-value ${m.cls}">${m.value}</div>
            <div class="metric-label">${m.label}</div>
        </div>
    `).join('');

    // ── Equity Chart ─────────────────────────────────────
    const traces = [
        {
            type: 'scatter', mode: 'lines',
            x: bt.equity_dates, y: bt.equity_curve,
            name: 'Strategy',
            line: { color: '#6366f1', width: 2 },
            fill: 'tozeroy',
            fillcolor: 'rgba(99,102,241,0.08)',
        },
        {
            type: 'scatter', mode: 'lines',
            x: bt.equity_dates, y: bt.benchmark_curve,
            name: 'Buy & Hold',
            line: { color: '#8888a0', width: 1.5, dash: 'dash' },
        },
    ];

    const layout = {
        ...PLOTLY_LAYOUT,
        yaxis: { ...PLOTLY_LAYOUT.yaxis, title: 'Portfolio Value ($)' },
    };

    Plotly.newPlot('equity-chart', traces, layout, PLOTLY_CONFIG);

    // ── Trade Log ────────────────────────────────────────
    const logContainer = document.getElementById('trade-log');
    if (bt.trade_log && bt.trade_log.length > 0) {
        logContainer.innerHTML = `
            <div class="trade-row" style="font-weight:600; color:var(--text-muted); font-size:0.72rem; text-transform:uppercase; letter-spacing:0.5px;">
                <span>Date</span><span>Action</span><span>Price</span><span>Shares</span><span>Portfolio</span>
            </div>
        ` + bt.trade_log.map(t => `
            <div class="trade-row">
                <span class="date">${t.date}</span>
                <span class="action ${t.action.includes('BUY') ? 'buy' : 'sell'}">${t.action}</span>
                <span class="price">${formatMoney(t.price)}</span>
                <span class="shares">${t.shares}</span>
                <span class="portfolio">${formatMoney(t.portfolio_value)}</span>
            </div>
        `).join('');
    } else {
        logContainer.innerHTML = '<p style="color:var(--text-muted); text-align:center; padding:20px;">No trades executed</p>';
    }

    // Scroll to backtest
    document.getElementById('backtest-results').scrollIntoView({ behavior: 'smooth' });
}
