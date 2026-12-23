// ── Config ──────────────────────────────────────────────────────────
// Same-origin in deployment; API port 8000 when using VS Code Live Server
// (typically 5500), or when opening the HTML directly from disk.
const IS_LOCAL = ['localhost', '127.0.0.1'].includes(location.hostname);
const API = window.PROPPREDICT_API_URL ||
    (location.protocol === 'file:' || (IS_LOCAL && location.port !== '8000')
        ? 'http://127.0.0.1:8000' : location.origin);
function numberValue(id, fallback) {
    const raw = document.getElementById(id).value;
    if (raw === '') return fallback;
    const parsed = Number(raw);
    return Number.isFinite(parsed) ? parsed : fallback;
}
async function fetchJson(url, options = {}) {
    const response = await fetch(url, options);
    if (!response.ok) {
        let message = `Server returned HTTP ${response.status}`;
        try {
            const details = await response.json();
            message = typeof details.detail === 'string' ? details.detail :
                (Array.isArray(details.detail) && details.detail.length
                    ? describeError(details.detail[0]) : message);
        } catch {}
        const error = new Error(message);
        error.status = response.status;
        throw error;
    }
    return response.json();
}
function describeError(item) {
    const field = (item.loc || []).filter(part => part !== 'body').join('.');
    return field ? `${field}: ${item.msg}` : (item.msg || 'Invalid input');
}
function showMessage(id, text) {
    const box = document.getElementById(id);
    box.innerText = text || '';
    box.classList.toggle('hidden', !text);
}
function postJson(endpoint, payload) {
    return fetchJson(`${API}${endpoint}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
    });
}

// ── State ───────────────────────────────────────────────────────────
let currentMode = 'india';
let chartInstance = null, futureChartInst = null, rentBuyChartInst = null, radarChartInst = null;
let lastPredictionPrice = 0, lastCurrency = 'INR';
let bulkDataCache = [];
let compareModeA = 'india', compareModeB = 'india';
let modelInfo = null;

// ── Load model details (also tells us whether the API is running) ─────
window.addEventListener('load', async () => {
    document.getElementById('api-address').innerText = API;
    ['india', 'usa'].forEach(mode => {
        document.getElementById(`template-${mode}`).href = `${API}/template/${mode}`;
    });
    try {
        modelInfo = await fetchJson(`${API}/models`, { signal: AbortSignal.timeout(5000) });
    } catch {
        document.getElementById('api-banner').classList.remove('hidden');
    }
    showModelInfo();
    fetchLivePreview();
});

function showModelInfo() {
    const info = modelInfo && modelInfo[currentMode];
    const ticker = document.getElementById('ticker');
    if (!info) { ticker.innerText = 'Not connected'; return; }
    ticker.innerText = info.source === 'synthetic demo' ? 'Synthetic demo' : 'Real CSV';
    const cities = (modelInfo.india.known_labels.city || []);
    const list = document.getElementById('known-cities');
    list.replaceChildren(...(currentMode === 'india' ? cities : []).map(city => {
        const option = document.createElement('option'); option.value = city; return option;
    }));
    document.getElementById('city-hint').innerText = currentMode === 'india'
        ? `Cities in the training data: ${cities.slice(0, 12).join(', ')}${cities.length > 12 ? '…' : ''}`
        : 'Used only for the growth scenario. The US estimate uses the ZIP code below.';
}

// ── Mode switching ───────────────────────────────────────────────────
function setMode(mode) {
    currentMode = mode;
    const india = mode === 'india';
    document.getElementById('btn-in').setAttribute('aria-pressed', india);
    document.getElementById('btn-us').setAttribute('aria-pressed', !india);
    document.getElementById('city-label').innerText = india ? 'City' : 'State';
    document.getElementById('city_state').value = india ? 'Bengaluru' : 'California';
    const baths = document.getElementById('baths');
    baths.step = india ? '1' : '0.5';
    if (india && baths.value) baths.value = Math.round(Number(baths.value));
    document.getElementById('calc_rate').value = india ? 8.5 : 6.5;
    document.getElementById('calc_growth').value = india ? 7 : 4;
    showMessage('form-error', '');
    showModelInfo();
    if (mode === 'india') {
        document.getElementById('btn-in').className = "px-4 py-2 rounded-lg bg-electric text-white font-semibold transition-all shadow-[0_0_15px_rgba(67,97,238,0.5)]";
        document.getElementById('btn-us').className  = "px-4 py-2 rounded-lg bg-white/10 text-white font-semibold";
        document.getElementById('hero-accent').className = "text-transparent bg-clip-text bg-gradient-to-r from-violet to-cyan";
        document.getElementById('india-specific-1').classList.remove('hidden');
        document.getElementById('india-specific-2').classList.remove('hidden');
        document.getElementById('us-specific-1').classList.add('hidden');
        document.getElementById('us-specific-2').classList.add('hidden');
        document.getElementById('calc_rent').value = 25000;
    } else {
        document.getElementById('btn-us').className  = "px-4 py-2 rounded-lg bg-gold text-white font-semibold transition-all shadow-[0_0_15px_rgba(247,37,133,0.5)]";
        document.getElementById('btn-in').className  = "px-4 py-2 rounded-lg bg-white/10 text-white font-semibold";
        document.getElementById('hero-accent').className = "text-transparent bg-clip-text bg-gradient-to-r from-gold to-electric";
        document.getElementById('india-specific-1').classList.add('hidden');
        document.getElementById('india-specific-2').classList.add('hidden');
        document.getElementById('us-specific-1').classList.remove('hidden');
        document.getElementById('us-specific-2').classList.remove('hidden');
        document.getElementById('calc_rent').value = 2500;
    }
    debouncedPreview();
}

// ── Debounce helper ──────────────────────────────────────────────────
function debounce(fn, delay) {
    let timer;
    return function (...args) { clearTimeout(timer); timer = setTimeout(() => fn.apply(this, args), delay); };
}

// ── Live preview ─────────────────────────────────────────────────────
let previewRequest = 0;  // answers can arrive out of order; only show the latest
async function fetchLivePreview() {
    const request = ++previewRequest;
    const area = parseFloat(document.getElementById('area').value);
    if (!area || area < 200) return;
    const pill    = document.getElementById('live-preview-pill');
    const spinner = document.getElementById('live-spinner');
    const priceEl = document.getElementById('live-price');
    const rangeEl = document.getElementById('live-range');
    pill.classList.add('live-loading'); spinner.classList.remove('hidden'); priceEl.innerText = '...';
    const payload = buildPayload(0);
    try {
        const data = await postJson(`/predict/${currentMode}`, payload);
        if (request !== previewRequest) return;
        priceEl.innerText = formatMoney(data.prediction, data.currency);
        rangeEl.innerText = formatMoney(data.range_low, data.currency) + ' – ' + formatMoney(data.range_high, data.currency);
    } catch {
        if (request !== previewRequest) return;
        priceEl.innerText = 'Preview unavailable'; rangeEl.innerText = '—';
    } finally { if (request === previewRequest) { pill.classList.remove('live-loading'); spinner.classList.add('hidden'); } }
}
const debouncedPreview = debounce(fetchLivePreview, 500);
document.getElementById('pred-form').addEventListener('input', () => debouncedPreview());
document.getElementById('pred-form').addEventListener('change', () => debouncedPreview());

// ── Build prediction payload ─────────────────────────────────────────
function buildPayload(listingPrice) {
    if (currentMode === 'india') {
        return {
            area:          numberValue('area', 1200),
            bedrooms:      numberValue('beds', 2),
            bathrooms:     numberValue('baths', 1),
            floor:         numberValue('floor', 5),
            total_floors:  numberValue('total_floors', 15),
            dist_metro:    numberValue('dist_metro', 3.0),
            dist_bus:      numberValue('dist_bus', 2.0),
            dist_railway:  numberValue('dist_railway', 5.0),
            dist_highway:  numberValue('dist_highway', 3.0),
            dist_it_park:  numberValue('dist_it', 5.0),
            dist_school:   numberValue('dist_school', 1.5),
            age_years:     numberValue('age_years', 5),
            rera_approved: numberValue('rera_approved', 1),
            listing_price: listingPrice,
            city:          document.getElementById('city_state').value.trim() || 'Unknown',
            facing: document.getElementById('facing').value, builder: document.getElementById('builder').value,
        };
    } else {
        const yb = numberValue('year_built', 1995);
        return {
            area:               numberValue('area', 1200),
            lot_area:           numberValue('lot_area', 6000),
            bedrooms:           numberValue('beds', 2),
            bathrooms:          numberValue('baths', 1),
            year_built:         yb, year_remodeled: numberValue('year_remodeled', 2000),
            school_rating:      numberValue('school_rating', 7),
            walk_score:         numberValue('walk_score', 65),
            transit_score:      numberValue('transit_score', 50),
            bike_score:         numberValue('bike_score', 50),
            flood_zone:        numberValue('flood_zone', 0),
            fire_zone:         numberValue('fire_zone', 0),
            hoa_fees:          numberValue('hoa_fees', 150),
            commute_time:      numberValue('commute_time', 30),
            bsmt_total_sqft:   numberValue('bsmt_total_sqft', 800),
            bsmt_finished_sqft: numberValue('bsmt_finished_sqft', 600),
            hvac_age:          numberValue('hvac_age', 5),
            listing_price: listingPrice, zipcode: numberValue('zipcode', 90210),
        };
    }
}

// ── Step nav ─────────────────────────────────────────────────────────
// Check the visible fields of a step; hidden country-specific ones don't apply.
function stepIsValid(step) {
    const fields = [...document.querySelectorAll(`#step-${step} input, #step-${step} select`)];
    const invalid = fields.find(el => el.offsetParent !== null && !el.checkValidity());
    if (invalid) invalid.reportValidity();
    return !invalid;
}

function nextStep(step) {
    if (step === 2 && !stepIsValid(1)) return;
    showMessage('form-error', '');
    document.querySelectorAll('.step-panel').forEach(el => el.classList.remove('active'));
    document.getElementById(`step-${step}`).classList.add('active');
    if (step === 2) document.getElementById('prog-2').classList.replace('bg-white/20', 'bg-cyan');
}

function resetForm() {
    document.getElementById('results').classList.add('hidden');
    document.getElementById('advanced-results').classList.add('hidden');
    document.getElementById('pred-form').classList.remove('hidden');
    nextStep(1);
    document.getElementById('prog-2').classList.replace('bg-cyan', 'bg-white/20');
    document.getElementById('prog-3').classList.replace('bg-cyan', 'bg-white/20');
    window.scrollTo(0, 0);
}

// ── Formatting ───────────────────────────────────────────────────────
function formatMoney(amount, currency) {
    return new Intl.NumberFormat(currency === 'INR' ? 'en-IN' : 'en-US', {
        style: 'currency', currency, maximumFractionDigits: 0
    }).format(amount);
}

function compactMoney(amount) {
    return new Intl.NumberFormat(lastCurrency === 'INR' ? 'en-IN' : 'en-US', {
        style: 'currency', currency: lastCurrency, notation: 'compact', maximumFractionDigits: 1
    }).format(amount);
}

function animateValue(id, start, end, duration, currency) {
    const obj = document.getElementById(id);
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        obj.innerText = formatMoney(end, currency);
        return;
    }
    let startTimestamp = null;
    const step = (timestamp) => {
        if (!startTimestamp) startTimestamp = timestamp;
        const progress = Math.min((timestamp - startTimestamp) / duration, 1);
        obj.innerHTML = formatMoney(Math.floor(progress * (2 - progress) * (end - start) + start), currency);
        if (progress < 1) window.requestAnimationFrame(step);
        else obj.innerHTML = formatMoney(end, currency);
    };
    window.requestAnimationFrame(step);
}

// ── Main form submit ─────────────────────────────────────────────────
async function submitForm() {
    if (!document.getElementById('step-2').classList.contains('active')) return nextStep(2);
    if (!stepIsValid(2)) return;
    showMessage('form-error', '');
    const btn = document.getElementById('run-model-btn');
    const orig = btn.innerHTML;
    btn.innerHTML = `<svg class="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24"><circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path></svg> Processing...`;
    btn.disabled = true;
    const listingPrice = parseFloat(document.getElementById('listing_price').value) || 0;
    const cityState    = document.getElementById('city_state').value.trim() || 'Unknown';
    const payload      = buildPayload(listingPrice);
    let data;
    try {
        data = await postJson(`/predict/${currentMode}`, payload);
    } catch (err) {
        const hint = err.status === 422 || err.status === 400
            ? 'Review the property details and try again.'
            : 'Check that the API server is running.';
        showMessage('form-error', `Prediction could not be completed: ${err.message}\n${hint}`);
        btn.innerHTML = orig; btn.disabled = false;
        return;
    }
    lastPredictionPrice = data.prediction; lastCurrency = data.currency;
    document.getElementById('pred-form').classList.add('hidden');
    document.getElementById('results').classList.remove('hidden');
    document.getElementById('advanced-results').classList.remove('hidden');
    document.getElementById('prog-3').classList.replace('bg-white/20', 'bg-cyan');
    const warnings = document.getElementById('input-warnings');
    warnings.classList.toggle('hidden', !data.warnings.length);
    warnings.replaceChildren(...data.warnings.map(text => {
        const item = document.createElement('li'); item.innerText = text; return item;
    }));
    animateValue('final-price', 0, data.prediction, 1500, data.currency);
    document.getElementById('range-low').innerText  = formatMoney(data.range_low,  data.currency);
    document.getElementById('range-high').innerText = formatMoney(data.range_high, data.currency);
    document.getElementById('model-source').innerText = data.data_source === 'synthetic demo'
        ? 'DEMO ESTIMATE — trained on synthetic examples, not real market prices'
        : `Trained on ${data.data_source}; verify against comparable local sales`;
    document.getElementById('explanation-scope').innerText = data.explanation_scope === 'unavailable'
        ? 'Feature explanations unavailable' : `Approximate % effect of each input (SHAP, ${data.explanation_scope})`;
    renderShapChart(data.shap_values || []);
    handleNegotiation(data.negotiation, data.currency);
    document.getElementById('inv-score-val').innerText = '—';
    document.getElementById('inv-verdict').innerText = 'Enter assumptions above and click Calculate Scenario Score.';
    setGauge(0);
    runFuturePrice(data.prediction, cityState);
    runRentVsBuy();
    btn.innerHTML = orig; btn.disabled = false;
}

// ── SHAP chart ───────────────────────────────────────────────────────
function renderShapChart(shapData) {
    const ctx = document.getElementById('shapChart').getContext('2d');
    if (chartInstance) chartInstance.destroy();
    if (!shapData.length) return;
    if (typeof Chart === 'undefined') {
        document.getElementById('shap-fallback').classList.remove('hidden');
        return;
    }
    document.getElementById('shap-fallback').classList.add('hidden');
    chartInstance = new Chart(ctx, {
        type: 'bar',
        data: {
            labels: shapData.map(d => d.feature),
            datasets: [{ data: shapData.map(d => d.impact_pct), backgroundColor: shapData.map(d => d.impact > 0 ? 'rgba(76,201,240,0.8)' : 'rgba(247,37,133,0.8)') }]
        },
        options: { indexAxis: 'y', plugins: { legend: { display: false } }, scales: { x: { grid: { color: 'rgba(255,255,255,0.1)' }, ticks: { color: '#9ca3af', callback: v => `${v}%` } }, y: { grid: { display: false }, ticks: { color: '#9ca3af' } } } }
    });
}

// ── Negotiation ──────────────────────────────────────────────────────
function handleNegotiation(neg, currency) {
    const card = document.getElementById('neg-card');
    if (neg) {
        card.classList.remove('hidden');
        document.getElementById('neg-diff').innerText  = neg.diff_pct + '%';
        document.getElementById('neg-offer').innerText = formatMoney(neg.suggested_offer, currency);
        document.getElementById('neg-advice').innerText = neg.advice;
        const badge = document.getElementById('neg-badge');
        badge.className = `inline-block px-4 py-1 rounded-full text-sm font-bold mb-4 text-white ${neg.status === 'Overpriced' ? 'bg-status-red' : neg.status === 'Underpriced' ? 'bg-status-green' : 'bg-status-amber'}`;
        badge.innerText = neg.status;
    } else { card.classList.add('hidden'); }
}

// ── Investment score ─────────────────────────────────────────────────
// The needle hangs down at 0deg, so 90deg points left (score 0) and 270deg right (100).
function setGauge(score) {
    document.getElementById('gauge-needle').style.transform = `rotate(${90 + score * 1.8}deg)`;
}
async function runInvestmentScore() {
    const scoreEl = document.getElementById('inv-score-val');
    const verdictEl = document.getElementById('inv-verdict');
    const listingPrice = Number(document.getElementById('listing_price').value);
    const growthRaw = document.getElementById('inv_cagr').value.trim();
    const yieldRaw = document.getElementById('inv_yield').value.trim();
    const infraRaw = document.getElementById('inv_infra').value.trim();
    if (!lastPredictionPrice || !listingPrice || listingPrice <= 0 ||
        growthRaw === '' || yieldRaw === '' || infraRaw === '') {
        scoreEl.innerText = '—'; setGauge(0);
        verdictEl.innerText = 'Provide the listing price, growth, rental yield and infrastructure rating.';
        return;
    }
    const growth = Number(growthRaw), rentalYield = Number(yieldRaw), infrastructure = Number(infraRaw);
    if (![growth, rentalYield, infrastructure].every(Number.isFinite) ||
        growth < 0 || growth > 30 || rentalYield < 0 || rentalYield > 20 ||
        infrastructure < 0 || infrastructure > 10) {
        scoreEl.innerText = '—'; setGauge(0);
        verdictEl.innerText = 'Use growth 0–30%, yield 0–20%, and infrastructure 0–10.';
        return;
    }
    let data;
    try {
        data = await postJson('/score/investment', {
            predicted_price: lastPredictionPrice,
            locality_cagr: growth / 100,
            rental_yield: rentalYield / 100,
            infrastructure_score: infrastructure / 10,
            price_vs_fair_value: (listingPrice - lastPredictionPrice) / lastPredictionPrice
        });
    } catch (err) {
        scoreEl.innerText = '—'; setGauge(0);
        verdictEl.innerText = `Unavailable: ${err.message}`;
        return;
    }
    scoreEl.innerText = `${data.investment_score} / 100`;
    verdictEl.innerText = `${data.verdict} — illustrative scenario only`;
    verdictEl.style.color = data.color === 'green' ? '#10B981' : data.color === 'red' ? '#EF4444' : data.color === 'cyan' ? '#4CC9F0' : '#F59E0B';
    setGauge(data.investment_score);
}

// ── Future price ─────────────────────────────────────────────────────
async function runFuturePrice(prediction, city) {
    let data;
    try {
        data = await postJson('/predict/future', { current_price: prediction, city_or_state: city, years: 5 });
    } catch (err) {
        document.getElementById('future-sub').innerText = `Unavailable: ${err.message}`;
        return;
    }
    document.getElementById('future-sub').innerText = `Illustrative (not ML forecast): assumed CAGR of ${(data.cagr_used * 100).toFixed(1)}%`;
    if (typeof Chart === 'undefined') {
        document.getElementById('future-sub').innerText += ' (Chart.js unavailable)';
        return;
    }
    const ctx = document.getElementById('futureChart').getContext('2d');
    if (futureChartInst) futureChartInst.destroy();
    futureChartInst = new Chart(ctx, {
        type: 'line',
        data: { labels: data.projections.map(d => 'Year ' + d.year), datasets: [{ label: 'Projected Value', data: data.projections.map(d => d.price), borderColor: '#7209B7', backgroundColor: 'rgba(114,9,183,0.2)', fill: true, tension: 0.4 }] },
        options: { plugins: { legend: { display: false } }, scales: { x: { ticks: { color: '#9ca3af' } }, y: { ticks: { color: '#9ca3af', callback: compactMoney } } } }
    });
}

// ── Rent vs Buy ──────────────────────────────────────────────────────
async function runRentVsBuy() {
    if (!lastPredictionPrice) return;
    const rentAmt = numberValue('calc_rent', currentMode === 'india' ? 25000 : 2500);
    const downPct = numberValue('calc_down', 20) / 100;
    let data;
    try {
        data = await postJson('/calc/rent-vs-buy', {
            property_price: lastPredictionPrice, monthly_rent: rentAmt, down_payment_pct: downPct,
            loan_interest_rate: numberValue('calc_rate', 8.5) / 100,
            loan_tenure_years: currentMode === 'india' ? 20 : 30,
            annual_price_growth: numberValue('calc_growth', 7) / 100,
            annual_rent_growth: 0.05,
            annual_upkeep_pct: numberValue('calc_upkeep', 1.5) / 100,
            investment_return: numberValue('calc_return', 6) / 100,
            currency: lastCurrency
        });
    } catch (err) {
        document.getElementById('rent-buy-verdict').innerText = `Unavailable: ${err.message}`;
        return;
    }
    document.getElementById('rent-buy-verdict').innerText = data.verdict + ' (Illustrative; assumes 5% purchase costs and 5% yearly rent growth.)';
    if (typeof Chart === 'undefined') {
        document.getElementById('rent-buy-verdict').innerText += ' (Chart.js unavailable)';
        return;
    }
    const ctx = document.getElementById('rentBuyChart').getContext('2d');
    if (rentBuyChartInst) rentBuyChartInst.destroy();
    rentBuyChartInst = new Chart(ctx, {
        type: 'line',
        data: {
            labels: data.yearly_data.map(d => 'Yr ' + d.year),
            datasets: [
                { label: 'Net Buying Cost', data: data.yearly_data.map(d => d.buy_net_cost), borderColor: '#4361EE', tension: 0.1 },
                { label: 'Net Renting Cost', data: data.yearly_data.map(d => d.rent_net_cost), borderColor: '#F72585', tension: 0.1 }
            ]
        },
        options: {
            plugins: {
                legend: { labels: { color: 'white' } },
                annotation: { annotations: data.breakeven_year ? { line1: { type: 'line', xMin: data.breakeven_year - 1, xMax: data.breakeven_year - 1, borderColor: '#4CC9F0', borderWidth: 2, borderDash: [5, 5] } } : {} }
            },
            scales: { y: { ticks: { color: '#9ca3af', callback: compactMoney }, grid: { color: 'rgba(255,255,255,0.1)' } }, x: { ticks: { color: '#9ca3af' }, grid: { display: false } } }
        }
    });
}

// ── Bulk predictions ─────────────────────────────────────────────────
let selectedFile = null;
function handleFileUpload(event) { selectedFile = event.target.files[0]; if (selectedFile) document.getElementById('file-name').innerText = selectedFile.name; }

async function uploadBulk() {
    if (!selectedFile) return showMessage('bulk-error', 'Please select a CSV.');
    showMessage('bulk-error', '');
    document.getElementById('bulk-results').classList.add('hidden');
    const mode = document.querySelector('input[name="bulk-mode"]:checked').value;
    const btn = document.getElementById('btn-bulk'); const orig = btn.innerHTML;
    btn.innerHTML = 'Processing...'; btn.disabled = true;
    const formData = new FormData(); formData.append('file', selectedFile);
    let data;
    try {
        data = await fetchJson(`${API}/predict/bulk?mode=${mode}`, { method: 'POST', body: formData });
    } catch (err) {
        showMessage('bulk-error', `Bulk prediction failed: ${err.message}`);
        btn.innerHTML = orig; btn.disabled = false;
        return;
    }
    bulkDataCache = data.predictions;
    document.getElementById('bulk-results').classList.remove('hidden');
    document.getElementById('bulk-count').innerText = data.total_rows;
    const tbody = document.getElementById('bulk-table-body'); tbody.innerHTML = '';
    const currency = mode === 'india' ? 'INR' : 'USD';
    data.predictions.slice(0, 100).forEach(row => {
        const tr = document.createElement('tr');
        const cells = [row.row_index, formatMoney(row.prediction, currency), formatMoney(row.range_low, currency),
            formatMoney(row.range_high, currency), row.warnings.join('; ')];
        const styles = ['p-3', 'p-3 font-bold text-cyan', 'p-3 text-gray-400', 'p-3 text-gray-400', 'p-3 text-xs text-amber-300'];
        cells.forEach((text, i) => {
            const td = document.createElement('td'); td.className = styles[i]; td.innerText = text; tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    btn.innerHTML = orig; btn.disabled = false;
}

// Notes repeat text from the uploaded file: quote it and stop spreadsheets reading it as a formula.
function csvCell(text) {
    const safe = /^[=+\-@\t\r]/.test(text) ? `'${text}` : text;
    return `"${safe.replace(/"/g, '""')}"`;
}

function downloadBulkCSV() {
    if (!bulkDataCache.length) return;
    const csv = 'Row,Prediction,Range_Low,Range_High,Notes\n' + bulkDataCache.map(r => `${r.row_index},${r.prediction},${r.range_low},${r.range_high},${csvCell(r.warnings.join('; '))}`).join('\n');
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
    a.download = 'BulkResults.csv'; a.click(); URL.revokeObjectURL(a.href);
}

// ── Compare properties ───────────────────────────────────────────────
function setCompareMode(prop, mode) {
    const p = prop.toLowerCase(), india = mode === 'india';
    document.getElementById(`cmp-${p}-in`).setAttribute('aria-pressed', india);
    document.getElementById(`cmp-${p}-us`).setAttribute('aria-pressed', !india);
    document.getElementById(`cmp-${p}-city-label`).innerText = india ? 'City' : 'ZIP code';
    document.getElementById(`cmp-${p}-city`).value = india ? 'Bengaluru' : '90210';
    if (prop === 'A') {
        compareModeA = mode;
        document.getElementById('cmp-a-in').className = mode === 'india' ? 'flex-1 py-1.5 rounded-lg bg-electric text-white text-sm font-bold' : 'flex-1 py-1.5 rounded-lg bg-white/10 text-white text-sm font-bold';
        document.getElementById('cmp-a-us').className = mode === 'usa'   ? 'flex-1 py-1.5 rounded-lg bg-gold text-white text-sm font-bold'    : 'flex-1 py-1.5 rounded-lg bg-white/10 text-white text-sm font-bold';
    } else {
        compareModeB = mode;
        document.getElementById('cmp-b-in').className = mode === 'india' ? 'flex-1 py-1.5 rounded-lg bg-electric text-white text-sm font-bold' : 'flex-1 py-1.5 rounded-lg bg-white/10 text-white text-sm font-bold';
        document.getElementById('cmp-b-us').className = mode === 'usa'   ? 'flex-1 py-1.5 rounded-lg bg-gold text-white text-sm font-bold'    : 'flex-1 py-1.5 rounded-lg bg-white/10 text-white text-sm font-bold';
    }
}

function buildComparePayload(p, mode) {
    const area  = numberValue(`cmp-${p}-area`, 1200);
    const beds  = numberValue(`cmp-${p}-beds`, 2);
    const baths = numberValue(`cmp-${p}-baths`, 2);
    if (mode === 'india') {
        return { endpoint: '/predict/india', payload: { area, bedrooms: beds, bathrooms: baths, floor: 5, total_floors: 15, dist_metro: 3.0, dist_bus: 2.0, dist_railway: 5.0, dist_highway: 3.0, dist_it_park: 5.0, dist_school: 1.5, age_years: 5, rera_approved: 1, listing_price: numberValue(`cmp-${p}-listing`, 0), city: document.getElementById(`cmp-${p}-city`).value.trim() || 'Unknown', facing: 'East', builder: 'Unknown' } };
    } else {
        return { endpoint: '/predict/usa', payload: { area, lot_area: 6000, bedrooms: beds, bathrooms: baths, year_built: 1995, year_remodeled: 2000, school_rating: 7, walk_score: 65, transit_score: 50, bike_score: 50, flood_zone: 0, fire_zone: 0, hoa_fees: 150, commute_time: 30, bsmt_total_sqft: 800, bsmt_finished_sqft: 600, hvac_age: 5, listing_price: numberValue(`cmp-${p}-listing`, 0), zipcode: document.getElementById(`cmp-${p}-city`).value.trim() } };
    }
}

// What the optional listing price adds, plus any out-of-training notes.
function compareNote(data) {
    const notes = [...data.warnings];
    if (data.negotiation) notes.unshift(`Listing: ${data.negotiation.status} (${data.negotiation.diff_pct}% vs estimate)`);
    return notes.join('. ');
}

async function compareProperties() {
    showMessage('compare-error', '');
    const btn = document.getElementById('btn-compare'); const orig = btn.innerHTML;
    btn.innerHTML = 'Comparing...'; btn.disabled = true;
    try {
        const reqA = buildComparePayload('a', compareModeA);
        const reqB = buildComparePayload('b', compareModeB);
        const [dataA, dataB] = await Promise.all([
            postJson(reqA.endpoint, reqA.payload),
            postJson(reqB.endpoint, reqB.payload)
        ]);
        document.getElementById('compare-results').classList.remove('hidden');
        document.getElementById('compare-results').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        document.getElementById('cmp-price-a').innerText = formatMoney(dataA.prediction, dataA.currency);
        document.getElementById('cmp-low-a').innerText   = formatMoney(dataA.range_low,  dataA.currency);
        document.getElementById('cmp-high-a').innerText  = formatMoney(dataA.range_high, dataA.currency);
        document.getElementById('cmp-price-b').innerText = formatMoney(dataB.prediction, dataB.currency);
        document.getElementById('cmp-low-b').innerText   = formatMoney(dataB.range_low,  dataB.currency);
        document.getElementById('cmp-high-b').innerText  = formatMoney(dataB.range_high, dataB.currency);
        document.getElementById('cmp-note-a').innerText = compareNote(dataA);
        document.getElementById('cmp-note-b').innerText = compareNote(dataB);
        document.getElementById('cmp-badge-a').classList.add('hidden');
        document.getElementById('cmp-badge-b').classList.add('hidden');
        if (dataA.currency === dataB.currency) {
            const diff    = Math.abs(dataA.prediction - dataB.prediction);
            const pctDiff = (diff / Math.max(dataA.prediction, dataB.prediction)) * 100;
            if (dataA.prediction < dataB.prediction) {
                document.getElementById('cmp-badge-a').classList.remove('hidden');
                document.getElementById('cmp-winner').innerText = 'Property A';
                document.getElementById('cmp-reason').innerText = `Property A has a ${formatMoney(diff, dataA.currency)} lower estimated market price; this is not an investment ranking.`;
            } else {
                document.getElementById('cmp-badge-b').classList.remove('hidden');
                document.getElementById('cmp-winner').innerText = 'Property B';
                document.getElementById('cmp-reason').innerText = `Property B has a ${formatMoney(diff, dataB.currency)} lower estimated market price; this is not an investment ranking.`;
            }
            document.getElementById('cmp-diff-text').innerText = `Price difference: ${formatMoney(diff, dataA.currency)} (${pctDiff.toFixed(1)}%)`;
        } else {
            document.getElementById('cmp-diff-text').innerText = 'Cross-country comparison.';
            document.getElementById('cmp-winner').innerText    = 'Different currencies';
            document.getElementById('cmp-reason').innerText    = 'Requires currency conversion.';
        }
        if (typeof Chart === 'undefined') {
            document.getElementById('cmp-reason').innerText += ' Chart unavailable (Chart.js could not load).';
            return;
        }
        const ctx = document.getElementById('radarChart').getContext('2d');
        if (radarChartInst) radarChartInst.destroy();
        const areaA = parseFloat(document.getElementById('cmp-a-area').value) || 1200;
        const areaB = parseFloat(document.getElementById('cmp-b-area').value) || 1500;
        radarChartInst = new Chart(ctx, {
            type: 'radar',
            data: {
                labels: ['Area', 'Bedrooms', 'Bathrooms'],
                datasets: [
                    { label: 'Property A', data: [Math.min(100, (areaA / 5000) * 100), Math.min(100, numberValue('cmp-a-beds', 2) * 20), Math.min(100, numberValue('cmp-a-baths', 2) * 20)], borderColor: '#4361EE', backgroundColor: 'rgba(67,97,238,0.2)' },
                    { label: 'Property B', data: [Math.min(100, (areaB / 5000) * 100), Math.min(100, numberValue('cmp-b-beds', 2) * 20), Math.min(100, numberValue('cmp-b-baths', 2) * 20)], borderColor: '#7209B7', backgroundColor: 'rgba(114,9,183,0.2)' }
                ]
            },
            options: { responsive: true, plugins: { legend: { labels: { color: 'white' } } }, scales: { r: { min: 0, max: 100, grid: { color: 'rgba(255,255,255,0.1)' }, angleLines: { color: 'rgba(255,255,255,0.1)' }, ticks: { display: false } } } }
        });
    } catch (err) { showMessage('compare-error', `Comparison failed: ${err.message}`); }
    finally { btn.innerHTML = orig; btn.disabled = false; }
}
