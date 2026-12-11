// Market Voodoo: screenshot chart analysis.
// The browser sends the chart image here; this function asks Google Gemini
// to read it and streams progress plus the finished report back as NDJSON.
// The Gemini key lives only in Vercel's environment variables.

const MAX_BYTES = 15 * 1024 * 1024;
const ALLOWED_TYPES = ["image/png", "image/jpeg", "image/webp"];
const DAILY_LIMIT = Number(process.env.ANALYSES_PER_DAY || 10);
// Pinned model versions (tested Dec 2026: 3.6 Flash ~8s and accurate; Lite ~5s).
// The "latest" aliases change without notice; the newest Flash took 40s+ per chart.
// The first model that answers is used; the rest are backups if one is overloaded or retired.
const MODELS_BY_MODE = {
  quick: ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash"],
  advanced: ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"],
  deep: ["gemini-3.6-flash", "gemini-3.5-flash", "gemini-3.5-flash-lite"],
};
const OVERRIDE = (process.env.GEMINI_MODEL || "").split(",").map((m) => m.trim()).filter(Boolean);

// Per-visitor daily counter. It lives in the function's memory, so it resets
// when Vercel starts a fresh instance. Good enough to stop casual abuse.
const usage = new Map();

function clientIp(request) {
  const fwd = request.headers.get("x-forwarded-for") || "";
  return fwd.split(",")[0].trim() || request.headers.get("x-real-ip") || "unknown";
}

function takeQuota(ip) {
  const day = new Date().toISOString().slice(0, 10);
  const entry = usage.get(ip);
  if (!entry || entry.day !== day) {
    usage.set(ip, { day, count: 1 });
    return true;
  }
  if (entry.count >= DAILY_LIMIT) return false;
  entry.count += 1;
  return true;
}

function giveBackQuota(ip) {
  const entry = usage.get(ip);
  if (entry && entry.count > 0) entry.count -= 1;
}

function jsonError(status, code, message) {
  return new Response(JSON.stringify({ error: { code, message } }), {
    status,
    headers: { "content-type": "application/json" },
  });
}

const PROMPT = (hints) => `You are a careful technical analyst reading a screenshot of a trading chart.
Only describe what is actually visible in the image. Never invent prices you cannot read from the price axis.
If a value cannot be read, use null. This is educational chart analysis, not financial advice: describe
conditions and possibilities, never tell the user to buy or sell, and never state that something will happen.

User-provided hints (may be empty; trust the image if they conflict):
- ticker: ${hints.symbol || "not given"}
- asset class: ${hints.assetClass || "not given"}
- timeframe: ${hints.timeframe || "not given"}
- analysis depth: ${hints.mode}

Return ONLY a JSON object with exactly this shape:
{
  "isChart": boolean,                       // false if the image is not a price chart
  "notChartReason": string | null,
  "asset": { "symbol": string | null, "name": string | null, "exchange": string | null,
             "assetClass": "stocks" | "crypto" | "forex" | "futures" | "other" | null },
  "timeframe": string | null,               // e.g. "1m", "15m", "1h", "4h", "1D", "1W"
  "lastPrice": number | null,               // most recent price, read from the axis or price label
  "bias": "bullish" | "bearish" | "neutral" | "conflicting" | "insufficient",
  "evidenceStrength": "strong" | "moderate" | "weak" | "conflicting" | "insufficient",
  "regime": { "label": string, "rules": string[] } | null,   // label like "trending-up", "range-bound", "trending-down", "volatile"
  "summary": string,                        // 2-4 plain-English sentences
  "trend": string | null, "momentum": string | null, "volatility": string | null, "volume": string | null,
  "supports":    [ { "price": number, "strength": "strong" | "moderate" | "weak", "touches": number, "y": number | null } ],
  "resistances": [ { "price": number, "strength": "strong" | "moderate" | "weak", "touches": number, "y": number | null } ],
  // y = vertical position of the level in the image, from 0 (top edge) to 1 (bottom edge)
  "patterns": [ { "name": string, "status": "forming" | "confirmed" | "failed" | "ambiguous",
                  "supporting": string[], "conflicting": string[], "confirmation": string[], "invalidation": string[] } ],
  // name in snake_case, e.g. "ascending_triangle", "double_top", "bull_flag"
  "scenarios": {
    "bullish":       { "description": string, "conditions": string[], "triggers": [ { "label": string, "price": number } ],
                       "invalidation": string[], "horizon": string, "uncertainty": string[] } | null,
    "bearish":       same shape | null,
    "consolidation": same shape | null
  },
  "perspectives": [ { "role": "bull" | "bear" | "risk", "headline": string, "points": string[], "counterpoints": string[] } ],
  "strongest": string[],                    // the 1-3 observations that matter most
  "changeConditions": string[],             // what would change the assessment
  "agree": string[], "differ": string[], "uncertain": string[],   // where the bull, bear and risk views agree / differ / are unsure
  "limitations": string[]                   // anything that limited the reading (blurry, cropped axis, no volume, etc.)
}
${hints.mode === "quick"
  ? 'QUICK SCAN: keep it short. Set every scenario to null, return an empty perspectives array, and leave agree, differ and uncertain empty. Give at most 3 supports, 3 resistances and 2 patterns.'
  : "Give at most 4 supports, 4 resistances, 4 patterns and 3 scenarios. Include all three perspectives (bull, bear, risk)."}
Keep every string short (under 25 words) and concrete, referencing visible levels where possible.

Accuracy rules (follow strictly):
- Many charts are noisy and show no clean setup. Saying so is a valid, useful answer. If the structure is unclear or choppy,
  use bias "neutral" or "conflicting" and evidenceStrength "weak" or "insufficient".
- evidenceStrength "strong" only when several independent visible signals agree (trend structure, a level holding repeatedly,
  a clear breakout). One big candle is never strong evidence on its own.
- Patterns: only list a pattern if its textbook shape is clearly visible. If none is, return an empty patterns array.
  Status "confirmed" ONLY if a candle has visibly CLOSED beyond the pattern's boundary; otherwise "forming", or "ambiguous" if it
  could be read more than one way. When in doubt, choose "forming" or "ambiguous", not "confirmed".
- Levels: only include a support or resistance where price has visibly reacted at least twice, and count those touches honestly.
  Do not list round numbers or gridlines just because they are on the axis.
- Prices must come from the axis labels or price tags. If the axis is cut off or unreadable, set prices to null and say so in limitations.`;

async function callGemini(key, image, mime, hints) {
  const data = Buffer.from(await image.arrayBuffer()).toString("base64");
  // Less "thinking" = much faster replies. Deep mode gets more.
  // Not every model accepts every level, so fall back step by step.
  const levels = hints.mode === "deep" ? ["medium", "low", null] : ["minimal", "low", null];
  const makeBody = (thinkingLevel) => ({
    contents: [
      {
        role: "user",
        parts: [{ inline_data: { mime_type: mime, data } }, { text: PROMPT(hints) }],
      },
    ],
    generationConfig: {
      responseMimeType: "application/json",
      temperature: 0.2,
      maxOutputTokens: 8192,
      ...(thinkingLevel ? { thinkingConfig: { thinkingLevel } } : {}),
    },
  });
  let lastError = null;
  const models = OVERRIDE.length ? OVERRIDE : MODELS_BY_MODE[hints.mode];
  for (const model of models) {
    let result;
    for (const level of levels) {
      result = await requestModel(key, model, makeBody(level));
      if (!(result.status === 400 && /thinking/i.test(result.detail))) break;
    }
    // Model missing, overloaded or rate-limited: try the next one.
    if ([404, 429, 500, 503].includes(result.status) && model !== models[models.length - 1]) {
      lastError = new Error(`Model ${model} unavailable (${result.status})`);
      console.warn(`model ${model} returned ${result.status}, trying next`);
      continue;
    }
    if (result.status === 404) {
      lastError = new Error(`Model ${model} not available`);
      continue;
    }
    if (result.status !== 200) {
      const err = new Error(`Gemini error ${result.status}: ${result.detail.slice(0, 300)}`);
      err.status = result.status;
      throw err;
    }
    const text = (result.json.candidates?.[0]?.content?.parts || []).filter((p) => !p.thought).map((p) => p.text || "").join("");
    if (!text) throw new Error("Gemini returned an empty response");
    return { parsed: parseJson(text), model };
  }
  throw lastError || new Error("No Gemini model available");
}

async function requestModel(key, model, body) {
  const res = await fetch(
    `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent`,
    {
      method: "POST",
      headers: { "content-type": "application/json", "x-goog-api-key": key },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(55000),
    }
  );
  if (res.ok) return { status: 200, json: await res.json(), detail: "" };
  return { status: res.status, json: null, detail: await res.text().catch(() => "") };
}

function parseJson(text) {
  const cleaned = text.replace(/^```(?:json)?\s*/i, "").replace(/```\s*$/, "").trim();
  try {
    return JSON.parse(cleaned);
  } catch {
    const start = cleaned.indexOf("{");
    const end = cleaned.lastIndexOf("}");
    if (start >= 0 && end > start) return JSON.parse(cleaned.slice(start, end + 1));
    throw new Error("Couldn't parse the AI response");
  }
}

// ---------- shaping the AI output into the report format the site renders ----------

const str = (v, max = 400) => (typeof v === "string" && v.trim() ? v.trim().slice(0, max) : null);
const num = (v) => {
  const n = typeof v === "string" ? Number(v.replace(/[,$\s]/g, "")) : v;
  return typeof n === "number" && Number.isFinite(n) ? n : null;
};
const list = (v, max = 6) =>
  (Array.isArray(v) ? v : []).map((x) => str(x)).filter(Boolean).slice(0, max);
const oneOf = (v, options, fallback) => (options.includes(v) ? v : fallback);
const texts = (v, max = 6) => list(v, max).map((text) => ({ text, evidence: [] }));

function levels(raw, kind, lastPrice) {
  const prefix = kind === "support" ? "S" : "R";
  return (Array.isArray(raw) ? raw : [])
    .map((l) => ({ price: num(l?.price), strength: oneOf(l?.strength, ["strong", "moderate", "weak"], "moderate"), touches: Math.max(0, Math.round(num(l?.touches) ?? 0)), y: num(l?.y) }))
    .filter((l) => l.price !== null && l.touches >= 1)
    .sort((a, b) => (kind === "support" ? b.price - a.price : a.price - b.price))
    .slice(0, 4)
    .map((l, i) => {
      const band = Math.abs(l.price) * 0.0015;
      return {
        id: `${prefix}${i + 1}`,
        kind,
        price: l.price,
        zoneLow: l.price - band,
        zoneHigh: l.price + band,
        strength: l.strength,
        touches: l.touches,
        distancePct: lastPrice ? ((l.price - lastPrice) / lastPrice) * 100 : 0,
        y: l.y !== null && l.y >= 0 && l.y <= 1 ? l.y : null,
      };
    });
}

function scenario(raw) {
  if (!raw || typeof raw !== "object" || !str(raw.description)) return null;
  return {
    description: str(raw.description, 600),
    conditions: list(raw.conditions),
    triggers: (Array.isArray(raw.triggers) ? raw.triggers : [])
      .map((t) => ({ label: str(t?.label, 60) || "Level", price: num(t?.price) }))
      .filter((t) => t.price !== null)
      .slice(0, 4),
    zone: null,
    invalidation: list(raw.invalidation),
    horizon: { label: str(raw.horizon, 80) || "Not specified" },
    uncertainty: list(raw.uncertainty),
    evidence: [],
  };
}

function buildResult(ai, hints, model) {
  const lastPrice = num(ai.lastPrice);
  const supports = levels(ai.supports, "support", lastPrice);
  const resistances = levels(ai.resistances, "resistance", lastPrice);
  const annotations = [...supports, ...resistances]
    .filter((l) => l.y !== null)
    .map((l) => ({ id: l.id, kind: l.kind, label: l.id, price: l.price, x1: 0.02, x2: 0.98, y1: l.y, y2: l.y }));
  const assetClass = oneOf(ai.asset?.assetClass, ["stocks", "crypto", "forex", "futures", "other"], null);
  const symbol = str(ai.asset?.symbol, 24) || (hints.symbol ? hints.symbol.toUpperCase() : null);
  const timeframe = str(ai.timeframe, 12) || hints.timeframe || null;
  const roles = ["bull", "bear", "risk"];
  const perspectives = (Array.isArray(ai.perspectives) ? ai.perspectives : [])
    .filter((p) => roles.includes(p?.role) && str(p?.headline))
    .filter((p, i, arr) => arr.findIndex((q) => q.role === p.role) === i)
    .map((p) => ({ role: p.role, headline: str(p.headline, 200), points: texts(p.points, 5), counterpoints: texts(p.counterpoints, 4) }));
  const summary = str(ai.summary, 1200) || "The chart was read, but no clear summary could be produced.";
  const now = new Date().toISOString();

  return {
    analysisId: `va_${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`,
    createdAt: now,
    referenceTime: null,
    mode: hints.mode,
    dataState: "limited-visual",
    narrativeSource: "ai",
    model,
    asset: { symbol, name: str(ai.asset?.name, 80), exchange: str(ai.asset?.exchange, 40), assetClass, supported: false, timeframe },
    timeframe,
    referencePrice: lastPrice,
    freshness: "Read from the screenshot",
    dataSource: null,
    chart: null,
    bias: oneOf(ai.bias, ["bullish", "bearish", "neutral", "conflicting", "insufficient"], "insufficient"),
    evidenceStrength: oneOf(ai.evidenceStrength, ["strong", "moderate", "weak", "conflicting", "insufficient"], "weak"),
    regime: ai.regime && str(ai.regime.label, 40) ? { label: str(ai.regime.label, 40), rules: list(ai.regime.rules, 4) } : null,
    visualSummary: null,
    trend: str(ai.trend),
    momentum: str(ai.momentum),
    volatility: str(ai.volatility),
    volume: str(ai.volume),
    supports,
    resistances,
    annotations,
    patterns: (Array.isArray(ai.patterns) ? ai.patterns : [])
      .filter((p) => str(p?.name))
      .slice(0, 4)
      .map((p, i) => ({
        id: `P${i + 1}`,
        name: str(p.name, 60).toLowerCase().replace(/[\s-]+/g, "_"),
        status: oneOf(p.status, ["forming", "confirmed", "failed", "ambiguous"], "forming"),
        source: "visual",
        supporting: list(p.supporting, 4),
        conflicting: list(p.conflicting, 4),
        confirmation: list(p.confirmation, 3),
        invalidation: list(p.invalidation, 3),
      })),
    multiTimeframe: [],
    mtfAlignment: null,
    evidence: [],
    scenarios: {
      bullish: scenario(ai.scenarios?.bullish),
      bearish: scenario(ai.scenarios?.bearish),
      consolidation: scenario(ai.scenarios?.consolidation),
    },
    perspectives,
    combined: {
      summary,
      strongest: texts(ai.strongest, 3),
      changeConditions: texts(ai.changeConditions, 4),
      agree: texts(ai.agree, 4),
      differ: texts(ai.differ, 4),
      uncertain: texts(ai.uncertain, 4),
    },
    historical: null,
    verification: { status: "unverified", checks: [] },
    forecast: {
      forecastId: null,
      reason: "Screenshot-only analyses aren't recorded as forecasts, because there's no verified market data to grade them against.",
    },
    missing: ["Live market data: prices and levels are read from the image and may be approximate."],
    limitations: [
      "Based only on what's visible in your screenshot. Check exact prices on your trading platform.",
      ...list(ai.limitations, 4),
    ],
  };
}

// ---------- the request handler ----------

export async function POST(request) {
  const key = process.env.GEMINI_API_KEY;
  if (!key) return jsonError(503, "not_configured", "The analysis engine isn't configured yet.");

  let form;
  try {
    form = await request.formData();
  } catch {
    return jsonError(400, "bad_request", "The upload couldn't be read. Please try again.");
  }
  const image = form.get("image");
  const consent = form.get("consent") === "true";
  if (!image || typeof image === "string" || !consent) {
    return jsonError(400, "image_required", "Screenshot analysis needs the chart image. Agree to send it and try again.");
  }
  const mime = image.type || "image/jpeg";
  if (!ALLOWED_TYPES.includes(mime)) return jsonError(415, "unsupported_type", "Please use a PNG, JPG or WebP image.");
  if (image.size === 0 || image.size > MAX_BYTES) return jsonError(413, "too_large", "That image is too large. The limit is 15 MB.");

  const ip = clientIp(request);
  if (!takeQuota(ip)) {
    return jsonError(429, "daily_limit", `You've reached today's limit of ${DAILY_LIMIT} analyses. Try again tomorrow.`);
  }

  const hints = {
    symbol: str(form.get("symbol"), 24),
    assetClass: str(form.get("assetClass"), 20),
    timeframe: str(form.get("timeframe"), 12),
    mode: oneOf(form.get("mode"), ["quick", "advanced", "deep"], "advanced"),
  };

  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      const send = (obj) => controller.enqueue(encoder.encode(JSON.stringify(obj) + "\n"));
      const stage = (name, status, detail) => send({ type: "stage", stage: name, status, ...(detail ? { detail } : {}) });
      try {
        stage("recognize", "running");
        const started = Date.now();
        const { parsed, model } = await callGemini(key, image, mime, hints);
        console.log(`analyze ok: model=${model} mode=${hints.mode} ms=${Date.now() - started}`);
        if (parsed.isChart === false) {
          giveBackQuota(ip);
          stage("recognize", "failed", "This doesn't look like a price chart.");
          send({
            type: "error",
            code: "not_a_chart",
            message: str(parsed.notChartReason) || "This image doesn't look like a trading chart. Try a screenshot of a price chart.",
          });
          controller.close();
          return;
        }
        stage("recognize", "done");
        stage("verify", "skipped", "No market data connected; using the screenshot only.");
        stage("market", "skipped", "No market data connected.");
        stage("technical", "done");
        stage("patterns", "done");
        stage("history", "skipped", "Historical matching needs market data.");
        stage("scenarios", "done");
        stage("explain", "running");
        const result = buildResult(parsed, hints, model);
        stage("explain", "done");
        send({ type: "result", data: result });
      } catch (err) {
        giveBackQuota(ip);
        console.error("analyze failed:", err?.message || err);
        const busy = err?.status === 429;
        send({
          type: "error",
          code: busy ? "ai_busy" : "ai_error",
          message: busy
            ? "The AI service is busy right now. Please try again in a minute."
            : "The AI couldn't analyse this chart. Please try again, or try a clearer screenshot.",
        });
      }
      controller.close();
    },
  });

  return new Response(stream, {
    headers: { "content-type": "application/x-ndjson; charset=utf-8", "cache-control": "no-store" },
  });
}
