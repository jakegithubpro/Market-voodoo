// Tells the site whether the AI analysis engine is ready.
export function GET() {
  return new Response(
    JSON.stringify({
      ai: { configured: Boolean(process.env.GEMINI_API_KEY), provider: "gemini" },
      market: { configured: false },
    }),
    { headers: { "content-type": "application/json", "cache-control": "no-store" } }
  );
}
