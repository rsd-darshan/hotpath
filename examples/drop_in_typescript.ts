/**
 * Drop-in TypeScript / Node.js / Vercel AI SDK examples for Hotpath.
 *
 * 1-line `baseURL` swap — zero agent rewrite.
 * Works with the official `openai` npm package AND `@ai-sdk/openai` (Vercel AI SDK).
 */

// --- Option A: Official OpenAI TypeScript SDK ---
import OpenAI from "openai";

const openai = new OpenAI({
  baseURL: process.env.HOTPATH_URL ?? "http://127.0.0.1:8000/v1",
  apiKey: process.env.OPENAI_API_KEY ?? "sk-demo",
  defaultHeaders: {
    "X-Hotpath-Workflow": "freight_router",
  },
});

async function runOpenAIExample() {
  const res = await openai.chat.completions.create({
    model: "gpt-4o",
    response_format: { type: "json_object" },
    messages: [
      {
        role: "system",
        content:
          "You are a freight brokerage inbox router. Classify the carrier/shipper email into " +
          "exactly one queue: RATE_QUOTE_RFQ, BOL_POD_UPLOAD, DETENTION_CLAIM, " +
          "LOAD_TRACKING_CHECK, INVOICE_AP_AUDIT, or CARRIER_ONBOARDING. Return only the label.",
      },
      {
        role: "user",
        content:
          "Driver waited 4.5 hours at Chicago dock on load #78312, requesting $225 detention pay.",
      },
    ],
  });

  console.log("Model:", res.model);
  console.log("Output:", res.choices[0]?.message?.content);
}

// --- Option B: Vercel AI SDK (`@ai-sdk/openai` + `ai`) ---
/*
import { createOpenAI } from "@ai-sdk/openai";
import { generateText } from "ai";

const hotpath = createOpenAI({
  baseURL: process.env.HOTPATH_URL ?? "http://127.0.0.1:8000/v1",
  apiKey: process.env.OPENAI_API_KEY ?? "sk-demo",
  headers: { "X-Hotpath-Workflow": "freight_router" },
});

const { text } = await generateText({
  model: hotpath("gpt-4o"),
  system: "You are a freight brokerage inbox router...",
  prompt: "Attached signed POD and Bill of Lading for load #55123.",
});
*/

runOpenAIExample().catch(console.error);
