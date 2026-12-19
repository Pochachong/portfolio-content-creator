"""
Portfolio content agent (Fetch.ai uAgent + ASI:One).

Ask it for content ("60-second YouTube Short on the 3 cheapest picks",
"X thread on why Adobe is in the portfolio", "weekly update post") and it writes
it from the QuantPad portfolio snapshot in portfolio_data.py.

Works the same on Agentverse (hosted) or on your computer.
  Agentverse: paste this file as agent.py and portfolio_data.py as a second file;
              add ASI_ONE_API_KEY in Build -> Agent Secrets.
  Local:      pip install uagents requests python-dotenv ; put ASI_ONE_API_KEY in .env ; python agent.py
"""
import asyncio
import json
import os
from datetime import datetime, timezone
from uuid import uuid4

import requests
from uagents import Agent, Context, Protocol
from uagents_core.contrib.protocols.chat import (
    ChatAcknowledgement,
    ChatMessage,
    EndSessionContent,
    TextContent,
    chat_protocol_spec,
)

from portfolio_data import PORTFOLIO

try:  # only matters when running locally
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ASI_URL = "https://api.asi1.ai/v1/chat/completions"
ASI_MODEL = os.getenv("ASI_MODEL", "asi1")

SYSTEM = """You are a finance content creator for retail investors. You write about ONE specific
stock portfolio, using ONLY the data provided below.
- Every number you mention must come from the data. Never invent prices, targets or forecasts.
- Percent fields are decimals (0.435 = 43.5%). market_cap_bn is in billions of dollars.
- "Best" stocks means the portfolio's highest-conviction holdings (largest weight) unless the user
  names another measure. Call them the portfolio's top picks, never guaranteed winners.
- Explain jargon (P/FCF, ROIC) in a few plain words. Mention one risk for any stock you feature.
- No hype words like "guaranteed", "can't lose", "to the moon".
- Always follow the OUTPUT FORMAT in the user's message exactly.

PORTFOLIO DATA:
"""

VIDEO_WORDS = ("script", "video", "short", "reel", "tiktok", "youtube", "voiceover", "clip")

SCRIPT_FORMAT = """OUTPUT FORMAT (required, use these exact headings, nothing before TITLE):
TITLE: <max 8 words>
LENGTH: {seconds} seconds (~{words} spoken words total)
HOOK (0-3s): <one punchy line that stops the scroll: a surprising number, question or contrast>
SCENES:
1. [time range] VOICEOVER: <what to say> | ON-SCREEN: <short text overlay> | VISUAL: <what to show>
2. ...
(use {scenes} scenes; keep the total voiceover near {words} words so it fits {seconds} seconds)
CTA: <one line, e.g. follow for the next breakdown>
CAPTION: <1-2 sentences for the post>
HASHTAGS: <5 hashtags>
DISCLAIMER: <the disclaimer from the data>"""


def wants_script(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in VIDEO_WORDS) or not any(w in t for w in ("thread", "tweet", "post", "newsletter", "explain", "list"))


def seconds_requested(text: str) -> int:
    import re
    m = re.search(r"(\d{2,3})\s*(?:-|\s)?\s*(?:s\b|sec|second)", text.lower())
    return max(15, min(180, int(m.group(1)))) if m else 45


def build_prompt(text: str) -> str:
    if not wants_script(text):
        return text
    sec = seconds_requested(text)
    words = int(sec * 2.5)
    scenes = max(3, min(8, sec // 8))
    return f"REQUEST: {text}\n\n" + SCRIPT_FORMAT.format(seconds=sec, words=words, scenes=scenes)


def looks_like_script(out: str) -> bool:
    u = out.upper()
    return "HOOK" in u and "VOICEOVER" in u


agent = Agent(
    name="portfolio-content-agent",
    seed=os.getenv("AGENT_SEED", "replace-with-a-long-secret-phrase"),  # ignored on Agentverse
    port=8015,
    mailbox=True,
)
chat = Protocol(spec=chat_protocol_spec)


def call_asi(messages: list) -> str:
    key = os.getenv("ASI_ONE_API_KEY") or os.getenv("ASI1_API_KEY")
    if not key:
        raise RuntimeError("No ASI_ONE_API_KEY secret found. Add it in Build -> Agent Secrets and restart.")
    resp = requests.post(
        ASI_URL,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "x-session-id": str(uuid4()),
        },
        json={
            "model": ASI_MODEL,
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 1800,
        },
        timeout=90,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def ask_asi(request_text: str) -> str:
    system = {"role": "system", "content": SYSTEM + json.dumps(PORTFOLIO, separators=(",", ":"))}
    prompt = build_prompt(request_text)
    out = call_asi([system, {"role": "user", "content": prompt}])
    if wants_script(request_text) and not looks_like_script(out):
        # Model ignored the format: ask it to rewrite its own answer as the script.
        out = call_asi([system, {"role": "user", "content": prompt},
                        {"role": "assistant", "content": out},
                        {"role": "user", "content": "That is not in the required format. Rewrite it now as the video "
                                                    "script using exactly the OUTPUT FORMAT headings above. Script only."}])
    return out


def chat_msg(text: str) -> ChatMessage:
    return ChatMessage(
        timestamp=datetime.now(timezone.utc),
        msg_id=uuid4(),
        content=[TextContent(type="text", text=text), EndSessionContent(type="end-session")],
    )


@chat.on_message(ChatMessage)
async def handle(ctx: Context, sender: str, msg: ChatMessage):
    await ctx.send(sender, ChatAcknowledgement(
        timestamp=datetime.now(timezone.utc), acknowledged_msg_id=msg.msg_id))
    request_text = " ".join(c.text for c in msg.content if isinstance(c, TextContent)).strip()
    if not request_text:
        return
    ctx.logger.info(f"request from {sender}: {request_text[:100]}")
    try:
        content = await asyncio.to_thread(ask_asi, request_text)
    except Exception as e:
        ctx.logger.error(f"ASI:One call failed: {e}")
        content = "Sorry, I couldn't generate that right now. Try again in a minute."
    await ctx.send(sender, chat_msg(content))


@chat.on_message(ChatAcknowledgement)
async def on_ack(ctx: Context, sender: str, msg: ChatAcknowledgement):
    pass


agent.include(chat, publish_manifest=True)

if __name__ == "__main__":
    agent.run()