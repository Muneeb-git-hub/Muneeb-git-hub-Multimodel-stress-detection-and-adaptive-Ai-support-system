"""
Test script for the live video WebSocket endpoint.
Run this OUTSIDE Docker, from the project root:

    pip install websockets requests
    python test_live.py sample.mp4 Bob bob@example.com
"""

import sys
import asyncio
import json
import requests
import websockets

# ── Config ─────────────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
WS_BASE  = "ws://localhost:8000"


async def run_live_test(video_path: str, user_name: str, user_email: str):
    session_id = f"{user_email}-test"

    print(f"\n{'='*55}")
    print(f"  StressCare Live Inference Test")
    print(f"  Video     : {video_path}")
    print(f"  User      : {user_name} <{user_email}>")
    print(f"  Session ID: {session_id}")
    print(f"{'='*55}\n")

    # ── Step 1: Open WebSocket & send video as one chunk ──────────────────────
    ws_url = f"{WS_BASE}/ws/stream/{session_id}"
    print(f"[1] Connecting to WebSocket: {ws_url}")

    with open(video_path, "rb") as f:
        video_bytes = f.read()

    print(f"    Video size: {len(video_bytes) / 1024:.1f} KB")
    print(f"    Sending as a single chunk…\n")

    chunk_results = []

    async with websockets.connect(ws_url) as ws:
        # Send the whole video as one chunk
        await ws.send(video_bytes)
        print("    Chunk sent. Waiting for ML result…")

        # Wait for the result from the server
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=120)
            result = json.loads(raw)
            chunk_results.append(result)

            print("\n[2] Chunk result received:")
            print(f"    wellbeing_score : {result.get('wellbeing_score', 'N/A')}")
            print(f"    classification  : {result.get('classification', 'N/A')}")
            print(f"    transcript      : {result.get('transcript', 'N/A')}")
            if "emotions" in result:
                print("    emotions:")
                for k, v in result["emotions"].items():
                    print(f"        {k:<10}: {v:.3f}")

        except asyncio.TimeoutError:
            print("    ❌ Timed out waiting for result (120s). Is the container running?")
            return

    # WebSocket closed — now call /session/end
    print(f"\n[3] Calling POST /session/end …")

    resp = requests.post(f"{API_BASE}/session/end", json={
        "session_id": session_id,
        "user_name":  user_name,
        "user_email": user_email
    })

    if resp.status_code != 200:
        print(f"    ❌ /session/end failed: {resp.status_code} — {resp.text}")
        return

    final = resp.json()
    print("\n[4] Final aggregated result:")
    print(f"    status          : {final.get('status')}")
    print(f"    wellbeing_score : {final.get('wellbeing_score')}")
    print(f"    classification  : {final.get('classification')}")
    print(f"    chunks processed: {final.get('chunks_processed')}")
    print(f"    agent_step      : {final.get('agent_step')}")
    print(f"\n    Agent message:\n    {final.get('agent_message', '(none)')}")

    # ── Step 4: If severe stress, simulate a chat reply ───────────────────────
    if final.get("agent_step") == "proposed":
        print(f"\n[5] Severe stress detected — sending chat reply 'yes'…")
        chat_resp = requests.post(f"{API_BASE}/chat", json={
            "user_email": user_email,
            "message":    "yes"
        })
        if chat_resp.status_code == 200:
            chat = chat_resp.json()
            print(f"    agent_step   : {chat.get('agent_step')}")
            print(f"    agent_message: {chat.get('agent_message')}")
        else:
            print(f"    ❌ /chat failed: {chat_resp.status_code} — {chat_resp.text}")

    print(f"\n{'='*55}")
    print("  Test complete.")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python test_live.py <video_path> <user_name> <user_email>")
        print("Example: python test_live.py sample.mp4 Bob bob@example.com")
        sys.exit(1)

    video_path = sys.argv[1]
    user_name  = sys.argv[2]
    user_email = sys.argv[3]

    asyncio.run(run_live_test(video_path, user_name, user_email))
