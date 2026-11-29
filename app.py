import io
import math
import os
import re
import sys

import chess
import chess.engine
import chess.pgn
import chess.svg
import requests
import streamlit as st
import torch
import torch.nn.functional as F

from reranker import HumanMoveReranker, extract_move_features

st.set_page_config(page_title="Human Chess Move Predictor", layout="wide")
st.title("♟️ Human Chess Move Predictor")


@st.cache_resource
def load_models():
    cmd = [
        sys.executable, "-m", "maia3.uci",
        "--model", "maia3-5m",
        "--use-uci-history",
        "--device", "cpu",
        "--no-use-amp",
    ]
    engine = chess.engine.SimpleEngine.popen_uci(cmd)
    reranker = HumanMoveReranker()
    if os.path.exists("reranker_latest.pt"):
        reranker.load_state_dict(torch.load("reranker_latest.pt", map_location="cpu"))
    reranker.eval()
    return engine, reranker


def fetch_pgn(input_text: str) -> str:
    text = input_text.strip()
    if text.startswith("http://") or text.startswith("https://"):
        # Convert standard Lichess game URLs to their PGN export endpoint
        m = re.match(r"https?://lichess\.org/([a-zA-Z0-9]{8})", text)
        if m and "/broadcast/" not in text and "/study/" not in text:
            url = f"https://lichess.org/game/export/{m.group(1)}?evals=0&clocks=1"
        else:
            url = text
        resp = requests.get(url, headers={"Accept": "application/x-chess-pgn"}, timeout=15)
        resp.raise_for_status()
        return resp.text
    return text


def predict_human_moves(engine, reranker, board, self_elo, oppo_elo, clock_sec):
    engine.configure({"SelfElo": self_elo, "OppoElo": oppo_elo})
    info = engine.analyse(board, chess.engine.Limit(nodes=1), multipv=10)

    cands = []
    for rank, entry in enumerate(info):
        if "pv" in entry and entry["pv"]:
            p = 1.0 / (rank + 1.5)
            cands.append((entry["pv"][0], math.log(p), p))

    if not cands:
        return []

    total_p = sum(c[2] for c in cands)
    logits = torch.tensor([[c[1] for c in cands]], dtype=torch.float32)
    feats = torch.tensor(
        [[
            extract_move_features(board, m, p / total_p, self_elo, oppo_elo, clock_sec, 50.0, 0.0)
            for m, _, p in cands
        ]],
        dtype=torch.float32,
    )

    with torch.no_grad():
        probs = F.softmax(reranker(logits, feats), dim=-1)[0].tolist()

    ranked = sorted(zip([c[0] for c in cands], probs), key=lambda x: x[1], reverse=True)
    return ranked[:5]


# --- UI ---
pgn_input = st.text_area(
    "Paste a Lichess game URL, a direct .pgn link, or raw PGN text:",
    placeholder="https://lichess.org/Qa7FJNk2  OR  1. e4 c5 2. Nf3 d6 3. d4 cxd4 4. Nxd4 Nf6 5. Nc3",
    height=100,
)

col_a, col_b, col_c = st.columns(3)
self_elo = col_a.slider("Player to Move Elo", 800, 2800, 1600, 50)
oppo_elo = col_b.slider("Opponent Elo", 800, 2800, 1600, 50)
clock_sec = col_c.slider("Remaining Clock (seconds)", 5, 600, 180, 5)

if pgn_input:
    try:
        pgn_text = fetch_pgn(pgn_input)
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        if game is None:
            st.error("Could not parse PGN. Check the link or text.")
            st.stop()

        moves = list(game.mainline_moves())
        ply = st.slider("Select Move (Ply)", 0, len(moves), len(moves))

        board = game.board()
        for m in moves[:ply]:
            board.push(m)

        engine, reranker = load_models()
        preds = predict_human_moves(engine, reranker, board, self_elo, oppo_elo, float(clock_sec))

        # Draw arrows for top 3 predicted human moves
        colors = ["#15781Bcc", "#003088aa", "#88202088"]
        arrows = [
            chess.svg.Arrow(m.from_square, m.to_square, color=colors[i])
            for i, (m, _) in enumerate(preds[:3])
        ]
        last_move = moves[ply - 1] if ply > 0 else None
        svg_board = chess.svg.board(board, lastmove=last_move, arrows=arrows, size=460)

        left, right = st.columns([1.2, 1])
        with left:
            st.markdown(svg_board, unsafe_allow_html=True)
        with right:
            turn = "White" if board.turn == chess.WHITE else "Black"
            st.subheader(f"Top Human Predictions ({turn} to move)")
            for rank, (m, prob) in enumerate(preds, 1):
                st.progress(prob, text=f"{rank}. **{board.san(m)}** ({m.uci()}) — {prob * 100:.1f}%")

            if ply < len(moves):
                st.info(f"Actual move played in game: **{board.san(moves[ply])}**")
    except Exception as e:
        st.error(f"Error: {e}")