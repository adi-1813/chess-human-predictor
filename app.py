import io
import math
import os
import re
import sys
import threading
from datetime import datetime

import chess
import chess.engine
import chess.pgn
import chess.svg
import requests
import streamlit as st
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from reranker import HumanMoveReranker, extract_move_features

st.set_page_config(page_title="Human Chess Move Predictor", layout="wide")

HF_REPO_ID = "adi1813/chess-human-predictor"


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
    lock = threading.Lock()

    reranker = HumanMoveReranker()
    weights_path = "reranker_latest.pt"

    # Pull latest self-trained weights from Hugging Face if not present locally
    if not os.path.exists(weights_path):
        try:
            hf_token = st.secrets.get("HF_TOKEN", None) if hasattr(st, "secrets") else None
            weights_path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename="reranker_latest.pt",
                token=hf_token,
            )
        except Exception:
            weights_path = None

    if weights_path and os.path.exists(weights_path):
        reranker.load_state_dict(torch.load(weights_path, map_location="cpu"))
    reranker.eval()
    return engine, lock, reranker


def fetch_pgn(input_text: str) -> str:
    text = input_text.strip()
    if text.startswith("http://") or text.startswith("https://"):
        m = re.match(r"https?://lichess\.org/([a-zA-Z0-9]{8})", text)
        if m and "/broadcast/" not in text and "/study/" not in text:
            url = f"https://lichess.org/game/export/{m.group(1)}?evals=0&clocks=1"
        else:
            url = text
        resp = requests.get(
            url,
            headers={"Accept": "application/x-chess-pgn", "Cache-Control": "no-cache"},
            timeout=15,
        )
        resp.raise_for_status()
        return resp.text
    return text


def predict_human_moves(engine, lock, reranker, board, self_elo, oppo_elo, clock_sec):
    if board.is_game_over():
        return []

    with lock:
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


def render_board_svg(board, preds, last_move=None, flipped=False):
    colors = ["#15781Bcc", "#003088aa", "#88202088"]
    arrows = [
        chess.svg.Arrow(m.from_square, m.to_square, color=colors[i])
        for i, (m, _) in enumerate(preds[:3])
    ]
    orientation = chess.BLACK if flipped else chess.WHITE
    return chess.svg.board(
        board,
        lastmove=last_move,
        arrows=arrows,
        orientation=orientation,
        size=460,
    )


# --- Sidebar Controls ---
st.sidebar.title("♟️ Predictor Settings")
mode = st.sidebar.radio(
    "Select Mode",
    ["📡 Live Game & PGN Tracker", "🧠 Interactive Analysis Board"],
)

st.sidebar.divider()
self_elo = st.sidebar.slider("Player to Move Elo", 800, 2800, 1600, 50)
oppo_elo = st.sidebar.slider("Opponent Elo", 800, 2800, 1600, 50)
clock_sec = st.sidebar.slider("Remaining Clock (seconds)", 5, 600, 180, 5)
flipped = st.sidebar.checkbox("Flip Board (Black at bottom)", value=False)

engine, lock, reranker = load_models()


# ==========================================
# MODE 1: LIVE GAME & PGN TRACKER
# ==========================================
if mode == "📡 Live Game & PGN Tracker":
    st.title("📡 Live Game & PGN Tracker")

    pgn_input = st.text_area(
        "Paste a live Lichess game URL, a Broadcast .pgn link, or raw PGN text:",
        placeholder="https://lichess.org/Qa7FJNk2  OR  https://lichess.org/api/broadcast/round/xxxx.pgn",
        height=85,
    )

    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    auto_refresh = c1.toggle("Auto-refresh live position", value=False)
    follow_latest = c2.checkbox("Always jump to latest move", value=True)
    refresh_sec = c3.slider("Refresh interval (sec)", 5, 30, 10, disabled=not auto_refresh)

    run_every = refresh_sec if (auto_refresh and pgn_input.strip()) else None

    @st.fragment(run_every=run_every)
    def live_tracker_fragment():
        if not pgn_input.strip():
            st.info("Paste a Lichess game URL, Broadcast PGN link, or raw PGN above to start.")
            return

        try:
            pgn_text = fetch_pgn(pgn_input)
            game = chess.pgn.read_game(io.StringIO(pgn_text))
            if game is None:
                st.error("Could not parse PGN. Check the link or text.")
                return

            moves = list(game.mainline_moves())
            total_plies = len(moves)

            if auto_refresh:
                st.caption(f"🟢 Live syncing every {refresh_sec}s • Last updated: {datetime.now().strftime('%H:%M:%S')} • Moves: {total_plies}")

            if follow_latest or total_plies == 0:
                ply = total_plies
            else:
                ply = st.slider("Select Move (Ply)", 0, total_plies, total_plies)

            board = game.board()
            for m in moves[:ply]:
                board.push(m)

            preds = predict_human_moves(engine, lock, reranker, board, self_elo, oppo_elo, float(clock_sec))
            last_move = moves[ply - 1] if ply > 0 else None

            left, right = st.columns([1.2, 1])
            with left:
                st.markdown(render_board_svg(board, preds, last_move, flipped), unsafe_allow_html=True)
            with right:
                white_name = game.headers.get("White", "White")
                black_name = game.headers.get("Black", "Black")
                st.caption(f"**{white_name}** vs **{black_name}**")

                if board.is_game_over():
                    st.warning(f"Game Over: {board.result()}")
                else:
                    turn = "White" if board.turn == chess.WHITE else "Black"
                    st.subheader(f"Top Human Predictions ({turn} to move)")
                    for rank, (m, prob) in enumerate(preds, 1):
                        st.progress(prob, text=f"{rank}. **{board.san(m)}** ({m.uci()}) — {prob * 100:.1f}%")

                if ply < total_plies:
                    st.info(f"Actual move played in game: **{board.san(moves[ply])}**")
        except Exception as e:
            st.error(f"Error fetching/parsing game: {e}")

    live_tracker_fragment()


# ==========================================
# MODE 2: INTERACTIVE ANALYSIS BOARD
# ==========================================
else:
    st.title("🧠 Interactive Analysis Board")

    if "analysis_start_fen" not in st.session_state:
        st.session_state.analysis_start_fen = chess.STARTING_FEN
    if "analysis_moves" not in st.session_state:
        st.session_state.analysis_moves = []

    # Reconstruct current board from start FEN + move list
    board = chess.Board(st.session_state.analysis_start_fen)
    for uci in st.session_state.analysis_moves:
        board.push_uci(uci)

    # Top action bar
    b1, b2, b3 = st.columns([2, 1, 1])
    with b1:
        with st.form("move_input_form", clear_on_submit=True):
            col_in, col_btn = st.columns([3, 1])
            move_str = col_in.text_input(
                "Enter move (SAN like Nf3, O-O or UCI like e2e4)",
                label_visibility="collapsed",
                placeholder="Type move (e.g. e4, Nf3, O-O, e2e4) and press Enter",
            )
            submitted = col_btn.form_submit_button("Play", use_container_width=True)
            if submitted and move_str.strip():
                raw = move_str.strip()
                try:
                    try:
                        move = board.parse_san(raw)
                    except ValueError:
                        move = board.parse_uci(raw)
                    if move in board.legal_moves:
                        st.session_state.analysis_moves.append(move.uci())
                        st.rerun()
                    else:
                        st.error(f"Illegal move: {raw}")
                except ValueError:
                    st.error(f"Could not understand move: {raw}")

    if b2.button("◀️ Undo Move", use_container_width=True, disabled=len(st.session_state.analysis_moves) == 0):
        st.session_state.analysis_moves.pop()
        st.rerun()

    if b3.button("🔄 Reset Board", use_container_width=True):
        st.session_state.analysis_start_fen = chess.STARTING_FEN
        st.session_state.analysis_moves = []
        st.rerun()

    preds = predict_human_moves(engine, lock, reranker, board, self_elo, oppo_elo, float(clock_sec))
    last_move = chess.Move.from_uci(st.session_state.analysis_moves[-1]) if st.session_state.analysis_moves else None

    left, right = st.columns([1.2, 1])
    with left:
        st.markdown(render_board_svg(board, preds, last_move, flipped), unsafe_allow_html=True)

    with right:
        if board.is_game_over():
            st.warning(f"Game Over: {board.result()}")
        else:
            turn = "White" if board.turn == chess.WHITE else "Black"
            st.subheader(f"Next Human Move ({turn} to move)")
            st.caption("Click any predicted move to play it on the board:")

            for rank, (m, prob) in enumerate(preds, 1):
                san = board.san(m)
                c_bar, c_play = st.columns([3, 1])
                c_bar.progress(prob, text=f"{rank}. **{san}** ({m.uci()}) — {prob * 100:.1f}%")
                if c_play.button(f"Play {san}", key=f"play_{rank}_{m.uci()}", use_container_width=True):
                    st.session_state.analysis_moves.append(m.uci())
                    st.rerun()

        st.divider()
        # Show move history
        temp_board = chess.Board(st.session_state.analysis_start_fen)
        pgn_str = temp_board.variation_san([chess.Move.from_uci(u) for u in st.session_state.analysis_moves])
        st.text_area("Move History", value=pgn_str or "(Start position)", height=70, disabled=True)

        with st.expander("Load Custom FEN"):
            fen_in = st.text_input("Paste FEN", value=board.fen())
            if st.button("Load FEN"):
                try:
                    chess.Board(fen_in.strip())
                    st.session_state.analysis_start_fen = fen_in.strip()
                    st.session_state.analysis_moves = []
                    st.rerun()
                except ValueError:
                    st.error("Invalid FEN string.")