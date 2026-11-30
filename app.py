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

# --- Clickable Chessboard Component (Streamlit Components v2) ---
BOARD_JS = """
export default function(component) {
  const { data, parentElement, setTriggerValue } = component;
  const container = parentElement.querySelector("#board-root");
  if (!container || !data || !data.svg) return;

  container.innerHTML = data.svg;
  const svg = container.querySelector("svg");
  if (!svg) return;

  svg.style.cursor = "pointer";
  svg.style.userSelect = "none";

  const legalMoves = data.legal_moves || [];
  const flipped = !!data.flipped;
  const ns = "http://www.w3.org/2000/svg";

  const overlay = document.createElementNS(ns, "g");
  overlay.setAttribute("pointer-events", "none");
  svg.appendChild(overlay);

  let selected = null;

  function sqToCoords(sq) {
    const fileIdx = sq.charCodeAt(0) - 97;
    const rankIdx = parseInt(sq[1], 10) - 1;
    const col = flipped ? 7 - fileIdx : fileIdx;
    const row = flipped ? rankIdx : 7 - rankIdx;
    return { x: 15 + col * 45, y: 15 + row * 45 };
  }

  function renderHighlights() {
    overlay.innerHTML = "";
    if (!selected) return;

    const { x, y } = sqToCoords(selected);
    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", x);
    rect.setAttribute("y", y);
    rect.setAttribute("width", 45);
    rect.setAttribute("height", 45);
    rect.setAttribute("fill", "rgba(255, 255, 0, 0.45)");
    overlay.appendChild(rect);

    const targets = new Set(
      legalMoves.filter(m => m.startsWith(selected)).map(m => m.slice(2, 4))
    );
    targets.forEach(dst => {
      const c = sqToCoords(dst);
      const dot = document.createElementNS(ns, "circle");
      dot.setAttribute("cx", c.x + 22.5);
      dot.setAttribute("cy", c.y + 22.5);
      dot.setAttribute("r", 7);
      dot.setAttribute("fill", "rgba(20, 85, 30, 0.55)");
      overlay.appendChild(dot);
    });
  }

  svg.onclick = (e) => {
    const rect = svg.getBoundingClientRect();
    const svgX = (e.clientX - rect.left) * (390 / rect.width);
    const svgY = (e.clientY - rect.top) * (390 / rect.height);
    const col = Math.floor((svgX - 15) / 45);
    const row = Math.floor((svgY - 15) / 45);
    if (col < 0 || col > 7 || row < 0 || row > 7) return;

    const file = flipped ? "hgfedcba"[col] : "abcdefgh"[col];
    const rank = flipped ? row + 1 : 8 - row;
    const sq = file + rank;

    if (selected) {
      if (sq === selected) {
        selected = null;
        renderHighlights();
        return;
      }
      const exact = selected + sq;
      const promo = exact + "q";
      if (legalMoves.includes(exact)) {
        setTriggerValue("move", exact);
        return;
      } else if (legalMoves.includes(promo)) {
        setTriggerValue("move", promo);
        return;
      }
    }

    if (legalMoves.some(m => m.startsWith(sq))) {
      selected = sq;
    } else {
      selected = null;
    }
    renderHighlights();
  };
}
"""

clickable_board = st.components.v2.component(
    "clickable_chessboard",
    html='<div id="board-root"></div>',
    js=BOARD_JS,
)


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


def score_to_eval_bar(pov_score):
    """Returns (white_fill_pct, label_str) from White's perspective."""
    if pov_score is None:
        return 50.0, "0.0"

    w_score = pov_score.white()
    if w_score.is_mate():
        mate_in = w_score.mate()
        if mate_in > 0:
            return 100.0, f"M{mate_in}"
        return 0.0, f"-M{abs(mate_in)}"

    cp = w_score.score()
    if cp is None:
        return 50.0, "0.0"

    # Lichess winning-chances sigmoid for smooth eval bar scaling
    clamped_cp = max(-1500, min(1500, cp))
    white_pct = 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * clamped_cp)) - 1.0)
    pawns = cp / 100.0
    label = f"+{pawns:.1f}" if pawns > 0 else f"{pawns:.1f}"
    return white_pct, label


def render_eval_bar_html(white_pct: float, label: str, flipped: bool = False) -> str:
    white_pct = max(2.0, min(98.0, white_pct))
    black_pct = 100.0 - white_pct

    # Standard: Black on top, White on bottom. Flipped: White on top, Black on bottom.
    top_color = "#f0f0f0" if flipped else "#2b2b2b"
    bot_color = "#2b2b2b" if flipped else "#f0f0f0"
    top_h = white_pct if flipped else black_pct
    bot_h = black_pct if flipped else white_pct

    white_ahead = white_pct >= 50.0
    label_on_top = (white_ahead and flipped) or (not white_ahead and not flipped)
    label_color = "#111111" if (white_ahead == label_on_top if flipped else not label_on_top) else "#f5f5f5"
    # Simpler readable contrast based on which half holds the label
    if label_on_top:
        label_color = "#111111" if flipped else "#f5f5f5"
    else:
        label_color = "#f5f5f5" if flipped else "#111111"

    pos_css = "top: 6px;" if label_on_top else "bottom: 6px;"

    return f"""
    <div style="
        position: relative;
        width: 34px;
        height: 460px;
        border-radius: 6px;
        overflow: hidden;
        border: 1px solid #555;
        display: flex;
        flex-direction: column;
        margin: 0 auto;
        font-family: monospace;
        font-size: 11px;
        font-weight: 700;
    ">
        <div style="height: {top_h:.2f}%; background: {top_color}; transition: height 0.25s ease;"></div>
        <div style="height: {bot_h:.2f}%; background: {bot_color}; transition: height 0.25s ease;"></div>
        <div style="
            position: absolute;
            {pos_css}
            width: 100%;
            text-align: center;
            color: {label_color};
            pointer-events: none;
        ">{label}</div>
    </div>
    """


def predict_human_moves(engine, lock, reranker, board, self_elo, oppo_elo, clock_sec):
    if board.is_game_over():
        res = board.result()
        if res == "1-0":
            return [], (100.0, "1-0")
        elif res == "0-1":
            return [], (0.0, "0-1")
        return [], (50.0, "½")

    with lock:
        engine.configure({"SelfElo": self_elo, "OppoElo": oppo_elo})
        info = engine.analyse(board, chess.engine.Limit(nodes=1), multipv=10)

    eval_data = score_to_eval_bar(info[0].get("score") if info else None)

    cands = []
    for rank, entry in enumerate(info):
        if "pv" in entry and entry["pv"]:
            p = 1.0 / (rank + 1.5)
            cands.append((entry["pv"][0], math.log(p), p))

    if not cands:
        return [], eval_data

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
    return ranked[:5], eval_data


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
        coordinates=True,
        size=460,
    )


# --- Sidebar Controls ---
st.sidebar.title("♟️ Predictor Settings")
mode = st.sidebar.radio(
    "Select Mode",
    ["📡 Live Game & PGN Tracker", "🧠 Interactive Analysis Board"],
)

st.sidebar.divider()
self_elo = st.sidebar.number_input("Player to Move Elo", min_value=100, max_value=3500, value=1600, step=50)
oppo_elo = st.sidebar.number_input("Opponent Elo", min_value=100, max_value=3500, value=1600, step=50)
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

            preds, (white_pct, eval_label) = predict_human_moves(
                engine, lock, reranker, board, int(self_elo), int(oppo_elo), float(clock_sec)
            )
            last_move = moves[ply - 1] if ply > 0 else None

            col_eval, col_board, col_info = st.columns([0.14, 1.2, 1])
            with col_eval:
                st.markdown(render_eval_bar_html(white_pct, eval_label, flipped), unsafe_allow_html=True)
            with col_board:
                st.markdown(render_board_svg(board, preds, last_move, flipped), unsafe_allow_html=True)
            with col_info:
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

    board = chess.Board(st.session_state.analysis_start_fen)
    for uci in st.session_state.analysis_moves:
        board.push_uci(uci)

    b1, b2, b3 = st.columns([2, 1, 1])
    with b1:
        with st.form("move_input_form", clear_on_submit=True):
            col_in, col_btn = st.columns([3, 1])
            move_str = col_in.text_input(
                "Enter move",
                label_visibility="collapsed",
                placeholder="Click pieces on the board, or type move (e.g. e4, Nf3, O-O)",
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

    preds, (white_pct, eval_label) = predict_human_moves(
        engine, lock, reranker, board, int(self_elo), int(oppo_elo), float(clock_sec)
    )
    last_move = chess.Move.from_uci(st.session_state.analysis_moves[-1]) if st.session_state.analysis_moves else None
    svg_board = render_board_svg(board, preds, last_move, flipped)

    col_eval, col_board, col_info = st.columns([0.14, 1.2, 1])
    with col_eval:
        st.markdown(render_eval_bar_html(white_pct, eval_label, flipped), unsafe_allow_html=True)
    with col_board:
        board_event = clickable_board(
            data={
                "svg": svg_board,
                "flipped": flipped,
                "legal_moves": [m.uci() for m in board.legal_moves],
            },
            key="interactive_board",
            on_move_change=lambda: None,
        )
        clicked_move = getattr(board_event, "move", None)
        if clicked_move:
            m_obj = chess.Move.from_uci(clicked_move)
            if m_obj in board.legal_moves:
                st.session_state.analysis_moves.append(clicked_move)
                st.rerun()

    with col_info:
        if board.is_game_over():
            st.warning(f"Game Over: {board.result()}")
        else:
            turn = "White" if board.turn == chess.WHITE else "Black"
            st.subheader(f"Next Human Move ({turn} to move)")
            st.caption("Click a piece on the board or click any predicted move:")

            for rank, (m, prob) in enumerate(preds, 1):
                san = board.san(m)
                c_bar, c_play = st.columns([3, 1])
                c_bar.progress(prob, text=f"{rank}. **{san}** ({m.uci()}) — {prob * 100:.1f}%")
                if c_play.button(f"Play {san}", key=f"play_{rank}_{m.uci()}", use_container_width=True):
                    st.session_state.analysis_moves.append(m.uci())
                    st.rerun()

        st.divider()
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