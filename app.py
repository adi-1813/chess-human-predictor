import io
import math
import os
import re
import shutil
import sys
import threading
from datetime import datetime
from urllib.parse import quote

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
    maia_cmd = [
        sys.executable, "-m", "maia3.uci",
        "--model", "maia3-5m",
        "--use-uci-history",
        "--device", "cpu",
        "--no-use-amp",
    ]
    maia_engine = chess.engine.SimpleEngine.popen_uci(maia_cmd)
    lock = threading.Lock()

    sf_engine = None
    sf_path = shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)
    if sf_path:
        try:
            sf_engine = chess.engine.SimpleEngine.popen_uci(sf_path)
            sf_engine.configure({"Threads": 2, "Hash": 64})
        except Exception:
            sf_engine = None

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
    return maia_engine, sf_engine, lock, reranker


def fetch_pgn(input_text: str) -> str:
    text = input_text.strip()
    if text.startswith("http://") or text.startswith("https://"):
        headers = {
            "Accept": "application/x-chess-pgn",
            "Cache-Control": "no-cache",
            "User-Agent": "HumanChessPredictor/1.0 (Streamlit)",
        }

        user_match = re.match(r"https?://(?:www\.)?lichess\.org/@/([a-zA-Z0-9_-]+)(?:/tv)?/?", text)
        game_match = re.match(r"https?://(?:www\.)?lichess\.org/(?:game/)?([a-zA-Z0-9]{8})[a-zA-Z0-9]*", text)

        if user_match:
            username = user_match.group(1)
            url = f"https://lichess.org/api/user/{username}/current-game?evals=0&clocks=1"
        elif game_match and "/broadcast/" not in text and "/study/" not in text and "/api/" not in text:
            game_id = game_match.group(1)
            url = f"https://lichess.org/game/export/{game_id}?evals=0&clocks=1"
        else:
            url = text

        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        return resp.text
    return text


def fetch_lichess_cloud_eval(fen: str, multi_pv: int = 3):
    """Fetches deep pre-computed Stockfish analysis (often 50M+ nodes) from Lichess."""
    try:
        url = f"https://lichess.org/api/cloud-eval?fen={quote(fen)}&multiPv={multi_pv}"
        resp = requests.get(
            url,
            headers={"User-Agent": "HumanChessPredictor/1.0 (Streamlit)"},
            timeout=3,
        )
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass
    return None


def make_pov_score_from_white(cp, mate, turn):
    """Converts a White-perspective cloud score into a PovScore relative to `turn`."""
    w_score = chess.engine.Mate(mate) if mate is not None else chess.engine.Cp(cp or 0)
    if turn == chess.WHITE:
        return chess.engine.PovScore(w_score, chess.WHITE)
    return chess.engine.PovScore(-w_score, chess.BLACK)


def format_pov_score(pov_score) -> str:
    if pov_score is None:
        return "0.0"
    w = pov_score.white()
    if w.is_mate():
        m = w.mate()
        return f"M{m}" if m > 0 else f"-M{abs(m)}"
    cp = w.score()
    if cp is None:
        return "0.0"
    pawns = cp / 100.0
    return f"+{pawns:.1f}" if pawns > 0 else f"{pawns:.1f}"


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

    clamped_cp = max(-1500, min(1500, cp))
    white_pct = 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * clamped_cp)) - 1.0)
    return white_pct, format_pov_score(pov_score)


def render_eval_bar_html(white_pct: float, label: str, flipped: bool = False) -> str:
    white_pct = max(2.0, min(98.0, white_pct))
    black_pct = 100.0 - white_pct

    top_color = "#f0f0f0" if flipped else "#2b2b2b"
    bot_color = "#2b2b2b" if flipped else "#f0f0f0"
    top_h = white_pct if flipped else black_pct
    bot_h = black_pct if flipped else white_pct

    white_ahead = white_pct >= 50.0
    label_on_top = (white_ahead and flipped) or (not white_ahead and not flipped)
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


def analyze_position(
    maia_engine,
    sf_engine,
    lock,
    reranker,
    board,
    self_elo,
    oppo_elo,
    clock_sec,
    node_budget=1_000_000,
):
    if board.is_game_over():
        res = board.result()
        if res == "1-0":
            return [], (100.0, "1-0"), None, None
        elif res == "0-1":
            return [], (0.0, "0-1"), None, None
        return [], (50.0, "½"), None, None

    # 1. Try Lichess Cloud Eval first (millions/billions of nodes instantly)
    cloud = fetch_lichess_cloud_eval(board.fen(), multi_pv=3)

    with lock:
        maia_engine.configure({"SelfElo": self_elo, "OppoElo": oppo_elo})
        maia_info = maia_engine.analyse(board, chess.engine.Limit(nodes=1), multipv=10)

        sf_info = None
        if cloud is None and sf_engine is not None:
            sf_info = sf_engine.analyse(board, chess.engine.Limit(nodes=node_budget), multipv=3)

    # Build Maia + Reranker probabilities
    cands = []
    for rank, entry in enumerate(maia_info):
        if "pv" in entry and entry["pv"]:
            p = 1.0 / (rank + 1.5)
            cands.append((entry["pv"][0], math.log(p), p))

    preds = []
    if cands:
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
        preds = sorted(zip([c[0] for c in cands], probs), key=lambda x: x[1], reverse=True)[:5]

    best_engine = None
    best_practical_human = None
    sf_best_rel_cp = None
    sf_move_scores = {}

    # Parse Lichess Cloud Eval if available
    if cloud and cloud.get("pvs"):
        top_pv = cloud["pvs"][0]
        pv_moves = [chess.Move.from_uci(u) for u in top_pv["moves"].split()[:8]]
        score = make_pov_score_from_white(top_pv.get("cp"), top_pv.get("mate"), board.turn)
        eval_data = score_to_eval_bar(score)
        sf_best_rel_cp = score.relative.score(mate_score=10000)

        best_engine = {
            "move": pv_moves[0],
            "eval_str": format_pov_score(score),
            "depth": cloud.get("depth", 0),
            "nodes": cloud.get("knodes", 0) * 1000,
            "source": "Lichess Cloud",
            "pv_san": board.variation_san(pv_moves),
        }
        for pv_entry in cloud["pvs"]:
            m_first = chess.Move.from_uci(pv_entry["moves"].split()[0])
            sc = make_pov_score_from_white(pv_entry.get("cp"), pv_entry.get("mate"), board.turn)
            sf_move_scores[m_first] = sc

    # Otherwise parse Local Stockfish
    elif sf_info and "pv" in sf_info[0] and sf_info[0]["pv"]:
        sf_best_score = sf_info[0]["score"]
        eval_data = score_to_eval_bar(sf_best_score)
        sf_best_rel_cp = sf_best_score.relative.score(mate_score=10000)
        pv_moves = sf_info[0]["pv"][:8]

        best_engine = {
            "move": pv_moves[0],
            "eval_str": format_pov_score(sf_best_score),
            "depth": sf_info[0].get("depth", 0),
            "nodes": sf_info[0].get("nodes", 0),
            "source": "Local Stockfish",
            "pv_san": board.variation_san(pv_moves),
        }
        for entry in sf_info:
            if "pv" in entry and entry["pv"] and "score" in entry:
                sf_move_scores[entry["pv"][0]] = entry["score"]
    else:
        primary_score = maia_info[0].get("score") if maia_info else None
        eval_data = score_to_eval_bar(primary_score)

    # Evaluate top human moves against Stockfish to find Best Practical Human Move
    if sf_best_rel_cp is not None and preds:
        evaluated_humans = []
        for m, prob in preds:
            sc = sf_move_scores.get(m)
            if sc is None and sf_engine is not None:
                with lock:
                    res = sf_engine.analyse(board, chess.engine.Limit(nodes=100_000), root_moves=[m])
                    sc = res.get("score")
            if sc is not None:
                rel_cp = sc.relative.score(mate_score=10000)
                cp_loss = max(0, sf_best_rel_cp - rel_cp)
                evaluated_humans.append({
                    "move": m,
                    "prob": prob,
                    "eval_str": format_pov_score(sc),
                    "cp_loss": cp_loss,
                })

        if evaluated_humans:
            solid_moves = [h for h in evaluated_humans if h["cp_loss"] <= 35]
            best_practical_human = (
                max(solid_moves, key=lambda h: h["prob"])
                if solid_moves
                else min(evaluated_humans, key=lambda h: h["cp_loss"])
            )
    elif preds:
        best_practical_human = {
            "move": preds[0][0],
            "prob": preds[0][1],
            "eval_str": eval_data[1],
            "cp_loss": None,
        }

    return preds, eval_data, best_engine, best_practical_human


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


def render_recommendation_cards(board, best_engine, best_practical_human):
    c1, c2 = st.columns(2)
    with c1:
        if best_engine:
            m = best_engine["move"]
            st.metric(
                label="🤖 Best Engine Move",
                value=f"{board.san(m)}",
                delta=f"Eval: {best_engine['eval_str']}",
                delta_color="off",
            )
        else:
            st.metric(label="🤖 Best Engine Move", value="N/A", delta="Add stockfish to packages.txt", delta_color="off")

    with c2:
        if best_practical_human:
            m = best_practical_human["move"]
            loss_txt = f" ({best_practical_human['cp_loss'] / 100:.2f} loss)" if best_practical_human["cp_loss"] is not None else ""
            st.metric(
                label="🏆 Best Human Move (Lead)",
                value=f"{board.san(m)}",
                delta=f"Eval: {best_practical_human['eval_str']} • {best_practical_human['prob'] * 100:.0f}% human{loss_txt}",
                delta_color="off",
            )

    if best_engine:
        nodes_m = best_engine["nodes"] / 1_000_000
        st.caption(
            f"**{best_engine['source']}** • Depth `{best_engine['depth']}` • `{nodes_m:.2f}M` nodes  \n"
            f"**Best Line:** `{best_engine['pv_san']}`"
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

node_options = {
    "Fast (250K nodes)": 250_000,
    "Deep (1M nodes)": 1_000_000,
    "Ultra (3M nodes)": 3_000_000,
    "Extreme (5M nodes)": 5_000_000,
}
search_label = st.sidebar.selectbox("Engine Search Depth", list(node_options.keys()), index=1)
node_budget = node_options[search_label]

flipped = st.sidebar.checkbox("Flip Board (Black at bottom)", value=False)

maia_engine, sf_engine, lock, reranker = load_models()


# ==========================================
# MODE 1: LIVE GAME & PGN TRACKER
# ==========================================
if mode == "📡 Live Game & PGN Tracker":
    st.title("📡 Live Game & PGN Tracker")

    pgn_input = st.text_area(
        "Paste a live Lichess game URL, user TV link, Broadcast .pgn link, or raw PGN text:",
        placeholder="https://lichess.org/@/username/tv  OR  https://lichess.org/game/srNcPWhtsWap",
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
            st.info("Paste a Lichess game URL, user TV link, Broadcast PGN link, or raw PGN above to start.")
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

            preds, (white_pct, eval_label), best_engine, best_practical = analyze_position(
                maia_engine, sf_engine, lock, reranker, board, int(self_elo), int(oppo_elo), float(clock_sec), node_budget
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
                    render_recommendation_cards(board, best_engine, best_practical)
                    st.divider()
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

    preds, (white_pct, eval_label), best_engine, best_practical = analyze_position(
        maia_engine, sf_engine, lock, reranker, board, int(self_elo), int(oppo_elo), float(clock_sec), node_budget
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
            render_recommendation_cards(board, best_engine, best_practical)
            st.divider()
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