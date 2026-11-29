import argparse
import io
import json
import math
import os
import random
import re
import sys

import chess
import chess.engine
import chess.pgn
import requests
import torch
import torch.nn as nn
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from reranker import HumanMoveReranker, extract_move_features

TOP_K = 10
CLK_PATTERN = re.compile(r"\[%clk (\d+):(\d+):(\d+)\]")
CHECKPOINT_FILE = "reranker_latest.pt"
STATE_FILE = "state.json"
REPLAY_FILE = "replay_buffer.pt"
MAX_REPLAY = 2000


def parse_clock_seconds(comment: str) -> float:
    match = CLK_PATTERN.search(comment)
    if not match:
        return 300.0
    h, m, s = map(int, match.groups())
    return float(h * 3600 + m * 60 + s)


def get_maia_candidates(engine, board, self_elo, oppo_elo, top_k=TOP_K):
    engine.configure({"SelfElo": self_elo, "OppoElo": oppo_elo})
    info = engine.analyse(board, chess.engine.Limit(nodes=1), multipv=top_k)
    candidates = []
    for rank, entry in enumerate(info):
        if "pv" in entry and entry["pv"]:
            # Smooth rank-based prior logit & probability proxy
            prob = 1.0 / (rank + 1.5)
            candidates.append((entry["pv"][0], math.log(prob), prob))
    # Normalize proxy probabilities
    total_p = sum(c[2] for c in candidates) or 1.0
    return [(m, logit, p / total_p) for m, logit, p in candidates]


def build_samples_from_pgn(pgn_text, maia_engine, max_positions=8):
    game = chess.pgn.read_game(io.StringIO(pgn_text))
    if game is None:
        return []

    try:
        w_elo = int(game.headers.get("WhiteElo", 1500))
        b_elo = int(game.headers.get("BlackElo", 1500))
    except ValueError:
        return []

    board = game.board()
    samples = []

    for ply, node in enumerate(game.mainline()):
        move = node.move
        if ply >= 8 and len(samples) < max_positions:
            self_elo = w_elo if board.turn == chess.WHITE else b_elo
            oppo_elo = b_elo if board.turn == chess.WHITE else w_elo
            clk = parse_clock_seconds(node.comment)

            cands = get_maia_candidates(maia_engine, board, self_elo, oppo_elo)
            cand_moves = [c[0] for c in cands]

            if move in cand_moves and len(cands) == TOP_K:
                target_idx = cand_moves.index(move)
                logits = [c[1] for c in cands]
                feats = [
                    extract_move_features(
                        board=board,
                        move=m,
                        maia_prob=p,
                        self_elo=self_elo,
                        oppo_elo=oppo_elo,
                        clock_sec=clk,
                        sharpness_cp=50.0,  # Plug in Stockfish sharpness when running on GPU
                        sf_cp_loss=0.0,
                    )
                    for m, _, p in cands
                ]
                samples.append((logits, feats, target_idx))

        board.push(move)

    return samples


def fetch_new_broadcasts(seen_ids, limit=3):
    resp = requests.get(f"https://lichess.org/api/broadcast?nb={limit}", timeout=15)
    resp.raise_for_status()
    new_ids, pgns = [], []
    for line in resp.text.strip().splitlines():
        tour = json.loads(line)["tour"]
        tid = tour["id"]
        if tid not in seen_ids:
            new_ids.append(tid)
            pgn_resp = requests.get(f"https://lichess.org/api/broadcast/{tid}.pgn", timeout=20)
            if pgn_resp.ok:
                pgns.append(pgn_resp.text)
    return new_ids, pgns


def evaluate(model, data, device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    total_loss = 0.0
    with torch.no_grad():
        for logits, feats, target in data:
            l = torch.tensor([logits], dtype=torch.float32, device=device)
            f = torch.tensor([feats], dtype=torch.float32, device=device)
            y = torch.tensor([target], dtype=torch.long, device=device)
            total_loss += loss_fn(model(l, f), y).item()
    return total_loss / max(len(data), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Run a fast local test without uploading to HF")
    parser.add_argument("--games", type=int, default=200, help="Number of standard games to stream")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device} | dry_run={args.dry_run}")

    hf_repo = os.environ.get("HF_REPO_ID")
    hf_token = os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_token) if (hf_repo and hf_token and not args.dry_run) else None

    # 1. Load state, model, and replay buffer
    state = {"last_broadcast_ids": [], "standard_offset": 0, "best_val_loss": 999.0}
    replay_buffer = []
    model = HumanMoveReranker().to(device)

    if api:
        for fname in (STATE_FILE, CHECKPOINT_FILE, REPLAY_FILE):
            try:
                path = hf_hub_download(repo_id=hf_repo, filename=fname, token=hf_token)
                if fname == STATE_FILE:
                    state = json.load(open(path))
                elif fname == CHECKPOINT_FILE:
                    model.load_state_dict(torch.load(path, map_location=device))
                elif fname == REPLAY_FILE:
                    replay_buffer = torch.load(path, map_location="cpu")
            except Exception:
                pass

    # 2. Launch Maia-3 UCI prior
    maia_cmd = [sys.executable, "-m", "maia3.uci", "--model", "maia3-5m", "--use-uci-history"]
    if device.type == "cpu":
        maia_cmd += ["--device", "cpu", "--no-use-amp"]
    maia_engine = chess.engine.SimpleEngine.popen_uci(maia_cmd)

    # 3. Collect fresh samples from Lichess Standard + Broadcasts
    fresh_samples = []
    num_games = 10 if args.dry_run else args.games
    ds = load_dataset("Lichess/standard-chess-games", split="train", streaming=True)
    for row in ds.skip(state["standard_offset"]).take(num_games):
        movetext = row.get("movetext", "")
        if not movetext:
            continue
        pgn = (
            f'[WhiteElo "{row.get("WhiteElo", 1500)}"]\n'
            f'[BlackElo "{row.get("BlackElo", 1500)}"]\n\n{movetext}'
        )
        fresh_samples.extend(build_samples_from_pgn(pgn, maia_engine, max_positions=4))

    new_b_ids, b_pgns = fetch_new_broadcasts(state["last_broadcast_ids"], limit=1 if args.dry_run else 5)
    for pgn in b_pgns:
        fresh_samples.extend(build_samples_from_pgn(pgn, maia_engine, max_positions=6))

    maia_engine.quit()
    print(f"Collected {len(fresh_samples)} fresh training positions.")

    if len(fresh_samples) < 10:
        print("Not enough samples collected. Exiting.")
        return

    # 4. Split validation (20%) and mix replay buffer (25% of train)
    random.shuffle(fresh_samples)
    split = max(2, int(len(fresh_samples) * 0.2))
    val_data = fresh_samples[:split]
    train_data = fresh_samples[split:]

    if replay_buffer:
        replay_k = min(len(replay_buffer), max(1, len(train_data) // 3))
        train_data += random.sample(replay_buffer, replay_k)
        random.shuffle(train_data)

    # 5. Train reranker
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    model.train()

    for epoch in range(3):
        for logits, feats, target in train_data:
            l = torch.tensor([logits], dtype=torch.float32, device=device)
            f = torch.tensor([feats], dtype=torch.float32, device=device)
            y = torch.tensor([target], dtype=torch.long, device=device)
            optimizer.zero_grad()
            loss = loss_fn(model(l, f), y)
            loss.backward()
            optimizer.step()

    val_loss = evaluate(model, val_data, device)
    print(f"Validation Log-Loss: {val_loss:.4f} (best: {state['best_val_loss']:.4f})")

    # 6. Validation Gate & Upload
    if val_loss < state["best_val_loss"]:
        torch.save(model.state_dict(), CHECKPOINT_FILE)
        replay_buffer = (replay_buffer + fresh_samples)[-MAX_REPLAY:]
        torch.save(replay_buffer, REPLAY_FILE)

        state["best_val_loss"] = val_loss
        state["standard_offset"] += num_games
        state["last_broadcast_ids"] = (new_b_ids + state["last_broadcast_ids"])[:200]
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=2)

        if api:
            for fname in (CHECKPOINT_FILE, STATE_FILE, REPLAY_FILE):
                api.upload_file(path_or_fileobj=fname, path_in_repo=fname, repo_id=hf_repo)
            print("Uploaded improved checkpoint, state, and replay buffer to Hugging Face Hub.")
        else:
            print("Dry-run complete: saved reranker_latest.pt locally.")
    else:
        print("Validation loss did not improve. Skipping upload.")


if __name__ == "__main__":
    main()