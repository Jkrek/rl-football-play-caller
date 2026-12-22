"""Train the movement model and grade it on weeks it never trained on.

    python -m movement.train
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import AFTER, BEFORE, SECONDS, TEST_WEEKS, TRAIN_WEEKS, fit_routes, label_routes, load, mirror, route_share
from .model import MovementModel

CACHE, SAVED = Path("data/tracking/plays.pt"), Path("models/movement.pt")


def prepare():
    if CACHE.exists():
        return torch.load(CACHE, weights_only=True)
    train, test = load(TRAIN_WEEKS), load(TEST_WEEKS)
    centres = fit_routes(train)
    train["route"], test["route"] = label_routes(train, centres), label_routes(test, centres)
    out = {"train": train, "test": test, "centres": centres}
    torch.save(out, CACHE)
    return out


def pick(plays, index):
    out = {k: v[index] for k, v in plays.items()}
    out["present"] = out["role"] >= 0
    first = BEFORE - out["frames"][:, 0]
    out["start"] = out["track"][torch.arange(len(index)), first]
    return out


def run(model, play, follow, noise=0.0):
    """Play a batch forward. While `follow` is set, real positions are used until the throw.

    Returns positions at every frame, and the acceleration errors while following.
    """
    track, n, m = play["track"], play["frames"][:, 0], play["frames"][:, 1]
    first, begin, finish = BEFORE - n, int(BEFORE - n.max()), int(BEFORE + m.max())
    who, memory = model.who(play), model.start(play)
    place, pace = play["start"], torch.zeros_like(play["start"])
    places, errors = [None] * (BEFORE + AFTER), []
    for f in range(begin, finish - 1):
        waiting = f < first  # this play has not been snapped yet
        play["age"] = (f - first).clamp(min=0) * SECONDS
        to_throw = torch.full((len(n),), (BEFORE - 1 - f) * SECONDS)
        to_land = (BEFORE - 1 + m - f) * SECONDS
        if follow and f < BEFORE:
            real = track[:, f]
            back = torch.where((f - 1 >= first)[:, None, None], track[:, max(f - 1, 0)], real)
            place = torch.where(waiting[:, None, None], play["start"], real)
            pace = torch.where(waiting[:, None, None], torch.zeros_like(real), (real - back) / SECONDS)
            if noise:
                place, pace = place + noise * .1 * torch.randn_like(place), pace + noise * .3 * torch.randn_like(pace)
        push, fresh = model.step(place, pace, memory, who, play, to_throw, to_land)
        memory = torch.where(waiting[:, None, None], memory, fresh)
        ahead, quick = model.move(place, pace, push)
        if follow and f < BEFORE - 1:
            want = (track[:, f + 1] - track[:, f]) / SECONDS
            good = play["seen"][:, f + 1] & play["seen"][:, f] & ~waiting[:, None]
            errors.append((F.smooth_l1_loss(quick, want, reduction="none").sum(-1) * good).sum() / good.sum().clamp(min=1))
        else:
            place, pace = torch.where(waiting[:, None, None], place, ahead), torch.where(waiting[:, None, None], pace, quick)
            places[f + 1] = place
        if follow and f == BEFORE - 1:
            places[f + 1] = place
    return places, errors


def distance_loss(play, places, start):
    total = count = 0
    for f in range(start, BEFORE + AFTER):
        if places[f] is None:
            continue
        good = play["seen"][:, f]
        total = total + (F.smooth_l1_loss(places[f], play["track"][:, f], reduction="none", beta=.5).sum(-1) * good).sum()
        count = count + good.sum()
    return total / count


@torch.no_grad()
def grade(model, plays, follow=True, batch=256):
    """Root mean square error per axis in yards, the competition's metric, after the throw."""
    model.eval()
    square, count = torch.zeros(3), torch.zeros(3)
    for index in torch.arange(len(plays["frames"])).split(batch):
        play = pick(plays, index)
        places, _ = run(model, play, follow)
        for f in range(BEFORE, BEFORE + AFTER):
            if places[f] is None:
                continue
            miss = ((places[f] - play["track"][:, f]) ** 2).sum(-1) * play["seen"][:, f]
            for k, who in enumerate((play["role"] == 1, play["role"] == 3)):
                square[k] += (miss * who).sum(); count[k] += (play["seen"][:, f] & who).sum()
    square[2], count[2] = square[:2].sum(), count[:2].sum()
    model.train()
    return dict(zip(("target", "coverage", "all"), (square / count / 2).sqrt().tolist()))


@torch.no_grad()
def simple_guess(plays, chase):
    """Keep running at the same velocity. With `chase`, the target runs straight to the ball."""
    play = pick(plays, torch.arange(len(plays["frames"])))
    now, back = play["track"][:, BEFORE - 1], play["track"][:, BEFORE - 2]
    pace, square, count = now - back, 0, 0
    m = play["frames"][:, 1].float()[:, None, None]
    for f in range(BEFORE, BEFORE + AFTER):
        k = f - BEFORE + 1
        guess = now + pace * k
        if chase:
            guess = torch.where((play["role"] == 1)[..., None], now + (play["land"][:, None] - now) * (k / m).clamp(max=1), guess)
        square += (((guess - play["track"][:, f]) ** 2).sum(-1) * play["seen"][:, f]).sum(); count += play["seen"][:, f].sum()
    return float((square / count / 2).sqrt())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--epochs", type=int, default=30)
    cli.add_argument("--batch", type=int, default=64)
    cli.add_argument("--out", default="benchmarks/movement.json")
    args = cli.parse_args()
    torch.manual_seed(0)
    data = prepare()
    train, test = data["train"], data["test"]
    print(f"{len(train['frames'])} training plays, {len(test['frames'])} held out", flush=True)
    routes = {"centres": data["centres"], "share": route_share(train, train["route"])}
    model = MovementModel()
    model.step = torch.compile(model.step)  # about twice as fast on a CPU
    torch.set_flush_denormal(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    # Similar lengths go together, which keeps the loop over frames short.
    length = train["frames"][:, 0] + train["frames"][:, 1]
    batches = len(length) // args.batch
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-3, epochs=args.epochs, steps_per_epoch=batches, pct_start=.1)
    average = {k: v.clone() for k, v in model.state_dict().items()}
    clock = time.time()
    for epoch in range(args.epochs):
        order = (length + 6 * torch.rand(len(length))).argsort()[:batches * args.batch].view(batches, -1)
        sums = [0.0, 0.0, 0.0]
        for index in order[torch.randperm(batches)]:
            play = pick(train, index)
            if torch.rand(()) < .5:
                play = mirror(play)
            # Alternate between finishing real plays and playing whole downs from the snap.
            follow = bool(torch.rand(()) < .6)
            places, errors = run(model, play, follow, noise=float(follow))
            loss = distance_loss(play, places, BEFORE)
            if follow:
                loss = loss + .5 * torch.stack(errors).mean()
                sums[0] += float(loss)
            else:
                loss = .5 * loss + distance_loss(play, places, 0)
                sums[1] += float(loss)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step(); schedule.step()
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    average[k].lerp_(v, .002)
        note = f"epoch {epoch + 1} finish {sums[0] / batches / .6:.3f} whole {sums[1] / batches / .4:.3f} {time.time() - clock:.0f}s"
        if epoch % 3 == 2 or epoch == args.epochs - 1:
            smooth = MovementModel(); smooth.load_state_dict(average)
            note += f" held out {grade(smooth, test)}"
            torch.save({"model": average, **routes}, SAVED)
        print(note, flush=True)
    smooth = MovementModel(); smooth.load_state_dict(average)
    report = {"metric": "RMSE per axis in yards after the throw (Big Data Bowl 2026 metric)", "train_weeks": list(TRAIN_WEEKS), "held_out_weeks": list(TEST_WEEKS),
              "train_plays": len(train["frames"]), "held_out_plays": len(test["frames"]), "model": grade(smooth, test),
              "same velocity": simple_guess(test, False), "same velocity, target runs to the ball": simple_guess(test, True),
              "model, whole play from the snap": grade(smooth, test, follow=False)}
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
