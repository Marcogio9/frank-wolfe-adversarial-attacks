"""CLI to run Frank-Wolfe adversarial attacks on trained CNN models."""

import argparse
import numpy as np
import torch
import torch.nn.functional as F

from src import (
    AwayStepFrankWolfeAttack,
    DATASET_CLASSES,
    FrankWolfeAttack,
    PairwiseFrankWolfeAttack,
    accuracy,
    infer,
    load_data,
    load_model,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Frank-Wolfe adversarial attacks.")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_CLASSES.keys()),
        default="numbers",
        help="Dataset to attack.",
    )
    parser.add_argument(
        "--method",
        choices=["fw", "asfw", "pfw"],
        default="fw",
        help="Frank-Wolfe variant: fw, asfw, or pfw.",
    )
    parser.add_argument("--weights", type=str, default=None, help="Model weights path.")
    parser.add_argument("--eps", type=float, default=0.05, help="L-infinity perturbation budget.")
    parser.add_argument("--max-iter", type=int, default=20, help="Maximum FW iterations.")
    parser.add_argument("--tol", type=float, default=0.05, help="Frank-Wolfe gap tolerance.")
    parser.add_argument(
        "--step-size",
        choices=["decay", "ls"],
        default="decay",
        help="Step-size rule: 'decay' (2/(k+2)) or 'ls' (line search).",
    )
    parser.add_argument("--beta", type=float, default=0.0, help="Momentum coefficient (FW/PFW).")
    parser.add_argument(
        "--target",
        type=int,
        default=-1,
        help="Target class index for targeted attack (-1 for untargeted).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=100,
        help="Number of correctly classified test samples to attack.",
    )
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights_path = args.weights or f"{args.dataset}.pth"

    _, x_te, _, y_te = load_data(args.dataset, data_dir=args.data_dir, device=device)
    img_side = int(x_te.shape[1] ** 0.5)
    num_classes = len(DATASET_CLASSES[args.dataset])

    model = load_model(weights_path, input_shape=(img_side, img_side), output_size=num_classes, device=device)
    clean_preds = infer(model, x_te, input_shape=(img_side, img_side), device=device)
    clean_acc = accuracy(y_te, clean_preds)
    print(f"[{args.dataset}] Clean test accuracy: {clean_acc * 100:.2f}%")

    mask = clean_preds == y_te
    x_selected = x_te[mask][: args.num_samples]
    y_selected = y_te[mask][: args.num_samples]
    y_one_hot = F.one_hot(y_selected, num_classes=num_classes).float()

    common_kwargs = dict(
        model=model,
        num_classes=num_classes,
        eps=args.eps,
        max_iter=args.max_iter,
        tol=args.tol,
        step_size_method=args.step_size,
        target=args.target,
    )

    if args.method == "fw":
        attacker = FrankWolfeAttack(**common_kwargs, beta=args.beta)
    elif args.method == "asfw":
        attacker = AwayStepFrankWolfeAttack(**common_kwargs)
    else:
        attacker = PairwiseFrankWolfeAttack(**common_kwargs, beta=args.beta if args.beta > 0 else None)

    result = attacker.attack_batch(x_selected, y_one_hot, show_progress=True)
    adv_preds = infer(model, result.adv_examples, input_shape=(img_side, img_side), device=device)
    adv_acc = accuracy(y_selected, adv_preds)
    asr = (1.0 - adv_acc) * 100.0 if args.target == -1 else (adv_preds == args.target).float().mean().item() * 100.0

    print(f"\n--- {args.method.upper()} Attack Summary ---")
    print(f"Samples attacked : {len(x_selected)}")
    print(f"Epsilon (L_inf)  : {args.eps}")
    print(f"Post-attack Acc  : {adv_acc * 100:.2f}%")
    print(f"Attack Success   : {asr:.2f}%")
    print(f"Avg iterations   : {np.mean(result.iterations):.2f}")
    print(f"Elapsed time     : {result.elapsed_time:.2f}s")


if __name__ == "__main__":
    main()
