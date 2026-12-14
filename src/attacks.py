"""Frank-Wolfe, Away-Step Frank-Wolfe, and Pairwise Frank-Wolfe adversarial attacks."""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import time

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from .losses import KLDivergenceToMaskedUniformLoss, KLDivergenceToTargetLoss


@dataclass
class AttackResult:
    """Container for adversarial attack outputs."""

    adv_examples: torch.Tensor
    iterations: List[int]
    elapsed_time: float


class BaseFrankWolfeAttack:
    """Base class for L-infinity constrained Frank-Wolfe adversarial attacks."""

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        eps: float = 0.05,
        max_iter: int = 20,
        tol: float = 0.05,
        step_size_method: str = "decay",
        target: int = -1,
        line_search_steps: int = 50,
    ) -> None:
        if step_size_method not in ("ls", "decay"):
            raise ValueError("step_size_method must be 'ls' or 'decay'")

        self.model = model
        self.num_classes = num_classes
        self.eps = eps
        self.max_iter = max_iter
        self.tol = tol
        self.step_size_method = step_size_method
        self.target = target
        self.line_search_steps = line_search_steps
        self.criterion: nn.Module = (
            KLDivergenceToMaskedUniformLoss(num_classes)
            if target == -1
            else KLDivergenceToTargetLoss(num_classes, target)
        )

    @staticmethod
    def lmo(x: torch.Tensor, grad: torch.Tensor, eps: float) -> torch.Tensor:
        """Linear Minimization Oracle over the L-infinity ball of radius eps."""
        return -eps * grad.sign() + x

    def _line_search(
        self,
        xk: torch.Tensor,
        y: torch.Tensor,
        direction: torch.Tensor,
        img_side: int,
        max_step: float = 1.0,
    ) -> float:
        """Exact grid line search along `direction`."""
        steps = np.linspace(
            max_step / self.line_search_steps, max_step, self.line_search_steps
        )
        losses = []
        with torch.no_grad():
            for step in steps:
                candidate = xk + float(step) * direction
                output = self.model(candidate.view(-1, 1, img_side, img_side))
                losses.append(self.criterion(output, y).item())
        return float(steps[int(np.argmin(losses))])

    @staticmethod
    def _find_away_vertex(
        active_set: List[torch.Tensor], grad: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
        """Find the vertex in the active set maximizing <grad, v>."""
        grad_flat = grad.reshape(-1)
        best_val = -float("inf")
        best_v = active_set[0]
        best_idx = 0
        for i, v in enumerate(active_set):
            val = torch.dot(grad_flat, v.reshape(-1)).item()
            if val > best_val:
                best_val = val
                best_v = v
                best_idx = i
        return best_v, best_idx

    def attack_single(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Run the attack on a single sample x of shape [1, D]."""
        raise NotImplementedError

    def attack_batch(
        self,
        x_batch: torch.Tensor,
        y_one_hot: torch.Tensor,
        show_progress: bool = True,
    ) -> AttackResult:
        """Run the attack sample-by-sample over a batch."""
        adv_list = []
        iters: List[int] = []
        start = time.time()

        indices = range(len(x_batch))
        if show_progress:
            indices = tqdm(indices, desc=self.__class__.__name__)

        for i in indices:
            x_i = x_batch[i : i + 1]
            y_i = y_one_hot[i : i + 1]
            x_adv, k = self.attack_single(x_i, y_i)
            adv_list.append(x_adv.detach())
            iters.append(k)

        elapsed = time.time() - start
        return AttackResult(
            adv_examples=torch.cat(adv_list, dim=0),
            iterations=iters,
            elapsed_time=elapsed,
        )


class FrankWolfeAttack(BaseFrankWolfeAttack):
    """Standard Frank-Wolfe attack with optional momentum."""

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        eps: float = 0.04,
        max_iter: int = 20,
        tol: float = 0.05,
        beta: float = 0.0,
        step_size_method: str = "decay",
        target: int = -1,
        line_search_steps: int = 50,
    ) -> None:
        super().__init__(
            model=model,
            num_classes=num_classes,
            eps=eps,
            max_iter=max_iter,
            tol=tol,
            step_size_method=step_size_method,
            target=target,
            line_search_steps=line_search_steps,
        )
        self.beta = beta

    def attack_single(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, int]:
        img_side = int(x.shape[1] ** 0.5)
        xk = x.clone().detach().requires_grad_(True)
        mt = torch.zeros_like(xk)
        k = 0

        for k in range(self.max_iter):
            self.model.zero_grad()
            if xk.grad is not None:
                xk.grad.zero_()

            logits = self.model(xk.view(-1, 1, img_side, img_side))
            loss = self.criterion(logits, y)
            loss.backward()

            grad = xk.grad.detach()
            mt = self.beta * mt + (1.0 - self.beta) * grad

            s = self.lmo(xk, mt, self.eps)
            d = s - xk
            gap = torch.sum(-grad * d).item()

            if k > 0 and gap <= self.tol:
                break

            if self.step_size_method == "ls":
                gamma = self._line_search(xk, y, d, img_side, max_step=1.0)
            else:
                gamma = 2.0 / (k + 2)

            with torch.no_grad():
                xk.add_(gamma * d).clamp_(0.0, 1.0)
            xk.requires_grad_(True)

        return xk.detach(), k


class AwayStepFrankWolfeAttack(BaseFrankWolfeAttack):
    """Away-Step Frank-Wolfe (ASFW) adversarial attack."""

    def attack_single(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, int]:
        img_side = int(x.shape[1] ** 0.5)
        xk = x.clone().detach().requires_grad_(True)
        active_set: List[torch.Tensor] = [xk.detach().clone()]
        alpha: List[float] = [1.0]
        k = 0

        for k in range(self.max_iter):
            self.model.zero_grad()
            if xk.grad is not None:
                xk.grad.zero_()

            logits = self.model(xk.view(-1, 1, img_side, img_side))
            loss = self.criterion(logits, y)
            loss.backward()

            grad = xk.grad.detach()
            st = self.lmo(xk, grad, self.eps)
            dt_fw = st - xk

            vt, vidx = self._find_away_vertex(active_set, grad)
            dt_away = xk - vt

            gap_fw = torch.dot(-grad.reshape(-1), dt_fw.reshape(-1)).item()
            gap_away = torch.dot(-grad.reshape(-1), dt_away.reshape(-1)).item()

            if k > 0 and gap_fw <= self.tol:
                break

            if gap_fw >= gap_away:
                dt = dt_fw
                gamma_max = 1.0
                step_type = "FW"
            else:
                dt = dt_away
                a_v = alpha[vidx]
                gamma_max = 1.0 if a_v == 1.0 else min(a_v / (1.0 - a_v), 100.0)
                step_type = "AS"

            if self.step_size_method == "ls":
                gamma_t = self._line_search(xk, y, dt, img_side, max_step=gamma_max)
            else:
                gamma_t = 2.0 / (k + 2)

            with torch.no_grad():
                xk = torch.clamp(xk + gamma_t * dt, 0.0, 1.0).detach().requires_grad_(True)

            if step_type == "FW":
                if gamma_t == 1.0:
                    active_set = [st.detach().clone()]
                    alpha = [1.0]
                else:
                    active_set.append(st.detach().clone())
                    alpha = [(1.0 - gamma_t) * a for a in alpha]
                    alpha.append(gamma_t)
            else:
                a_v = alpha[vidx]
                alpha = [(1.0 + gamma_t) * a for a in alpha]
                alpha[vidx] = (1.0 + gamma_t) * a_v - gamma_t
                if alpha[vidx] < 0:
                    active_set.pop(vidx)
                    alpha.pop(vidx)

        return xk.detach(), k


class PairwiseFrankWolfeAttack(BaseFrankWolfeAttack):
    """Pairwise Frank-Wolfe (PFW) adversarial attack with optional momentum."""

    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        eps: float = 0.1,
        max_iter: int = 20,
        tol: float = 0.1,
        beta: Optional[float] = None,
        step_size_method: str = "ls",
        target: int = -1,
        line_search_steps: int = 50,
    ) -> None:
        super().__init__(
            model=model,
            num_classes=num_classes,
            eps=eps,
            max_iter=max_iter,
            tol=tol,
            step_size_method=step_size_method,
            target=target,
            line_search_steps=line_search_steps,
        )
        self.beta = beta

    def attack_single(self, x: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, int]:
        img_side = int(x.shape[1] ** 0.5)
        xk = x.clone().detach().requires_grad_(True)
        active_set: List[torch.Tensor] = [xk.detach().clone()]
        alpha: List[float] = [1.0]
        mt = torch.zeros_like(xk)
        k = 0

        for k in range(self.max_iter):
            self.model.zero_grad()
            if xk.grad is not None:
                xk.grad.zero_()

            logits = self.model(xk.view(-1, 1, img_side, img_side))
            loss = self.criterion(logits, y)
            loss.backward()

            grad = xk.grad.detach()
            if self.beta is not None:
                mt = self.beta * mt + (1.0 - self.beta) * grad
                direction_grad = mt
            else:
                direction_grad = grad

            st = self.lmo(xk, direction_grad, self.eps)
            vt, vidx = self._find_away_vertex(active_set, direction_grad)

            dt = st - vt
            gap_fw = torch.dot(-grad.reshape(-1), (st - xk).reshape(-1)).item()

            if k > 0 and gap_fw <= self.tol:
                break

            gamma_max = float(alpha[vidx])
            if self.step_size_method == "ls":
                gamma_t = self._line_search(xk, y, dt, img_side, max_step=gamma_max)
            else:
                gamma_t = min(2.0 / (k + 2), gamma_max)

            with torch.no_grad():
                xk = torch.clamp(xk + gamma_t * dt, 0.0, 1.0).detach().requires_grad_(True)

            alpha[vidx] -= gamma_t
            if alpha[vidx] <= 1e-12:
                active_set.pop(vidx)
                alpha.pop(vidx)
            active_set.append(st.detach().clone())
            alpha.append(gamma_t)

        return xk.detach(), k
