"""Cost-Aware Router with contextual bandit, circuit breaker, and retry.

Selection logic:
  1. Classify prompt → (task_category, complexity_score 0-1)
  2. Adjust constraints based on complexity
  3. Query ModelRegistry for candidates meeting constraints
  4. Use Thompson Sampling (Beta bandit) to balance exploration vs exploitation
  5. Circuit breaker: skip models with too many recent failures
  6. Retry: on failure, try next-cheapest candidate with exponential backoff
"""
import math, random, time, threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable, Any

from pp.model_registry import ModelRegistry, TaskStats
from pp.task_classifier import TaskClassification, TaskClassifier


@dataclass
class CircuitBreakerState:
    """Per-model, per-task circuit breaker."""
    failures: int = 0
    last_failure_time: float = 0.0
    state: str = "closed"  # closed | open | half_open

    def record_success(self):
        self.failures = 0
        self.state = "closed"

    def record_failure(self, now: float, threshold: int = 3, cooldown: float = 60.0):
        self.failures += 1
        self.last_failure_time = now
        if self.failures >= threshold:
            self.state = "open"

    def is_open(self, now: float, cooldown: float = 60.0) -> bool:
        """Pure query: does not mutate state. Use maybe_transition() for state changes."""
        if self.state == "closed":
            return False
        if self.state == "open":
            if now - self.last_failure_time > cooldown:
                return False  # caller should call maybe_transition_to_half_open()
            return True
        if self.state == "half_open":
            return False  # allow one trial
        return False

    def maybe_transition_to_half_open(self, now: float, cooldown: float = 60.0) -> bool:
        """If in open state and cooldown expired, move to half_open. Returns True if transitioned."""
        if self.state == "open" and now - self.last_failure_time > cooldown:
            self.state = "half_open"
            return True
        return False


@dataclass
class RouteDecision:
    model: str
    task_category: str
    complexity_score: float
    estimated_accuracy: float
    estimated_latency: float
    estimated_cost: float
    reason: str
    fallback: bool = False
    exploration: bool = False  # True if chosen by bandit exploration
    candidates_considered: int = 0  # number of candidates evaluated before selection
    measured_runs: int = 0  # measured runs behind estimated_accuracy (0 = unmeasured prior)


class CostAwareRouter:
    """Routes prompts to the most cost-effective model meeting constraints.

    Uses Thompson Sampling (Beta bandit) for exploration/exploitation balance.
    Circuit breaker skips models with repeated failures.
    """

    COMPLEXITY_ADJUST = {
        "simple": {"min_accuracy_delta": -0.05, "max_latency_delta": -2.0},
        "medium": {"min_accuracy_delta": 0.0, "max_latency_delta": 0.0},
        "complex": {"min_accuracy_delta": 0.05, "max_latency_delta": +5.0},
    }

    DEFAULT_CONSTRAINTS = {
        "min_accuracy": 0.90,
        "max_latency_s": 30.0,
        "max_cost": float("inf"),
    }

    # Known-good general-chat models in preference order, used only to break
    # ties among models with no measured data for a task (see fallback sort).
    _PREFERRED_MODELS = (
        "qwen3-0.6b-q8-t02", "hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0",
        "gemma3-1b-t02", "gemma3:1b",
        "qwen3-0.6b-q4-t02", "hf.co/unsloth/Qwen3-0.6B-GGUF:Q4_K_M",
        "gemma-strict-t02", "gemma-strict",
    )

    BANDIT_EXPLORATION = 0.15
    BANDIT_ALPHA_PRIOR = 1.0
    BANDIT_BETA_PRIOR = 1.0

    def __init__(self, registry: ModelRegistry, classifier: Optional[TaskClassifier] = None,
                 circuit_breaker_threshold: int = 3,
                 circuit_breaker_cooldown: float = 60.0,
                 bandit_enabled: bool = True,
                 rng_seed: Optional[int] = None):
        self.registry = registry
        self.classifier = classifier or TaskClassifier(None)
        self._classifier_ready = True

        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.circuit_breaker_cooldown = circuit_breaker_cooldown
        self.bandit_enabled = bandit_enabled
        self._rng = random.Random(rng_seed)

        self._bandit: dict[str, dict[str, tuple[float, float]]] = {}
        self._circuit: dict[str, dict[str, CircuitBreakerState]] = {}
        self._max_retries = 2

        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Bandit helpers
    # ------------------------------------------------------------------
    def _bandit_sample(self, task: str, model: str, st: TaskStats) -> float:
        """Thompson Sampling: draw from Beta(alpha, beta).

        All reads of st happen under the lock for thread safety.
        """
        if not self.bandit_enabled or st.n == 0:
            return st.acc_lower
        with self._lock:
            task_bandit = self._bandit.setdefault(task, {})
            alpha_p, beta_p = task_bandit.get(model, (self.BANDIT_ALPHA_PRIOR, self.BANDIT_BETA_PRIOR))
            n = st.n
            correct_sum = st.alpha - 1.0  # subtract prior to get observed successes
            failures = st.beta - 1.0       # subtract prior to get observed failures
        alpha = alpha_p + correct_sum
        beta = beta_p + failures
        return self._rng.betavariate(alpha, beta)

    def _bandit_update(self, task: str, model: str, success: bool):
        if not self.bandit_enabled:
            return
        with self._lock:
            task_bandit = self._bandit.setdefault(task, {})
            alpha, beta = task_bandit.get(model, (self.BANDIT_ALPHA_PRIOR, self.BANDIT_BETA_PRIOR))
            if success:
                alpha += 1
            else:
                beta += 1
            task_bandit[model] = (alpha, beta)

    # ------------------------------------------------------------------
    # Circuit breaker helpers
    # ------------------------------------------------------------------
    def _circuit_is_open(self, task: str, model: str, now: float) -> bool:
        with self._lock:
            task_cb = self._circuit.setdefault(task, {})
            cb = task_cb.get(model, CircuitBreakerState())
            return cb.is_open(now, self.circuit_breaker_cooldown)

    def circuit_maybe_transition(self, task: str, model: str, now: float) -> bool:
        """Transition circuit breaker from open to half_open if cooldown expired."""
        with self._lock:
            task_cb = self._circuit.setdefault(task, {})
            cb = task_cb.get(model, CircuitBreakerState())
            return cb.maybe_transition_to_half_open(now, self.circuit_breaker_cooldown)

    def record_success(self, task: str, model: str):
        """Public method: record a successful execution for circuit breaker."""
        with self._lock:
            task_cb = self._circuit.setdefault(task, {})
            cb = task_cb.get(model, CircuitBreakerState())
            cb.record_success()
            task_cb[model] = cb

    def record_failure(self, task: str, model: str, now: float):
        """Public method: record a failed execution for circuit breaker."""
        with self._lock:
            task_cb = self._circuit.setdefault(task, {})
            cb = task_cb.get(model, CircuitBreakerState())
            cb.record_failure(now, self.circuit_breaker_threshold, self.circuit_breaker_cooldown)
            task_cb[model] = cb

    def get_max_retries(self) -> int:
        """Public accessor for max retries."""
        return self._max_retries

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------
    def route(self, prompt: str, min_accuracy: float = 0.90,
              max_latency_s: float = 30.0, max_cost: float = float("inf"),
              known_tasks: Optional[list[str]] = None,
              force_model: Optional[str] = None,
              use_lower_bound: bool = True,
              on_failure: Optional[Callable[[str], Any]] = None,
              task_override: Optional[str] = None) -> RouteDecision:
        """Route a prompt to the best model."""
        if task_override:
            # Caller picked the task (UI select): keep heuristic complexity,
            # skip the (slow, LLM-backed) classification entirely.
            heuristic = self.classifier._heuristic_classify(prompt, known_tasks)
            task = task_override
            complexity = heuristic.complexity_score
        else:
            classification = self.classifier.classify(prompt, known_tasks)
            task = classification.task_category
            complexity = classification.complexity_score

        if complexity < 0.33:
            bucket = "simple"
        elif complexity < 0.66:
            bucket = "medium"
        else:
            bucket = "complex"
        adj = self.COMPLEXITY_ADJUST[bucket]
        eff_min_acc = max(0.0, min(1.0, min_accuracy + adj["min_accuracy_delta"]))
        eff_max_lat = max(1.0, max_latency_s + adj["max_latency_delta"])
        eff_max_cost = max_cost

        if force_model:
            profile = self.registry.get_profile(force_model)
            st = profile.stats_for(task) if profile else TaskStats()
            return RouteDecision(
                model=force_model,
                task_category=task,
                complexity_score=complexity,
                estimated_accuracy=st.acc,
                estimated_latency=st.lat_mean,
                estimated_cost=profile.cost_proxy(st.lat_mean) if profile else st.cost_mean,
                reason=f"forced model: {force_model}",
                candidates_considered=1,
                measured_runs=st.n,
            )

        cands = self.registry.candidate_models(
            task=task,
            min_accuracy=eff_min_acc,
            max_latency=eff_max_lat,
            max_cost=eff_max_cost,
            use_lower_bound=use_lower_bound,
        )

        now = time.time()

        available = []
        for model, profile, st in cands:
            if self._circuit_is_open(task, model, now):
                continue
            available.append((model, profile, st))

        selected = None
        exploration = False
        if available:
            scored = []
            for model, profile, st in available:
                bandit_score = self._bandit_sample(task, model, st)
                cost = profile.cost_proxy(st.lat_mean)
                score = bandit_score * 1000.0 - cost
                scored.append((score, model, profile, st, bandit_score))

            scored.sort(key=lambda x: -x[0])
            best_score, best_model, best_profile, best_st, bandit_score = scored[0]

            explore_prob = self.BANDIT_EXPLORATION
            if self._rng.random() < explore_prob and len(scored) > 1:
                chosen = self._rng.choice(scored[1:])
                _, selected_model, selected_profile, selected_st, _ = chosen
                exploration = True
            else:
                selected_model, selected_profile, selected_st = best_model, best_profile, best_st

            selected = (selected_model, selected_profile, selected_st)

        if not selected:
            all_cands = self.registry.candidate_models(
                task=task, min_accuracy=0.0, max_latency=float("inf"), max_cost=float("inf"),
                use_lower_bound=False,
            )
            all_cands = [(m, p, s) for m, p, s in all_cands if not self._circuit_is_open(task, m, now)]
            if all_cands:
                # Rank by accuracy first. Among accuracy ties, measured models
                # beat unmeasured ones; among UNMEASURED models (all at the
                # 0.5 prior — e.g. a task with no benchmark data yet), prefer
                # known-good chat models over the smallest model, which
                # would otherwise win every general task by cost alone and
                # is a poor chat model. Measured ties fall back to the
                # size-based cost proxy so a huge model never wins by accident.
                def _fallback_key(x):
                    m, p, s = x
                    pref = (self._PREFERRED_MODELS.index(m) if m in self._PREFERRED_MODELS
                            else len(self._PREFERRED_MODELS))
                    return (
                        -s.acc,
                        0 if s.n else 1,
                        pref if not s.n else 0,
                        p.cost_proxy(s.lat_mean if s.n else p.size_mb / 100.0),
                    )

                all_cands.sort(key=_fallback_key)
                model, profile, st = all_cands[0]
                cost = profile.cost_proxy(st.lat_mean)
                return RouteDecision(
                    model=model,
                    task_category=task,
                    complexity_score=complexity,
                    estimated_accuracy=st.acc,
                    estimated_latency=st.lat_mean,
                    estimated_cost=cost,
                    reason=f"fallback: no model met constraints, picked most accurate {model}",
                    fallback=True,
                    candidates_considered=len(all_cands),
                    measured_runs=st.n,
                )
            models = self.registry.list_models()
            if models:
                # No stats at all: use the smallest registered model, not an
                # arbitrary (possibly huge) first entry.
                model = min(
                    models,
                    key=lambda m: (self.registry.get_profile(m).size_mb
                                   if self.registry.get_profile(m) else float("inf")),
                )
                profile = self.registry.get_profile(model)
                return RouteDecision(
                    model=model,
                    task_category=task,
                    complexity_score=complexity,
                    estimated_accuracy=0.5,
                    estimated_latency=5.0,
                    estimated_cost=profile.size_mb * 5.0 if profile else 2500.0,
                    reason=f"ultimate fallback: no history, using {model}",
                    fallback=True,
                    candidates_considered=len(models),
                )
            raise RuntimeError("No models registered in ModelRegistry")

        model, profile, st = selected
        cost = profile.cost_proxy(st.lat_mean)
        bandit_note = " (exploration)" if exploration else " (bandit)"
        return RouteDecision(
            model=model,
            task_category=task,
            complexity_score=complexity,
            estimated_accuracy=st.acc,
            estimated_latency=st.lat_mean,
            estimated_cost=cost,
            reason=f"cost-aware: {bucket} task={task}, acc={st.acc:.1%}, lat={st.lat_mean:.2f}s{bandit_note}",
            exploration=exploration,
            candidates_considered=len(available),
            measured_runs=st.n,
        )

    # ------------------------------------------------------------------
    # Outcome recording
    # ------------------------------------------------------------------
    def record_outcome(self, task: str, model: str, accuracy: float, latency: float,
                       success: bool, failed: bool = False):
        """Feed execution results back into registry, bandit, and circuit breaker.

        This is the single source of truth for state updates. Callers should NOT
        call registry.update_from_run() or circuit breaker methods directly.
        Unknown models (e.g. a bogus forced model) are NOT registered.
        """
        if self.registry.get_profile(model) is not None:
            self.registry.update_from_run(task, model, accuracy, latency)
        self._bandit_update(task, model, success)

        now = time.time()
        if failed:
            self.record_failure(task, model, now)
        else:
            self.record_success(task, model)

    def record_latency_outcome(self, task: str, model: str, latency: float,
                               success: bool, failed: bool = False):
        """Record latency + circuit state WITHOUT touching accuracy stats
        (open-ended chat has no accuracy ground truth)."""
        if self.registry.get_profile(model) is not None:
            self.registry.record_latency(task, model, latency)
        now = time.time()
        if failed:
            self.record_failure(task, model, now)
        else:
            self.record_success(task, model)

    def record_retry(self, task: str, model: str, attempt: int, max_retries: int,
                     delay: float = 1.0):
        """Log a retry attempt (for audit/metrics)."""
        backoff = delay * (2 ** (attempt - 1))
        time.sleep(min(backoff, 30.0))

    def bandit_state(self, task: str) -> dict:
        with self._lock:
            task_bandit = self._bandit.get(task, {})
            return {m: {"alpha": a, "beta": b} for m, (a, b) in task_bandit.items()}

    def circuit_state(self, task: str) -> dict:
        with self._lock:
            task_cb = self._circuit.get(task, {})
            return {m: {"failures": c.failures, "state": c.state,
                        "last_failure": c.last_failure_time}
                    for m, c in task_cb.items()}
