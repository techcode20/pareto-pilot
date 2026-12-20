"""Model Registry: tracks per-model cost, latency, and accuracy by task type.

Stats are tracked with sufficient statistics for continuous accuracy values
using Beta distribution parameters (alpha, beta) instead of binary Wilson
score intervals, which are inappropriate for continuous 0-1 accuracy values.

Cost model (proxy, no cloud billing):
  cost = size_mb * latency_s * memory_penalty + token_rate_estimate

Memory penalty kicks in when VRAM usage approaches total VRAM.
"""
import json, math, pathlib, sqlite3, threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from pp.store import ResultsStore


@dataclass
class TaskStats:
    """Sufficient statistics for a (model, task) pair.

    Uses Beta distribution parameters for continuous accuracy:
      alpha = 1 + sum(accuracy_i)   (prior 1 + observed successes)
      beta  = 1 + sum(1 - accuracy_i)  (prior 1 + observed failures)
    Expected accuracy = alpha / (alpha + beta).
    """

    n: int = 0
    alpha: float = 1.0   # Beta prior: successes
    beta: float = 1.0    # Beta prior: failures
    latency_sum: float = 0.0
    latency_sq: float = 0.0
    cost_sum: float = 0.0
    lat_n: int = 0       # latency observations (may exceed n: chat records latency without fake accuracy)

    @property
    def acc(self) -> float:
        """Expected accuracy from Beta distribution."""
        return self.alpha / (self.alpha + self.beta)

    @property
    def acc_lower(self) -> float:
        """Conservative lower bound using Beta quantile approximation."""
        # Use Wilson-like lower bound on the Beta mean
        if self.alpha + self.beta <= 2:  # just priors, no data
            return 0.0
        mean = self.acc
        var = (self.alpha * self.beta) / (
            (self.alpha + self.beta) ** 2 * (self.alpha + self.beta + 1)
        )
        # Approximate 95% lower bound: mean - 1.96 * sqrt(var)
        return max(0.0, mean - 1.96 * math.sqrt(var))

    @property
    def acc_upper(self) -> float:
        """Conservative upper bound using Beta quantile approximation."""
        if self.alpha + self.beta <= 2:
            return 1.0
        mean = self.acc
        var = (self.alpha * self.beta) / (
            (self.alpha + self.beta) ** 2 * (self.alpha + self.beta + 1)
        )
        return min(1.0, mean + 1.96 * math.sqrt(var))

    @property
    def _lat_denom(self) -> int:
        return self.lat_n or self.n

    @property
    def lat_mean(self) -> float:
        d = self._lat_denom
        return self.latency_sum / d if d > 0 else 0.0

    @property
    def lat_std(self) -> float:
        d = self._lat_denom
        if d < 2:
            return 0.0
        mean = self.lat_mean
        variance = self.latency_sq / d - mean * mean
        return math.sqrt(max(0.0, variance))

    @property
    def cost_mean(self) -> float:
        d = self._lat_denom
        return self.cost_sum / d if d > 0 else 0.0


@dataclass
class ModelProfile:
    name: str
    size_mb: float
    vram_mb: float = 0.0
    task_stats: dict = field(default_factory=dict)  # task -> TaskStats

    def cost_proxy(self, latency_s: float, vram_total_mb: Optional[float] = None,
                   input_tokens: int = 0, output_tokens: int = 0) -> float:
        """Estimated cost = size_mb * latency_s * memory_penalty + token_cost.

        memory_penalty grows quadratically as VRAM usage approaches total VRAM.
        token_cost is a flat estimate per token (proxy for API-style billing).
        """
        mem_penalty = 1.0
        if vram_total_mb and self.vram_mb > 0:
            usage_ratio = self.vram_mb / vram_total_mb
            mem_penalty = 1.0 + usage_ratio ** 2

        token_cost = (input_tokens + output_tokens) * 0.0001

        return self.size_mb * max(latency_s, 0.001) * mem_penalty + token_cost

    def stats_for(self, task: str) -> TaskStats:
        return self.task_stats.get(task, TaskStats())


def clean_model_name(name: str) -> str:
    """Ollama reports `name:latest`; the bare name resolves to :latest too
    and reads better in the UI/registry. Other tags are preserved."""
    return name[:-7] if name.endswith(":latest") else name


class ModelRegistry:
    """Loads model profiles from hardware profile + historical benchmark data.

    Thread-safe: all mutations go through self._lock.

    Cross-task transfer learning: when a task has few examples, stats are blended
    from similar tasks (keyword overlap on task descriptions).
    """

    def __init__(self, store: Optional[ResultsStore] = None, hw_profile: Optional[dict] = None,
                 vram_total_mb: Optional[float] = None, persist_live: bool = False,
                 live_path: Optional[str] = None):
        self.store = store or ResultsStore()
        self.hw = hw_profile or {}
        self.vram_total_mb = vram_total_mb
        self.models: dict[str, ModelProfile] = {}
        self.task_descriptions: dict[str, str] = {}
        self._lock = threading.RLock()
        # Live outcomes (chat/code/summarize runs) are recorded in memory by
        # default and lost on restart — which silently degrades routing
        # (e.g. all general tasks tie at the prior and the smallest model
        # wins). The API server opts in to persistence: every live outcome
        # is appended to a JSONL sidecar and replayed after the benchmark
        # DB on load/reload, so learned per-task stats survive restarts.
        self._persist_live = persist_live
        self._live_path = pathlib.Path(live_path) if live_path else (
            pathlib.Path(__file__).resolve().parent.parent / "results" / "live_runs.jsonl")
        self._load_from_db()

    def _load_from_db(self):
        """Populate model sizes from hardware profile; accuracy/latency from runs table."""
        self._load_sizes()
        self._load_stats()

    def _load_sizes(self):
        try:
            for row in self.store.db.execute(
                "SELECT DISTINCT model, mem_mb, vram_mb FROM runs WHERE mem_mb IS NOT NULL"
            ):
                model = row["model"]
                size_mb = row["mem_mb"] if row["mem_mb"] else 500.0
                vram_mb = row["vram_mb"] if row["vram_mb"] else 0.0
                self.models.setdefault(model, ModelProfile(name=model, size_mb=size_mb, vram_mb=vram_mb))
        except sqlite3.OperationalError:
            pass

    def _load_stats(self):
        try:
            rows = self.store.db.execute(
                "SELECT task, model, accuracy, latency_median_s FROM runs"
            )
            for row in rows:
                task, model = row["task"], row["model"]
                acc = row["accuracy"] if row["accuracy"] is not None else 0.0
                lat = row["latency_median_s"] if row["accuracy"] is not None else 0.0
                # Private path: replaying history must not re-persist it.
                self._update_stats(task, model, acc, lat)
        except sqlite3.OperationalError:
            pass
        if self._persist_live:
            self._replay_live()

    def _replay_live(self):
        try:
            lines = self._live_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                acc = rec.get("accuracy")
                if acc is None:
                    self._record_latency_locked(rec["task"], rec["model"],
                                                 float(rec["latency_s"]))
                else:
                    self._update_stats(rec["task"], rec["model"],
                                       float(acc), float(rec["latency_s"]))
            except (ValueError, KeyError, TypeError):
                continue

    def _append_live(self, task: str, model: str, accuracy, latency: float):
        if not self._persist_live:
            return
        try:
            self._live_path.parent.mkdir(parents=True, exist_ok=True)
            with self._live_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"task": task, "model": model,
                                     "accuracy": accuracy,
                                     "latency_s": latency}) + "\n")
        except OSError:
            pass

    def reload_stats(self):
        """Rebuild task stats from the runs DB (e.g. after a benchmark ran in
        another process) without double-counting: accumulated in-memory stats
        are cleared first, then replayed from the DB."""
        with self._lock:
            for profile in self.models.values():
                profile.task_stats = {}
            self._load_stats()

    def sync_from_ollama(self, models: dict[str, float]) -> list[str]:
        """Register every locally installed Ollama model ({name: size_bytes}).

        New models appear with no stats (benchmarking fills them in); existing
        profiles keep their task stats and only their size is refreshed to the
        on-disk size. Returns the names newly added.
        """
        added = []
        with self._lock:
            for raw_name, size_bytes in (models or {}).items():
                name = clean_model_name(raw_name)
                size_mb = size_bytes / 1e6 if size_bytes else 500.0
                profile = self.models.get(name)
                if profile is None:
                    self.models[name] = ModelProfile(name=name, size_mb=size_mb, vram_mb=0.0)
                    added.append(name)
                else:
                    profile.size_mb = size_mb
        return added

    def register_model(self, name: str, size_mb: float, vram_mb: float = 0.0):
        """Manually register a model (e.g. from ollama list)."""
        with self._lock:
            self.models[name] = ModelProfile(name=name, size_mb=size_mb, vram_mb=vram_mb)

    def update_from_run(self, task: str, model: str, accuracy: float, latency: float,
                        input_tokens: int = 0, output_tokens: int = 0, create: bool = True):
        """Incrementally update stats after a new run. Thread-safe.
        create=False: unknown models are ignored instead of being registered
        (a bogus forced model must not pollute the registry/Models list)."""
        with self._lock:
            if self._update_stats(task, model, accuracy, latency, input_tokens, output_tokens, create=create):
                self._append_live(task, model, accuracy, latency)

    def _update_stats(self, task: str, model: str, accuracy: float, latency: float,
                      input_tokens: int = 0, output_tokens: int = 0, create: bool = True):
        profile = self.models.get(model)
        if profile is None:
            if not create:
                return False
            profile = self.models.setdefault(model, ModelProfile(name=model, size_mb=500.0))
        st = profile.task_stats.get(task, TaskStats())
        st.n += 1
        # Beta update: treat accuracy as expected value of Beta distribution
        st.alpha += accuracy   # fractional success
        st.beta += (1.0 - accuracy)  # fractional failure
        st.latency_sum += latency
        st.latency_sq += latency * latency
        st.lat_n += 1
        cost = profile.cost_proxy(latency, self.vram_total_mb, input_tokens, output_tokens)
        st.cost_sum += cost
        profile.task_stats[task] = st
        return True

    def _record_latency_locked(self, task: str, model: str, latency: float, create: bool = True) -> bool:
        """record_latency body; caller must hold self._lock. Returns False
        when an unknown model was skipped (create=False)."""
        profile = self.models.get(model)
        if profile is None:
            if not create:
                return False
            profile = self.models.setdefault(model, ModelProfile(name=model, size_mb=500.0))
        st = profile.task_stats.get(task, TaskStats())
        st.latency_sum += latency
        st.latency_sq += latency * latency
        st.lat_n += 1
        st.cost_sum += profile.cost_proxy(latency, self.vram_total_mb)
        profile.task_stats[task] = st
        return True

    def record_latency(self, task: str, model: str, latency: float, create: bool = True):
        """Record latency ONLY, leaving accuracy stats untouched. Used for
        open-ended chat where no accuracy ground truth exists — recording a
        fake 0.5 would pin the displayed accuracy at 50% forever.
        create=False: unknown models are ignored (no phantom registrations)."""
        with self._lock:
            if self._record_latency_locked(task, model, latency, create=create):
                self._append_live(task, model, None, latency)

    def list_models(self) -> list[str]:
        with self._lock:
            return sorted(self.models.keys())

    def get_profile(self, model: str) -> Optional[ModelProfile]:
        with self._lock:
            return self.models.get(model)

    def candidate_models(self, task: str, min_accuracy: float = 0.0,
                         max_latency: float = float("inf"),
                         max_cost: float = float("inf"),
                         use_lower_bound: bool = True,
                         vram_total_mb: Optional[float] = None) -> list[tuple[str, ModelProfile, TaskStats]]:
        """Return (model, profile, stats) for models meeting constraints, sorted by cost."""
        vram = vram_total_mb or self.vram_total_mb
        out = []
        with self._lock:
            for model, profile in self.models.items():
                st = self.get_blended_stats(task, model)
                if st.n == 0:
                    est_acc_lower = 0.0  # no data, conservative lower bound
                    est_lat = profile.size_mb / 100.0
                    cost = profile.cost_proxy(est_lat, vram)
                    if est_acc_lower < min_accuracy or est_lat > max_latency or cost > max_cost:
                        continue
                    out.append((model, profile, TaskStats(n=0, alpha=1.0, beta=1.0,
                                                          latency_sum=est_lat,
                                                          latency_sq=est_lat * est_lat,
                                                          cost_sum=cost, lat_n=1)))
                    continue

                acc_metric = st.acc_lower if use_lower_bound else st.acc
                lat_metric = st.lat_mean + st.lat_std
                cost_metric = st.cost_mean

                if acc_metric < min_accuracy:
                    continue
                if lat_metric > max_latency:
                    continue
                if cost_metric > max_cost:
                    continue
                out.append((model, profile, st))

        out.sort(key=lambda x: x[2].cost_mean)
        return out

    def best_for(self, task: str, min_accuracy: float = 0.9,
                 max_latency: float = float("inf"),
                 max_cost: float = float("inf"),
                 use_lower_bound: bool = True,
                 vram_total_mb: Optional[float] = None) -> Optional[tuple[str, TaskStats]]:
        """Pick the cheapest model meeting all constraints for a task."""
        cands = self.candidate_models(task, min_accuracy, max_latency, max_cost,
                                      use_lower_bound, vram_total_mb)
        if not cands:
            return None
        model, profile, st = cands[0]
        return model, st

    def register_task_description(self, task: str, description: str):
        """Store a task description for cross-task similarity computation."""
        with self._lock:
            self.task_descriptions[task] = description

    def _task_similarity(self, task1: str, task2: str) -> float:
        """Compute keyword-overlap similarity between two task descriptions (0-1)."""
        d1 = self.task_descriptions.get(task1, "")
        d2 = self.task_descriptions.get(task2, "")
        if not d1 or not d2:
            return 0.0
        words1 = set(d1.lower().split())
        words2 = set(d2.lower().split())
        if not words1 or not words2:
            return 0.0
        intersection = words1 & words2
        union = words1 | words2
        return len(intersection) / len(union)

    def get_blended_stats(self, task: str, model: str,
                          min_own_examples: int = 5,
                          neighbor_weight_decay: float = 0.5) -> TaskStats:
        """Get stats for a (model, task), blending from similar tasks if own data is sparse."""
        with self._lock:
            profile = self.models.get(model)
            if profile is None:
                return TaskStats()

            own = profile.task_stats.get(task, TaskStats())
            if own.n >= min_own_examples:
                return own

            neighbors = []
            for other_task, other_st in profile.task_stats.items():
                if other_task == task:
                    continue
                sim = self._task_similarity(task, other_task)
                if sim > 0 and other_st.n > 0:
                    neighbors.append((sim, other_st))

            if not neighbors:
                return own

            neighbors.sort(key=lambda x: -x[0])
            neighbors = neighbors[:3]

            blended = TaskStats(
                n=own.n, alpha=own.alpha, beta=own.beta,
                latency_sum=own.latency_sum, latency_sq=own.latency_sq,
                cost_sum=own.cost_sum,
            )

            total_weight = own.n
            for rank, (sim, other_st) in enumerate(neighbors):
                weight = sim * (neighbor_weight_decay ** rank) * other_st.n
                blended.n += weight * other_st.n
                blended.alpha += weight * other_st.alpha
                blended.beta += weight * other_st.beta
                blended.latency_sum += weight * other_st.latency_sum
                blended.latency_sq += weight * other_st.latency_sq
                blended.cost_sum += weight * other_st.cost_sum
                total_weight += weight

            return blended

    def all_stats(self) -> dict:
        """Export all model stats for debugging/metrics."""
        with self._lock:
            return {
                m: {
                    "size_mb": p.size_mb,
                    "vram_mb": p.vram_mb,
                    "task_stats": {
                        t: {
                            "n": s.n,
                            "acc": s.acc,
                            "acc_lower": s.acc_lower,
                            "acc_upper": s.acc_upper,
                            "lat_mean": s.lat_mean,
                            "lat_std": s.lat_std,
                            "cost_mean": s.cost_mean,
                        }
                        for t, s in p.task_stats.items()
                    }
                }
                for m, p in self.models.items()
            }
