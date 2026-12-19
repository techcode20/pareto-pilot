import random
from dataclasses import dataclass, asdict, replace
from .pipeline import SinglePipeline, TEMPLATES

PROMPTS = TEMPLATES            # prompt variants: base / strict / terse

@dataclass(frozen=True)
class Genome:
    model: str
    n_shots: int
    use_schema: bool
    prompt: str
    no_think: bool = False          # Qwen3 only: append "/no_think" to the input
    shot_select: str = "random"     # "random" | "similar" (TF-IDF nearest train examples)

    def key(self):
        return f"{self.model}|{self.n_shots}|{int(self.use_schema)}|{self.prompt}|{int(self.no_think)}"
    def to_dict(self):
        return asdict(self)

def _norm(g):
    # Qwen3 always runs with /no_think: thinking mode needs far more than the token cap and scored ~0%.
    return replace(g, no_think="qwen" in g.model.lower())

class Space:
    def __init__(self, models, max_shots=6, prompts=None):
        self.models, self.max_shots = list(models), max_shots
        self.prompts = list(prompts or PROMPTS)

    def fix(self, g):
        return _norm(g)

    def random(self, rng):
        return _norm(Genome(rng.choice(self.models), rng.randint(0, self.max_shots),
                            rng.random() < 0.5, rng.choice(self.prompts), rng.random() < 0.5))

    def mutate(self, g, rng, n=None):
        for _ in range(n or rng.choice([1, 1, 2])):
            gene = rng.choice(["model", "n_shots", "use_schema", "prompt"])
            if gene == "model": g = replace(g, model=rng.choice(self.models))
            elif gene == "n_shots": g = replace(g, n_shots=min(self.max_shots, max(0, g.n_shots + rng.choice([-2, -1, 1, 2]))))
            elif gene == "use_schema": g = replace(g, use_schema=not g.use_schema)
            else: g = replace(g, prompt=rng.choice(self.prompts))
        return _norm(g)

    def crossover(self, a, b, rng):
        pick = lambda x, y: x if rng.random() < 0.5 else y
        return _norm(Genome(pick(a.model, b.model), pick(a.n_shots, b.n_shots), pick(a.use_schema, b.use_schema),
                            pick(a.prompt, b.prompt), pick(a.no_think, b.no_think)))

def build_pipeline(g, runner, spec, shot_pool, seed=0, logprobs=False):
    return SinglePipeline(runner, g.model, spec, shot_pool=shot_pool, n_shots=g.n_shots,
                          system_template=PROMPTS[g.prompt], use_schema=g.use_schema, seed=seed,
                          user_suffix="\n/no_think" if g.no_think else "", logprobs=logprobs,
                          shot_select=getattr(g, "shot_select", "random"))
