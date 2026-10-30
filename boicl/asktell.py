from typing import Dict, List, Any, Union
from pydantic import Field
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore
import numpy as np
from functools import partial
from typing import *
from .llm_model import (
    get_llm,
    DiscreteDist,
    GaussDist,
)
from .aqfxns import (
    probability_of_improvement,
    expected_improvement,
    log_expected_improvement,
    upper_confidence_bound,
    greedy,
)
from .pool import Pool
from langchain.prompts.few_shot import FewShotPromptTemplate
from langchain.prompts.prompt import PromptTemplate
from langchain_community.vectorstores import FAISS, Chroma
from langchain_openai import OpenAIEmbeddings
from langchain.prompts.example_selector import (
    MaxMarginalRelevanceExampleSelector,
    SemanticSimilarityExampleSelector,
)

import re
import warnings


class QuantileTransformer:
    def __init__(self, values, n_quantiles):
        self.n_quantiles = n_quantiles
        self.quantiles = np.linspace(0, 1, n_quantiles + 1)
        self.values_quantiles = np.quantile(values, self.quantiles)

    def to_quantiles(self, values):
        quantile_scores = np.digitize(values, self.values_quantiles[1:-1])
        return quantile_scores

    def to_values(self, quantile_scores):
        values_from_scores = np.interp(
            quantile_scores, range(self.n_quantiles + 1), self.values_quantiles
        )
        return values_from_scores


class LabelSimilarityExampleSelector(SemanticSimilarityExampleSelector):
    examples: List[Dict] = Field(default_factory=list)

    # The inverse step exists to beat the incumbent, so the incumbent belongs in
    # its context: with pin_incumbent the best-performing run is always the first
    # example block, and the remaining slots go to the runs whose labels sit
    # closest to the requested value.
    pin_incumbent: bool = True

    @staticmethod
    def _label_value(y) -> float:
        """Scalar objective from a label that may not be a bare number.

        With a multi-component tell the inverse label is a sentence such as
        "MoC weight fraction: 0.0%, sigma: 2.000%. Mo2C weight fraction: ...",
        where the objective is the first number. A plain-string tell gives the
        number directly.
        """
        try:
            return float(y)
        except (TypeError, ValueError):
            m = re.search(r"[-+]?\d*\.?\d+", str(y))
            if m is None:
                raise ValueError(f"no numeric label found in {y!r}")
            return float(m.group(0))

    def select_examples(self, input_variables: Dict[str, str]) -> List[dict]:
        """Examples ranked by |y - requested|, incumbent first."""
        if not self.examples:
            return []
        y = self._label_value(input_variables["y"])
        ys = [self._label_value(ex["y"]) for ex in self.examples]
        # NB: no in-place sort - that would reorder the stored example list
        order = sorted(range(len(ys)), key=lambda i: abs(y - ys[i]))
        if self.pin_incumbent:
            best = max(range(len(ys)), key=lambda i: ys[i])
            order = [best] + [i for i in order if i != best]
        return [self.examples[i] for i in order[: self.k]]

    def add_example(self, example: Dict[str, str]) -> str:
        self.examples.append(example)

    @classmethod
    def from_examples(
        cls,
        examples: List[Dict],
        embeddings: Embeddings,
        vectorstore_cls: type[VectorStore],
        k: int = 4,
        input_keys: Union[List[str], None] = None,
        *,
        example_keys: Union[List[str], None] = None,
        vectorstore_kwargs: Union[Dict, None] = None,
        **vectorstore_cls_kwargs: Any,
    ):
        new_class = super().from_examples(
            examples,
            embeddings,
            vectorstore_cls,
            k,
            input_keys,
            example_keys=example_keys,
            vectorstore_kwargs=vectorstore_kwargs,
            **vectorstore_cls_kwargs,
        )
        new_class.examples = examples
        return new_class

    def __str__(self) -> str:
        return (
            f"LabelSimilarityExampleSelector(examples={len(self.examples)}, k={self.k})"
        )

    def __repr__(self) -> str:
        return self.__str__()


class IncumbentPinnedExampleSelector(SemanticSimilarityExampleSelector):
    """Semantic-similarity selection with the best-labelled example pinned.

    The inverse step is asked to beat the incumbent, so the incumbent is always
    the first example block; the remaining k-1 slots are filled by the ordinary
    embedding ranking. `examples` mirrors the vector store so the incumbent can
    be identified without querying it.
    """

    examples: List[Dict] = Field(default_factory=list)

    def add_example(self, example: Dict[str, str]) -> str:
        # keep BOTH the mirror list and the vector store in sync; the parent
        # class is what the similarity ranking actually reads from
        self.examples.append(example)
        return super().add_example(example)

    def select_examples(self, input_variables: Dict[str, str]) -> List[dict]:
        picked = super().select_examples(input_variables)
        if not self.examples:
            return picked
        best = max(self.examples, key=lambda ex: LabelSimilarityExampleSelector._label_value(ex["y"]))
        # drop the incumbent if the ranking already returned it, then re-add in
        # front, so it occupies slot 1 exactly once
        rest = [ex for ex in picked if ex.get("x") != best.get("x")]
        return [best] + rest[: max(self.k - 1, 0)]

    @classmethod
    def from_examples(
        cls,
        examples: List[Dict],
        embeddings: Embeddings,
        vectorstore_cls: type[VectorStore],
        k: int = 4,
        input_keys: Union[List[str], None] = None,
        *,
        example_keys: Union[List[str], None] = None,
        vectorstore_kwargs: Union[Dict, None] = None,
        **vectorstore_cls_kwargs: Any,
    ):
        new_class = super().from_examples(
            examples,
            embeddings,
            vectorstore_cls,
            k,
            input_keys,
            example_keys=example_keys,
            vectorstore_kwargs=vectorstore_kwargs,
            **vectorstore_cls_kwargs,
        )
        new_class.examples = list(examples)
        return new_class

    def __str__(self) -> str:
        return (
            f"IncumbentPinnedExampleSelector(examples={len(self.examples)}, k={self.k})"
        )

    def __repr__(self) -> str:
        return self.__str__()


class AskTellFewShot:
    def __init__(
        self,
        prompt_template: PromptTemplate = None,
        suffix: Optional[str] = None,
        prefix: Optional[str] = None,
        model: str = "gpt-3.5-turbo",
        temperature: Optional[float] = None,
        x_formatter: Callable[[str], str] = lambda x: x,
        y_formatter: Callable[[float], str] = lambda y: f"{y:0.2f}",
        y_name: str = "output",
        x_name: str = "input",
        selector_k: Optional[int] = None,
        k: int = 5,
        use_quantiles: bool = False,
        n_quantiles: int = 100,
        verbose: bool = False,
        cos_sim: bool = True,
        use_logprobs: bool = False,
    ) -> None:
        self._selector_k = selector_k
        self._ready = False
        self._ys = []
        self.format_x = x_formatter
        self.format_y = y_formatter
        self._y_name = y_name
        self._x_name = x_name
        self._prompt_template = prompt_template
        self._prefix = prefix
        self._suffix = suffix
        self._model = model
        self._example_count = 0
        self._temperature = temperature
        self._k = k
        self.use_quantiles = use_quantiles
        self.n_quantiles = n_quantiles
        self._calibration_factor = None
        self._verbose = verbose
        self.tokens_used = 0
        self.cos_sim = cos_sim
        self.use_logprobs = use_logprobs

    def _setup_llm(self, model: str, temperature: Optional[float] = None):
        raise NotImplementedError

    def _setup_inv_llm(self, model: str, temperature: Optional[float] = None):
        raise NotImplementedError

    def _setup_prompt(
        self,
        example: Dict,
        prompt_template: Optional[PromptTemplate] = None,
        suffix: Optional[str] = None,
        prefix: Optional[str] = None,
    ) -> FewShotPromptTemplate:
        raise NotImplementedError

    def _setup_inverse_prompt(self, example: Dict):
        raise NotImplementedError

    def _tell(self, x: str, y: float, alt_ys: Optional[List[float]] = None) -> Dict:
        raise NotImplementedError

    def _predict(self, queries: List[str]) -> List[DiscreteDist]:
        raise NotImplementedError

    def _inv_predict(self, queries: List[str]) -> List[DiscreteDist]:
        raise NotImplementedError

    def _ask(
        self, possible_x: List[str], best: float, aq_fxn: Callable, k: int
    ) -> Tuple[List[str], List[float], List[float]]:
        raise NotImplementedError

    def set_calibration_factor(self, calibration_factor):
        self._calibration_factor = calibration_factor

    # ── inverse-design target ──────────────────────────────────────────────
    # Defaults suit a bounded percentage objective (0-100 wt%). INV_TARGET_
    # CEILING = None reverts to the original unbounded extrapolation.
    INV_TARGET_FRACTION = 0.5    # share of the remaining headroom to request
    INV_TARGET_MIN_STEP = 2.0    # smallest absolute step above the incumbent
    INV_TARGET_CEILING = 100.0   # objective ceiling, or None for unbounded

    # Example selector for the INVERSE prompt: "label" (|y - requested|, with the
    # incumbent pinned), "cosine", or "mmr". Text similarity is a poor fit here:
    # the inverse query is the requested y with no procedure in it, so a ~50-char
    # query gets matched against ~550-char procedure-laden examples.
    # "pinned" = embedding ranking with the incumbent guaranteed in slot 1
    # "label"   = ranked by |y - requested| instead of by embedding
    # "cosine" / "mmr" = upstream behaviour, incumbent not guaranteed
    INV_SELECTOR = "label"
    # Candidates the pool's MMR re-ranks over. None = the whole pool.
    # 100 = cosine narrows to the 100 nearest first, making MMR's diversity local.
    INV_FETCH_K = None

    # sd assigned when every sampled completion agrees (see predict()). 2.0 wt%
    # is the ~2x Rietveld detection limit used as the esd for a non-detection
    # elsewhere in this project, i.e. the noise that remains even when the model
    # is certain. None restores the legacy np.std(self._ys) fallback.
    CONFIDENT_SD = 2.0

    def _inv_target(self, best: float) -> float:
        """Value to condition the inverse model on, given the incumbent."""
        ceiling = self.INV_TARGET_CEILING
        if ceiling is None:
            return best + (np.abs(best) * np.random.normal(1.2, 0.05))
        return min(
            max(best + self.INV_TARGET_FRACTION * (ceiling - best),
                best + self.INV_TARGET_MIN_STEP),
            ceiling,
        )

    def inv_predict(self, y: float, system_message: Optional[str] = "") -> str:
        """A rough inverse model"""
        if not self._ready:
            raise ValueError(
                "Must tell at least one example before inverse predicting."
            )

        query = self.inv_prompt.format(
            y=self.format_y(y), y_name=self._y_name, x_name=self._x_name
        )
        x, tokens = self._inv_predict(query, system_message=system_message)

        return x[0]

    def predict(
        self, x: str, system_message: Optional[str] = ""
    ) -> Union[Tuple[float, float], List[Tuple[float, float]]]:
        if not isinstance(x, list):
            x = [x]
        if not self._ready:
            self.prompt = self._setup_prompt(
                None, self._prompt_template, self._suffix, self._prefix
            )
            self.inv_prompt = self._setup_inverse_prompt(None)
            self.llm = self._setup_llm(self._model)
            self._ready = True

        if self._selector_k is not None:
            self.prompt.example_selector.k = min(self._example_count, self._selector_k)

        queries = [
            self.prompt.format(
                x=self.format_x(x_i),
                y_name=self._y_name,
            )
            for x_i in x
        ]
        results, tokens = self._predict(queries, system_message=system_message)
        self.tokens_used += tokens

        for i, result in enumerate(results):
            # A GaussDist here means every sampled completion parsed to the SAME
            # number, i.e. the model was maximally confident. The legacy fallback
            # filled its missing sd with np.std(self._ys) - the spread of the
            # training labels - which is (a) not an uncertainty about this
            # candidate, (b) identical for every candidate, so EI's sd*phi(z)
            # term ranks nothing and the acquisition collapses to pure
            # exploitation, and (c) the LARGEST sd in the problem, handed to the
            # prediction the model was surest about. CONFIDENT_SD replaces it
            # with an irreducible-noise scale. Set CONFIDENT_SD = None to restore
            # the legacy behaviour.
            if len(self._ys) > 1:
                ystd = np.std(self._ys)
            elif len(self._ys) == 1:
                ystd = self._ys[0]
            else:
                ystd = 10
            if isinstance(result, GaussDist):
                results[i].set_std(
                    ystd if self.CONFIDENT_SD is None else self.CONFIDENT_SD
                )

        if self._calibration_factor:
            for i, result in enumerate(results):
                if isinstance(result, GaussDist):
                    results[i].set_std(result.std() * self._calibration_factor)
                elif isinstance(result, DiscreteDist):
                    results[i] = GaussDist(
                        results[i].mean(),
                        results[i].std() * self._calibration_factor,
                    )

        if len(x) == 1:
            return results[0]
        return results

    def tell(self, x: str, y: float, alt_ys: Optional[List[float]] = None) -> None:
        """Tell the optimizer about a new example."""
        example_dict, inv_example = self._tell(x, y, alt_ys)
        if not self._ready:
            self.prompt = self._setup_prompt(
                example_dict, self._prompt_template, self._suffix, self._prefix
            )
            self.inv_prompt = self._setup_inverse_prompt(inv_example)
            self.llm = self._setup_llm(self._model, self._temperature)
            self.inv_llm = self._setup_inv_llm(self._model, self._temperature)
            self._ready = True
        else:
            if self._selector_k is not None:
                self.prompt.example_selector.add_example(example_dict)
                self.inv_prompt.example_selector.add_example(inv_example)
            else:
                self.prompt.examples.append(example_dict)
                self.inv_prompt.examples.append(inv_example)
        self._example_count += 1

    def ask(
        self,
        possible_x: Union[Pool, List[str]],
        aq_fxn: str = "upper_confidence_bound",
        k: int = 1,
        inv_filter: int = 16,
        aug_random_filter: int = 0,
        lambda_mult: float = 0.5,
        _lambda: float = 0.5,
        system_message: Optional[str] = "",
        inv_system_message: Optional[str] = "",
    ) -> Tuple[List[str], List[float], List[float]]:
        if type(possible_x) == type([]):
            possible_x = Pool(possible_x, self.format_x)

        if self._example_count < 2:
            init_pnt = possible_x.sample(k)
            return (
                init_pnt,
                [0] * k,
                [0] * k,
            )

        if aq_fxn == "probability_of_improvement":
            aq_fxn = probability_of_improvement
        elif aq_fxn == "expected_improvement":
            aq_fxn = expected_improvement
        elif aq_fxn == "log_expected_improvement":
            aq_fxn = log_expected_improvement
        elif aq_fxn == "upper_confidence_bound":
            aq_fxn = partial(upper_confidence_bound, _lambda=_lambda)
        elif aq_fxn == "greedy":
            aq_fxn = greedy
        elif aq_fxn == "random":
            return (
                possible_x.sample(k),
                [0] * k,
                [0] * k,
            )
        else:
            raise ValueError(f"Unknown acquisition function: {aq_fxn}")

        if len(self._ys) == 0:
            best = 0
        else:
            best = np.max(self._ys)

        if inv_filter + aug_random_filter < len(possible_x):
            possible_x_l = []
            if inv_filter:
                # ── old, unbounded target ───────────────────────────────
                # Asked for best + |best| * N(1.2, 0.05), i.e. roughly 2.2x the
                # incumbent. On a bounded objective that is unreachable: at
                # best = 90.8 wt% it requests ~200 wt%, so the inverse model is
                # conditioned on a value outside the range it is predicting.
                # approx_x = self.inv_predict(
                #     best + (np.abs(best) * np.random.normal(1.2, 0.05)),
                #     system_message=inv_system_message,
                # )
                # ── bounded target ──────────────────────────────────────────
                # Ask for a fraction of the remaining headroom to the objective
                # ceiling, floored at a minimum absolute step above the
                # incumbent so the request stays measurably different, and
                # capped at the ceiling. Tune per problem via the class
                # attributes; set INV_TARGET_CEILING to None to restore the
                # unbounded behaviour above.
                approx_x = self.inv_predict(
                    self._inv_target(best),
                    system_message=inv_system_message,
                )
                possible_x_l.extend(
                    possible_x.approx_sample(
                        approx_x,
                        inv_filter,
                        fetch_k=(len(possible_x) if self.INV_FETCH_K is None
                                 else self.INV_FETCH_K),
                        lambda_mult=lambda_mult,
                    )
                )

            if aug_random_filter:
                possible_x_l.extend(possible_x.sample(aug_random_filter))
        else:
            possible_x_l = list(possible_x)

        results = self._ask(
            possible_x_l, best, aq_fxn, k, system_message=system_message
        )
        if len(results[0]) == 0 and len(possible_x_l) != 0:
            return (
                possible_x.sample(k),
                [0] * k,
                [0] * k,
                [0] * k,
            )
        return results


class AskTellFewShotTopk(AskTellFewShot):
    def _setup_llm(self, model: str, temperature: Optional[float] = None):
        return get_llm(
            n=self._k,
            best_of=self._k,
            temperature=0.1 if temperature is None else temperature,
            model_name=model,
            top_p=0.5,
            max_tokens=256,
            use_logprobs=self.use_logprobs,
        )

    def _setup_inv_llm(self, model: str, temperature: Optional[float] = None):
        return get_llm(
            model_name=model,
            max_tokens=576,
            temperature=0.05 if temperature is None else temperature,
        )

    def _setup_prompt(
        self,
        example: Dict,
        prompt_template: Optional[PromptTemplate] = None,
        suffix: Optional[str] = None,
        prefix: Optional[str] = None,
    ) -> FewShotPromptTemplate:
        if prefix is None:
            prefix = (
                "The following are correctly answered questions. "
                "Each answer is numeric and ends with ###\n"
            )
        if prompt_template is None:
            prompt_template = PromptTemplate(
                input_variables=["x", "y", "y_name"],
                template="Q: Given {x}, what is {y_name}?\nA: {y}###\n\n",
            )
            if suffix is not None:
                raise ValueError(
                    "Cannot provide suffix if using default prompt template."
                )
            suffix = "Q: Given {x}. What is {y_name}?\nA: "
        elif suffix is None:
            raise ValueError("Must provide suffix if using custom prompt template.")

        if example is not None:
            prompt_template.format(**example)
            examples = [example]
        else:
            examples = []

        example_selector = None
        if self._selector_k is not None:
            if len(examples) == 0:
                raise ValueError("Cannot do zero-shot with selector")
            sim_selector = (
                SemanticSimilarityExampleSelector
                if self.cos_sim
                else MaxMarginalRelevanceExampleSelector
            )
            example_selector = sim_selector.from_examples(
                [example],
                OpenAIEmbeddings(),
                FAISS,
                k=self._selector_k,
            )
        return FewShotPromptTemplate(
            examples=examples if example_selector is None else None,
            example_prompt=prompt_template,
            example_selector=example_selector,
            suffix=suffix,
            prefix=prefix,
            input_variables=["x", "y_name"],
        )

    def _setup_inverse_prompt(self, example: Dict):
        # Inverse prompt: x is the procedure, y is its label.
        prompt_template = PromptTemplate(
            input_variables=["x", "y", "y_name", "x_name"],
            template="If {y_name} is {y}, then {x_name} is @@@\n{x}###",
        )
        if example is not None:
            prompt_template.format(**example)
            examples = [example]
        else:
            examples = []

        example_selector = None
        if self._selector_k is not None:
            if len(examples) == 0:
                raise ValueError("Cannot do zero-shot with selector")
            sim_selector = {
                "pinned": IncumbentPinnedExampleSelector,
                "label": LabelSimilarityExampleSelector,
                "cosine": SemanticSimilarityExampleSelector,
                "mmr": MaxMarginalRelevanceExampleSelector,
            }[self.INV_SELECTOR]
            example_selector = sim_selector.from_examples(
                [example],
                OpenAIEmbeddings(),
                FAISS,
                k=self._selector_k,
            )
        return FewShotPromptTemplate(
            examples=examples if example_selector is None else None,
            example_prompt=prompt_template,
            example_selector=example_selector,
            suffix="If {y_name} is {y}, then {x_name} is @@@",
            input_variables=["y", "y_name", "x_name"],
        )

    def _tell(self, x, y: float, alt_ys: Optional[List[float]] = None) -> Dict:
        """Tell the optimizer about a new example.

        x can be either:
          - a plain string (original behaviour)
          - a dict with keys: 'procedure', 'Mo_wf', 'Mo_sigma',
            'Mo2C_wf', 'Mo2C_sigma', 'MoC_wf', 'MoC_sigma',
            'MoO2_wf', 'MoO2_sigma'

        y is always a scalar float — the MoC cubic weight fraction.

        Forward prompt (regression): sees full phase context via format_x,
            predicts scalar MoC wf.
        Inverse prompt (design):     y shows full phase label with all sigmas,
            x is the procedure string only.
        """
        if self.use_quantiles:
            self.qt = QuantileTransformer(
                values=self._ys + [y], n_quantiles=self.n_quantiles
            )
            y = self.qt.to_quantiles(y)

        if alt_ys is not None:
            raise ValueError("Alt ys not supported for topk.")

        # ── Forward example: full phase context in x, scalar y ───────────
        example_dict = dict(
            x=self.format_x(x),   # x_formatter handles dict or str
            y=self.format_y(y),
            y_name=self._y_name,
        )
        self._ys.append(y)

        # ── Inverse example: full phase label in y, procedure only in x ──
        if isinstance(x, dict):
            # Build rich y label showing all phases + sigmas
            inv_y = (
                f"MoC weight fraction: {x['MoC_wf']:.1f}%, "
                f"sigma: {x['MoC_sigma']:.3f}%. "
                f"Mo2C weight fraction: {x['Mo2C_wf']:.1f}%, "
                f"sigma: {x['Mo2C_sigma']:.3f}%. "
                f"Mo weight fraction: {x['Mo_wf']:.1f}%, "
                f"sigma: {x['Mo_sigma']:.3f}%. "
                f"MoO2 weight fraction: {x['MoO2_wf']:.1f}%, "
                f"sigma: {x['MoO2_sigma']:.3f}%."
            )
            inv_x = x['procedure']
        else:
            # Plain string fallback — original behaviour
            inv_y = self.format_y(y)
            inv_x = self.format_x(x)

        inv_dict = dict(
            x=inv_x,
            y=inv_y,
            y_name=self._y_name,
            x_name=self._x_name,
        )
        return example_dict, inv_dict

    def _predict(self, queries: List[str], system_message: str) -> List[DiscreteDist]:
        if not system_message:
            warnings.warn(
                "No system message provided for prediction. Using default. \n"
                "Not clearly specifying the task for the LLM usually decreases "
                "its performance considerably."
            )
        results, tokens = self.llm.predict(queries, system_message=system_message)
        return results, tokens

    def _inv_predict(
        self, queries: List[str], system_message: str
    ) -> List[DiscreteDist]:
        if not system_message:
            warnings.warn(
                "No system message provided for inverse prediction. Using default. \n"
                "Not clearly specifying the task for the LLM usually decreases "
                "its performance considerably."
            )
        x, tokens = self.inv_llm.predict(
            queries, inv_pred=True, system_message=system_message
        )
        return x, tokens

    def _ask(
        self,
        possible_x: List[str],
        best: float,
        aq_fxn: Callable,
        k: int,
        system_message: str,
    ) -> Tuple[List[str], List[float], List[float]]:
        results = self.predict(possible_x, system_message=system_message)
        if type(results) != type([]):
            results = [results]
        results = [r for r in results if len(r) > 0]
        aq_vals = [aq_fxn(r, best) for r in results]
        selected = np.argsort(aq_vals)[::-1][:k]
        means = [r.mean() for r in results]
        std = [r.std() for r in results]
        return (
            [possible_x[i] for i in selected],
            [aq_vals[i] for i in selected],
            [means[i] for i in selected],
            [std[i] for i in selected],
        )


# from typing import Dict, List, Any, Union
# from pydantic import Field
# from langchain_core.embeddings import Embeddings
# from langchain_core.vectorstores import VectorStore
# import numpy as np
# from functools import partial
# from typing import *
# from .llm_model import (
#     get_llm,
#     DiscreteDist,
#     GaussDist,
# )
# from .aqfxns import (
#     probability_of_improvement,
#     expected_improvement,
#     log_expected_improvement,
#     upper_confidence_bound,
#     greedy,
# )
# from .pool import Pool
# from langchain.prompts.few_shot import FewShotPromptTemplate
# from langchain.prompts.prompt import PromptTemplate
# from langchain_community.vectorstores import FAISS, Chroma
# from langchain_openai import OpenAIEmbeddings
# from langchain.prompts.example_selector import (
#     MaxMarginalRelevanceExampleSelector,
#     SemanticSimilarityExampleSelector,
# )

# import warnings


# class QuantileTransformer:
#     def __init__(self, values, n_quantiles):
#         self.n_quantiles = n_quantiles
#         self.quantiles = np.linspace(0, 1, n_quantiles + 1)
#         self.values_quantiles = np.quantile(values, self.quantiles)

#     def to_quantiles(self, values):
#         quantile_scores = np.digitize(values, self.values_quantiles[1:-1])
#         return quantile_scores

#     def to_values(self, quantile_scores):
#         values_from_scores = np.interp(
#             quantile_scores, range(self.n_quantiles + 1), self.values_quantiles
#         )
#         return values_from_scores


# class LabelSimilarityExampleSelector(SemanticSimilarityExampleSelector):
#     examples: List[Dict] = Field(default_factory=list)

#     def select_examples(self, input_variables: Dict[str, str]) -> List[dict]:
#         # need to select examples with the most similar y from input_variables
#         y = input_variables["y"]
#         self.examples.sort(key=lambda ex: abs(float(y) - float(ex["y"])))
#         return self.examples[: self.k]

#     def add_example(self, example: Dict[str, str]) -> str:
#         self.examples.append(example)

#     @classmethod
#     def from_examples(
#         cls,
#         examples: List[Dict],
#         embeddings: Embeddings,
#         vectorstore_cls: type[VectorStore],
#         k: int = 4,
#         input_keys: Union[List[str], None] = None,
#         *,
#         example_keys: Union[List[str], None] = None,
#         vectorstore_kwargs: Union[Dict, None] = None,
#         **vectorstore_cls_kwargs: Any,
#     ):
#         new_class = super().from_examples(
#             examples,
#             embeddings,
#             vectorstore_cls,
#             k,
#             input_keys,
#             example_keys=example_keys,
#             vectorstore_kwargs=vectorstore_kwargs,
#             **vectorstore_cls_kwargs,
#         )
#         new_class.examples = examples
#         return new_class

#     def __str__(self) -> str:
#         return (
#             f"LabelSimilarityExampleSelector(examples={len(self.examples)}, k={self.k})"
#         )

#     def __repr__(self) -> str:
#         return self.__str__()


# class AskTellFewShot:
#     def __init__(
#         self,
#         prompt_template: PromptTemplate = None,
#         suffix: Optional[str] = None,
#         prefix: Optional[str] = None,
#         model: str = "gpt-3.5-turbo",
#         temperature: Optional[float] = None,
#         x_formatter: Callable[[str], str] = lambda x: x,
#         y_formatter: Callable[[float], str] = lambda y: f"{y:0.2f}",
#         y_name: str = "output",
#         x_name: str = "input",
#         selector_k: Optional[int] = None,
#         k: int = 5,
#         use_quantiles: bool = False,
#         n_quantiles: int = 100,
#         verbose: bool = False,
#         cos_sim: bool = True,
#         use_logprobs: bool = False,
#     ) -> None:
#         """Initialize Ask-Tell optimizer.

#         You can pass formatters that will make your data more compatible with the model. Note that
#         y as output form the model must be a float(can be parsed with ``float(y_str)``)

#         Args:
#             prompt_template: Prompt template that should take x and y (for few shot templates)
#             suffix: Matching suffix for first part of prompt template - for actual completion.
#             prefix: Prefix to add before all examples (e.g., some context for the model).
#             model: OpenAI base model to use for training and inference.
#             temperature: Temperature to use for inference. If None, will use model default.
#             x_formatter: Function to format x for prompting.
#             y_formatter: Function to format y for prompting.
#             y_name: Name of y variable in prompt template (e.g., density, value of function, etc.)
#             x_name: Name of x variable in prompt template (e.g., input, x, etc.). Only appears in inverse prompt
#             selector_k: What k to use when switching to selection mode. If None, will use all examples
#             k: Number of examples to use for each prediction.
#             verbose: Whether to print out debug information.
#         """
#         self._selector_k = selector_k
#         self._ready = False
#         self._ys = []
#         self.format_x = x_formatter
#         self.format_y = y_formatter
#         self._y_name = y_name
#         self._x_name = x_name
#         self._prompt_template = prompt_template
#         self._prefix = prefix
#         self._suffix = suffix
#         self._model = model
#         self._example_count = 0
#         self._temperature = temperature
#         self._k = k
#         self.use_quantiles = use_quantiles
#         self.n_quantiles = n_quantiles
#         self._calibration_factor = None
#         self._verbose = verbose
#         self.tokens_used = 0
#         self.cos_sim = cos_sim
#         self.use_logprobs = use_logprobs

#     def _setup_llm(self, model: str, temperature: Optional[float] = None):
#         raise NotImplementedError

#     def _setup_inv_llm(self, model: str, temperature: Optional[float] = None):
#         raise NotImplementedError

#     def _setup_prompt(
#         self,
#         example: Dict,
#         prompt_template: Optional[PromptTemplate] = None,
#         suffix: Optional[str] = None,
#         prefix: Optional[str] = None,
#     ) -> FewShotPromptTemplate:
#         raise NotImplementedError

#     def _setup_inverse_prompt(self, example: Dict):
#         raise NotImplementedError

#     def _tell(self, x: str, y: float, alt_ys: Optional[List[float]] = None) -> Dict:
#         raise NotImplementedError

#     def _predict(self, queries: List[str]) -> List[DiscreteDist]:
#         raise NotImplementedError

#     def _inv_predict(self, queries: List[str]) -> List[DiscreteDist]:
#         raise NotImplementedError

#     def _ask(
#         self, possible_x: List[str], best: float, aq_fxn: Callable, k: int
#     ) -> Tuple[List[str], List[float], List[float]]:
#         raise NotImplementedError

#     def _tell(self, x: str, y: float, alt_ys: Optional[List[float]] = None) -> Dict:
#         raise NotImplementedError

#     def set_calibration_factor(self, calibration_factor):
#         self._calibration_factor = calibration_factor

#     def inv_predict(self, y: float, system_message: Optional[str] = "") -> str:
#         """A rough inverse model"""
#         if not self._ready:
#             raise ValueError(
#                 "Must tell at least one example before inverse predicting."
#             )

#         query = self.inv_prompt.format(
#             y=self.format_y(y), y_name=self._y_name, x_name=self._x_name
#         )
#         x, tokens = self._inv_predict(query, system_message=system_message)

#         return x[0]

#     def predict(
#         self, x: str, system_message: Optional[str] = ""
#     ) -> Union[Tuple[float, float], List[Tuple[float, float]]]:
#         """Predict the probability distribution and values for a given x.

#         Args:
#             x: The x value(s) to predict.
#         Returns:
#             The probability distribution and values for the given x.
#         """
#         if not isinstance(x, list):
#             x = [x]
#         if not self._ready:
#             # special zero-shot
#             self.prompt = self._setup_prompt(
#                 None, self._prompt_template, self._suffix, self._prefix
#             )
#             self.inv_prompt = self._setup_inverse_prompt(None)
#             self.llm = self._setup_llm(self._model)
#             self._ready = True

#         if self._selector_k is not None:
#             self.prompt.example_selector.k = min(self._example_count, self._selector_k)

#         queries = [
#             self.prompt.format(
#                 x=self.format_x(x_i),
#                 y_name=self._y_name,
#             )
#             for x_i in x
#         ]
#         results, tokens = self._predict(queries, system_message=system_message)
#         self.tokens_used += tokens

#         # need to replace any GaussDist with pop std
#         for i, result in enumerate(results):
#             if len(self._ys) > 1:
#                 ystd = np.std(self._ys)
#             elif len(self._ys) == 1:
#                 ystd = self._ys[0]
#             else:
#                 ystd = 10
#             if isinstance(result, GaussDist):
#                 results[i].set_std(ystd)

#         if self._calibration_factor:
#             for i, result in enumerate(results):
#                 if isinstance(result, GaussDist):
#                     results[i].set_std(result.std() * self._calibration_factor)
#                 elif isinstance(result, DiscreteDist):
#                     results[i] = GaussDist(
#                         results[i].mean(),
#                         results[i].std() * self._calibration_factor,
#                     )

#         # compute mean and standard deviation
#         if len(x) == 1:
#             return results[0]
#         return results

#     def tell(self, x: str, y: float, alt_ys: Optional[List[float]] = None) -> None:
#         """Tell the optimizer about a new example."""
#         example_dict, inv_example = self._tell(x, y, alt_ys)
#         # we want to have example
#         # to initialize prompts, so send it
#         if not self._ready:
#             self.prompt = self._setup_prompt(
#                 example_dict, self._prompt_template, self._suffix, self._prefix
#             )
#             self.inv_prompt = self._setup_inverse_prompt(inv_example)
#             self.llm = self._setup_llm(self._model, self._temperature)
#             self.inv_llm = self._setup_inv_llm(self._model, self._temperature)
#             self._ready = True
#         else:
#             # in else, so we don't add twice
#             if self._selector_k is not None:
#                 self.prompt.example_selector.add_example(example_dict)
#                 self.inv_prompt.example_selector.add_example(inv_example)
#             else:
#                 self.prompt.examples.append(example_dict)
#                 self.inv_prompt.examples.append(inv_example)
#         self._example_count += 1

#     def ask(
#         self,
#         possible_x: Union[Pool, List[str]],
#         aq_fxn: str = "upper_confidence_bound",
#         k: int = 1,
#         inv_filter: int = 16,
#         aug_random_filter: int = 0,
#         lambda_mult: float = 0.5,
#         _lambda: float = 0.5,
#         system_message: Optional[str] = "",
#         inv_system_message: Optional[str] = "",
#     ) -> Tuple[List[str], List[float], List[float]]:
#         """Ask the optimizer for the next x to try.

#             Args:
#             possible_x: List of possible x values to choose from.
#             aq_fxn: Acquisition function to use.
#             k: Number of x values to return.
#             inv_filter: Reduce pool size to this number with inverse model. If 0, not used
#             aug_random_filter: Add this man y random examples to the pool to increase diversity after reducing pool with inverse model
#             _lambda: Lambda value to use for UCB
#             lambda_mult: control MMR diversity ,0-1 lower = more diverse
#         Return:
#             The selected x values, their acquisition function values, and the predicted y modes.
#             Sorted by acquisition function value (descending)
#         """
#         if type(possible_x) == type([]):
#             possible_x = Pool(possible_x, self.format_x)

#         # if we have less than 2 examples, just return random
#         if self._example_count < 2:
#             init_pnt = possible_x.sample(k)
#             return (
#                 init_pnt,
#                 [0] * k,
#                 [0] * k,
#             )

#         if aq_fxn == "probability_of_improvement":
#             aq_fxn = probability_of_improvement
#         elif aq_fxn == "expected_improvement":
#             aq_fxn = expected_improvement
#         elif aq_fxn == "log_expected_improvement":
#             aq_fxn = log_expected_improvement
#         elif aq_fxn == "upper_confidence_bound":
#             aq_fxn = partial(upper_confidence_bound, _lambda=_lambda)
#         elif aq_fxn == "greedy":
#             aq_fxn = greedy
#         elif aq_fxn == "random":
#             return (
#                 possible_x.sample(k),
#                 [0] * k,
#                 [0] * k,
#             )
#         else:
#             raise ValueError(f"Unknown acquisition function: {aq_fxn}")

#         if len(self._ys) == 0:
#             best = 0
#         else:
#             best = np.max(self._ys)

#         if inv_filter + aug_random_filter < len(possible_x):
#             possible_x_l = []
#             if inv_filter:
#                 approx_x = self.inv_predict(
#                     best+(np.abs(best) * np.random.normal(1.2, 0.05)),
#                     system_message=inv_system_message,
#                 )
#                 possible_x_l.extend(
#                     possible_x.approx_sample(
#                         approx_x, inv_filter, lambda_mult=lambda_mult
#                     )
#                 )

#             if aug_random_filter:
#                 possible_x_l.extend(possible_x.sample(aug_random_filter))
#         else:
#             possible_x_l = list(possible_x)

#         results = self._ask(
#             possible_x_l, best, aq_fxn, k, system_message=system_message
#         )
#         if len(results[0]) == 0 and len(possible_x_l) != 0:
#             # if we have nothing, just return random one
#             return (
#                 possible_x.sample(k),
#                 [0] * k,
#                 [0] * k,
#                 [0] * k,
            
#             )
#         return results


# class AskTellFewShotTopk(AskTellFewShot):
#     def _setup_llm(self, model: str, temperature: Optional[float] = None):
#         # nucleus sampling seems to get more diversity
#         return get_llm(
#             n=self._k,
#             best_of=self._k,
#             temperature=0.1 if temperature is None else temperature,
#             model_name=model,
#             top_p=0.5,
#             # stop=["\n", "###", "#", "##"],
#             # logit_bias={
#             #     "198": -100,  # new line,
#             #     "628": -100,  # double new line,
#             #     "50256": -100,  # endoftext
#             # },
#             max_tokens=256,
#             use_logprobs=self.use_logprobs,
#         )

#     def _setup_inv_llm(self, model: str, temperature: Optional[float] = None):
#         return get_llm(
#             model_name=model,
#             # stop=[
#             #     self.prompt.suffix.split()[0],
#             #     self.inv_prompt.suffix.split()[0],
#             #     "\n",
#             # ],
#             max_tokens=576,
#             temperature=0.05 if temperature is None else temperature,
#         )

#     def _setup_prompt(
#         self,
#         example: Dict,
#         prompt_template: Optional[PromptTemplate] = None,
#         suffix: Optional[str] = None,
#         prefix: Optional[str] = None,
#     ) -> FewShotPromptTemplate:
#         if prefix is None:
#             prefix = (
#                 "The following are correctly answered questions. "
#                 "Each answer is numeric and ends with ###\n"
#             )
#         if prompt_template is None:
#             prompt_template = PromptTemplate(
#                 input_variables=["x", "y", "y_name"],
#                 template="Q: Given {x}, what is {y_name}?\nA: {y}###\n\n",
#             )
#             if suffix is not None:
#                 raise ValueError(
#                     "Cannot provide suffix if using default prompt template."
#                 )
#             suffix = "Q: Given {x}. What is {y_name}?\nA: "
#         elif suffix is None:
#             raise ValueError("Must provide suffix if using custom prompt template.")
#         # test out prompt
#         if example is not None:
#             prompt_template.format(**example)
#             examples = [example]
#         # TODO: make fake example text
#         else:
#             examples = []
#         example_selector = None
#         if self._selector_k is not None:
#             if len(examples) == 0:
#                 raise ValueError("Cannot do zero-shot with selector")
#             sim_selector = (
#                 SemanticSimilarityExampleSelector
#                 if self.cos_sim
#                 else MaxMarginalRelevanceExampleSelector
#             )
#             example_selector = sim_selector.from_examples(
#                 [example],
#                 OpenAIEmbeddings(),
#                 FAISS,
#                 k=self._selector_k,
#             )
#         return FewShotPromptTemplate(
#             examples=examples if example_selector is None else None,
#             example_prompt=prompt_template,
#             example_selector=example_selector,
#             suffix=suffix,
#             prefix=prefix,
#             input_variables=["x", "y_name"],
#         )

#     def _setup_inverse_prompt(self, example: Dict):
#         prompt_template = PromptTemplate(
#             input_variables=["x", "y", "y_name", "x_name"],
#             template="If {y_name} is {y}, then {x_name} is @@@\n{x}###",
#         )
#         if example is not None:
#             prompt_template.format(**example)
#             examples = [example]
#         else:
#             examples = []
#         example_selector = None
#         if self._selector_k is not None:
#             if len(examples) == 0:
#                 raise ValueError("Cannot do zero-shot with selector")

#             sim_selector = (
#                 SemanticSimilarityExampleSelector
#                 if self.cos_sim
#                 else MaxMarginalRelevanceExampleSelector
#             )  # LabelSimilarityExampleSelector
#             example_selector = sim_selector.from_examples(
#                 [example],
#                 OpenAIEmbeddings(),
#                 FAISS,
#                 k=self._selector_k,
#             )
#         return FewShotPromptTemplate(
#             examples=examples if example_selector is None else None,
#             example_prompt=prompt_template,
#             example_selector=example_selector,
#             suffix="If {y_name} is {y}, then {x_name} is @@@",
#             input_variables=["y", "y_name", "x_name"],
#         )

#     def _predict(self, queries: List[str], system_message: str) -> List[DiscreteDist]:
#         if not system_message:
#             warnings.warn(
#                 "No system message provided for prediction. Using default. \nNot clearly specifying the task for the LLM usually decreases its performance considerably."
#             )

#         results, tokens = self.llm.predict(queries, system_message=system_message)
#         return results, tokens

#     def _inv_predict(
#         self, queries: List[str], system_message: str
#     ) -> List[DiscreteDist]:
#         if not system_message:
#             warnings.warn(
#                 "No system message provided for inverse prediction. Using default. \nNot clearly specifying the task for the LLM usually decreases its performance considerably."
#             )

#         x, tokens = self.inv_llm.predict(
#             queries, inv_pred=True, system_message=system_message
#         )

#         return x, tokens

#     def _tell(self, x: str, y: float, alt_ys: Optional[List[float]] = None) -> Dict:
#         """Tell the optimizer about a new example."""

#         if self.use_quantiles:
#             self.qt = QuantileTransformer(
#                 values=self._ys + [y], n_quantiles=self.n_quantiles
#             )
#             y = self.qt.to_quantiles(y)

#         if alt_ys is not None:
#             raise ValueError("Alt ys not supported for topk.")
#         example_dict = dict(
#             x=self.format_x(x),
#             y=self.format_y(y),
#             y_name=self._y_name,
#         )
#         self._ys.append(y)
#         inv_dict = dict(
#             x=self.format_x(x),
#             y=self.format_y(y),
#             y_name=self._y_name,
#             x_name=self._x_name,
#         )
#         return example_dict, inv_dict

#     def _ask(
#         self,
#         possible_x: List[str],
#         best: float,
#         aq_fxn: Callable,
#         k: int,
#         system_message: str,
#     ) -> Tuple[List[str], List[float], List[float]]:
#         results = self.predict(possible_x, system_message=system_message)
#         # drop empties
#         if type(results) != type([]):
#             results = [results]
#         results = [r for r in results if len(r) > 0]
#         aq_vals = [aq_fxn(r, best) for r in results]
#         selected = np.argsort(aq_vals)[::-1][:k]
#         means = [r.mean() for r in results]
#         std = [r.std() for r in results]
#         return (
#             [possible_x[i] for i in selected],
#             [aq_vals[i] for i in selected],
#             [means[i] for i in selected],
#             [std[i] for i in selected],
#         )