import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from swift.plugin import ORM, orms
from swift.utils import get_logger

logger = get_logger()

_TAG_PATTERN_CACHE: Dict[str, re.Pattern] = {}

MMOBC_FORMAT_REWARD = 0.3
MMOBC_CHAIN_LENGTH_REWARD = 0.3
MMOBC_SEMANTIC_REWARD = 0.3
MMOBC_RESULT_REWARD = 0.1


def _scale_rewards(rewards: Sequence[float], weight: float) -> List[float]:
    return [float(reward) * float(weight) for reward in rewards]

def _extract_tag_segment(text: str, tag: str, *, strip: bool = True) -> Tuple[str, Optional[Tuple[int, int]]]:
    """Return (segment, span) for the first occurrence of <tag>...</tag>."""
    if not text:
        return '', None
    pattern = _TAG_PATTERN_CACHE.get(tag)
    if pattern is None:
        pattern = re.compile(rf'<\s*{tag}\s*>(.*?)<\s*/\s*{tag}\s*>', re.IGNORECASE | re.DOTALL)
        _TAG_PATTERN_CACHE[tag] = pattern
    match = pattern.search(text)
    if not match:
        return '', None
    segment = match.group(1)
    if strip:
        segment = segment.strip()
    return segment, match.span()


def _concat_segments(text: str, tags: Sequence[str]) -> str:
    """Concatenate the contents of specific tags."""
    collected = []
    for tag in tags:
        segment, _ = _extract_tag_segment(text, tag)
        if segment:
            collected.append(segment)
    return '\n'.join(collected).strip()


def _calc_token_length(token_ids) -> Optional[int]:
    """Best-effort length extractor supporting various layouts."""
    if token_ids is None:
        return None
    if hasattr(token_ids, 'numel'):
        return int(token_ids.numel())
    if isinstance(token_ids, (tuple, list)):
        # List[List[int]] for multi-turn responses
        if token_ids and isinstance(token_ids[0], (list, tuple)):
            total = 0
            for sub_ids in token_ids:
                if sub_ids is None:
                    continue
                if hasattr(sub_ids, 'numel'):
                    total += int(sub_ids.numel())
                else:
                    total += len(sub_ids)
            return total
        return len(token_ids)
    return None


class MMOBCFormatReward(ORM):
    """r_fmt: enforce <think>/<answer>/<prediction>/<another> output layout."""

    REQUIRED_TAGS = ('think', 'answer', 'prediction', 'another')

    def __init__(self,
                 full_score: float = 1.0,
                 partial_score: float = 0.5,
                 missing_score: float = 0.0) -> None:
        self.full_score = full_score
        self.partial_score = partial_score
        self.missing_score = missing_score

    def __call__(self, completions, **kwargs) -> List[float]:
        rewards = []
        for content in completions:
            spans = []
            present = 0
            for tag in self.REQUIRED_TAGS:
                _, span = _extract_tag_segment(content, tag, strip=False)
                spans.append(span)
                if span is not None:
                    present += 1

            if present == len(self.REQUIRED_TAGS) and self._is_in_order(spans):
                rewards.append(self.full_score)
            elif present == 0:
                rewards.append(self.missing_score)
            else:
                rewards.append(self.partial_score)
        return _scale_rewards(rewards, MMOBC_FORMAT_REWARD)

    @staticmethod
    def _is_in_order(spans: Sequence[Optional[Tuple[int, int]]]) -> bool:
        last_start = -1
        for span in spans:
            if span is None:
                continue
            start, _ = span
            if start < last_start:
                return False
            last_start = start
        return True


class MMOBCChainLengthReward(ORM):
    """r_len: encourage medium-length reasoning chains."""

    def __init__(self,
                 length_min: int = 1024,
                 length_max: int = 2048,
                 sigma: float = 256.0,
                 length_avg: Optional[float] = None,
                 length_source: str = 'think',
                 use_token_length: bool = True) -> None:
        assert length_min <= length_max, 'length_min must be <= length_max.'
        self.length_min = length_min
        self.length_max = length_max
        self.length_avg = length_avg if length_avg is not None else (length_min + length_max) / 2
        self.sigma = max(float(sigma), 1e-6)
        self.length_source = length_source
        self.use_token_length = use_token_length

    def __call__(self, completions, **kwargs) -> List[float]:
        response_token_ids = kwargs.get('response_token_ids')
        rewards = []
        for idx, content in enumerate(completions):
            token_ids = None
            if response_token_ids is not None and idx < len(response_token_ids):
                token_ids = response_token_ids[idx]
            length = self._estimate_length(content, token_ids)
            if self.length_min <= length <= self.length_max:
                rewards.append(1.0)
            else:
                rewards.append(math.exp(-abs(length - self.length_avg) / self.sigma))
        return _scale_rewards(rewards, MMOBC_CHAIN_LENGTH_REWARD)

    def _estimate_length(self, content: str, token_ids) -> int:
        if self.use_token_length:
            length = _calc_token_length(token_ids)
            if length is not None:
                return length

        segment = ''
        if self.length_source:
            segment, _ = _extract_tag_segment(content, self.length_source)
        target_text = segment or content or ''
        if not target_text:
            return 0
        if not self.use_token_length:
            return len(target_text)
        tokens = target_text.split()
        return len(tokens) if tokens else len(target_text)


class MMOBCSemanticReward(ORM):
    """r_sem: weighted semantic similarity between generated and reference <think>/<answer>."""

    def __init__(self,
                 think_weight: float = 0.9,
                 answer_weight: float = 0.1,
                 reference_keys: Optional[Sequence[str]] = None) -> None:
        self.think_weight = think_weight
        self.answer_weight = answer_weight
        weight_sum = think_weight + answer_weight
        if weight_sum <= 0:
            raise ValueError('think_weight + answer_weight must be positive.')
        self.think_weight /= weight_sum
        self.answer_weight /= weight_sum
        self.reference_keys = list(reference_keys or ['solution', 'reference', 'target', 'answer'])
        try:
            import jieba

            def _tokenize(text: str) -> List[str]:
                return [tok.strip() for tok in jieba.cut(text or '') if tok.strip()]

            self._tokenize = _tokenize
        except Exception:
            logger.warning('jieba is unavailable; falling back to whitespace tokenization.')
            self._tokenize = lambda text: text.split()

    def __call__(self, completions, solution=None, **kwargs) -> List[float]:
        references = self._get_references(solution, kwargs, len(completions))
        rewards = []
        for completion, reference in zip(completions, references):
            think_pred, _ = _extract_tag_segment(completion, 'think')
            answer_pred, _ = _extract_tag_segment(completion, 'answer')
            think_ref, _ = _extract_tag_segment(reference, 'think')
            answer_ref, _ = _extract_tag_segment(reference, 'answer')

            think_sim = self._segment_similarity(think_pred or completion, think_ref or reference)
            answer_sim = self._segment_similarity(answer_pred or completion, answer_ref or reference)
            reward = self.think_weight * think_sim + self.answer_weight * answer_sim
            rewards.append(max(0.0, min(1.0, reward)))
        return _scale_rewards(rewards, MMOBC_SEMANTIC_REWARD)

    def _segment_similarity(self, prediction: str, reference: str) -> float:
        pred_tokens = self._tokenize(prediction or '')
        ref_tokens = self._tokenize(reference or '')
        if not pred_tokens or not ref_tokens:
            return 0.0
        overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
        if overlap == 0:
            return 0.0
        precision = overlap / len(pred_tokens)
        recall = overlap / len(ref_tokens)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    def _get_references(self, solution, kwargs, size: int) -> List[str]:
        if solution is not None:
            if len(solution) != size:
                raise ValueError(f'`solution` size mismatch: expected {size}, got {len(solution)}.')
            return [ref or '' for ref in solution]
        for key in self.reference_keys:
            refs = kwargs.get(key)
            if refs is None:
                continue
            if len(refs) != size:
                raise ValueError(f'Column `{key}` size mismatch: expected {size}, got {len(refs)}.')
            return [ref or '' for ref in refs]
        raise ValueError(f'No reference column found. Provide `solution` or one of {self.reference_keys}.')


class MMOBCResultReward(ORM):
    """r_res: ensure the predicted modern character appears in both <think> and <answer>."""

    def __call__(self, completions, **kwargs) -> List[float]:
        rewards = []
        for content in completions:
            prediction, _ = _extract_tag_segment(content, 'prediction')
            think, _ = _extract_tag_segment(content, 'think')
            answer, _ = _extract_tag_segment(content, 'answer')
            prediction = prediction.strip()
            if not prediction:
                rewards.append(0.0)
                continue
            in_think = bool(think and prediction in think)
            in_answer = bool(answer and prediction in answer)
            if in_think and in_answer:
                rewards.append(1.0)
            elif in_think or in_answer:
                rewards.append(0.5)
            else:
                rewards.append(0.0)
        return _scale_rewards(rewards, MMOBC_RESULT_REWARD)


# Register reward functions for GRPO configurations.
orms['r_fmt'] = MMOBCFormatReward
orms['mmobc_format'] = MMOBCFormatReward
orms['r_len'] = MMOBCChainLengthReward
orms['mmobc_chain_length'] = MMOBCChainLengthReward
orms['r_sem'] = MMOBCSemanticReward
orms['mmobc_semantic'] = MMOBCSemanticReward
orms['r_res'] = MMOBCResultReward
orms['mmobc_result'] = MMOBCResultReward
