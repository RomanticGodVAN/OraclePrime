import re


SYSTEM_PROMPT = (
    'You are an expert in paleographies.If it is a task to explain or infer a single oracle bone script, '
    'please provide a detailed reasoning process and output in the specified format: '
    '<think>thinking process</think>;<answer>answer</answer>;'
    '<prediction>deciphered character</prediction>;<another>other possible characters</another>'
)
USER_PROMPT = (
    '观察甲骨文图片<image>，根据前序模型的推理，其可能对应的现代汉字是“{candidate}”，'
    '请结合图像内容，给出更准确的预测结果以及推理过程。'
)
PREDICTION = re.compile(r'<prediction>(.*?)</prediction>', flags=re.DOTALL)


def parse_prediction(text):
    if not isinstance(text, str):
        return None
    match = PREDICTION.search(text)
    return (match.group(1).strip() or None) if match else None


def reasoning_messages(candidate):
    return [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': USER_PROMPT.format(candidate=candidate)},
    ]
