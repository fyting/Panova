"""Score the Style Control facet of the official Qwen-Image-Bench checklist."""

from ..protocol import style_group, styles
from .weights import snapshot


def style_score(values):
    try:
        values = [float(v) for v in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("Unreadable Style Control level") from exc
    if len(values) != 4 or any(v not in (0, 1, 2) for v in values):
        raise ValueError("All four Style Control responses must be valid")
    scores = [(0, 60, 100)[int(v)] for v in values]
    best = max(scores)
    return {
        "style_control": best,
        "compliance": int(best >= 60),
        "views": scores,
        "best_yaws": [i * 90 for i, s in enumerate(scores) if s == best],
    }


class Style:
    def __init__(self, device):
        import judge
        from backends.ms_swift_backend import MsSwiftJudge

        self.judge = judge
        self.model = MsSwiftJudge(str(snapshot("style")), max_batch_size=1, max_new_tokens=4096)

    def __call__(self, views, prompt):
        judge = self.judge
        target = styles()["targets"][style_group(prompt)]
        text = judge.USER_PROMPT_TEMPLATE.format(
            prompt=target,
            level1_dim="Aesthetics",
            format_checklist=judge.DIM_TO_CHECKLIST["Aesthetics"],
        )
        values = []
        for view in views:
            task = {"system_prompt": judge.SYSTEM_PROMPT, "user_text": text, "image": view}
            (output,) = self.model.generate_batch([task])
            scores = judge._parse_output_to_scores(output, "Aesthetics")
            try:
                values.append(scores["Style Control"]["Style Control"]["score"])
            except (TypeError, KeyError) as exc:
                raise ValueError("Unreadable Style Control response") from exc
        return style_score(values)
