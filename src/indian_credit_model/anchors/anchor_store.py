"""Load the normalized anchor table from a committed CSV."""
import pandas as pd

from indian_credit_model.data_structures import AnchorPoint, AnchorTable


def load_anchor_table(path: str) -> AnchorTable:
    df = pd.read_csv(path)
    points = [
        AnchorPoint(segment=str(r.segment), metric=str(r.metric), value=float(r.value),
                    source=str(r.source), as_of=str(r.as_of))
        for r in df.itertuples(index=False)
    ]
    return AnchorTable(points=points)
