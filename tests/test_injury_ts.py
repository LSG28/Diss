import pandas as pd
import pytest

from preprocessing.data_loader import Injury, create_ts_of_injures

DATES = ["04.03.2020", "05.03.2020", "20.03.2020"]


@pytest.mark.parametrize(
    "index", [pd.to_datetime(DATES, format="%d.%m.%Y"), pd.Index(DATES)]
)
def test_injury_days_are_marked(index):
    # 05.03 also checks that the day is read before the month.
    injuries = [Injury("A", {}, d) for d in ["05.03.2020", "20.03.2020", "20.03.2020"]]
    result = create_ts_of_injures(index, injuries)
    assert result.tolist() == [0, 1, 1]
    assert result.index.equals(index)


def test_datetime_timestamps_and_no_injuries():
    index = pd.to_datetime(DATES, format="%d.%m.%Y")
    injuries = [Injury("A", {}, pd.Timestamp("2020-03-05"))]
    assert create_ts_of_injures(index, injuries).tolist() == [0, 1, 0]
    assert create_ts_of_injures(index, []).tolist() == [0, 0, 0]
