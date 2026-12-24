import pandas as pd

from preprocessing.read_in_data import get_game_ts, initialise_illness


def test_game_days_are_marked():
    index = pd.date_range("2020-07-10", periods=3)
    stamps = pd.Series(["11.07.2020", "11.07.2020"])
    assert get_game_ts(index, stamps).tolist() == [0, 1, 0]
    assert get_game_ts(index, pd.Series([], dtype=object)).tolist() == [0, 0, 0]


def test_players_only_get_their_own_illnesses():
    df = pd.DataFrame({
        "player_name": ["A", "B", "A"],
        "problems": ["cough", "fever", "headache"],
        "timestamp": ["01.03.2020", "02.03.2020", "03.03.2020"],
    })
    illness = initialise_illness(df, ["A", "B", "C"])
    assert [i.problems for i in illness["A"]] == ["cough", "headache"]
    assert [i.problems for i in illness["B"]] == ["fever"]
    assert illness["C"] == []
