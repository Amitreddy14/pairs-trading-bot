from pairs_trading.cli import main


def test_demo_prints_the_answer_and_writes_the_chart(tmp_path, capsys):
    output = tmp_path / "chart.html"
    assert main(["--demo", "--output", str(output)]) == 0
    printed = capsys.readouterr().out
    assert "Cointegrated at 5%?   yes" in printed
    assert "Latest z-score" in printed
    assert "plotly" in output.read_text(encoding="utf-8")


def test_reports_bad_settings_without_a_traceback(capsys):
    assert main(["--demo", "--exit", "3"]) == 1
    assert "exit level" in capsys.readouterr().err
    assert main(["--pair", "A", "A"]) == 1
    assert "two different stocks" in capsys.readouterr().err
