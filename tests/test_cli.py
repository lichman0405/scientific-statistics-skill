import json
from pathlib import Path
from scistat_skill.cli import main


def test_cli_inspect_writes_json(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("synthesis_id,BET\nS1,900\nS2,1000\n", encoding="utf-8")
    out = tmp_path / "result.json"
    rc = main(["inspect", str(data), "--output", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["n_rows"] == 2
