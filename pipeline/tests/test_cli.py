from rpde_pipeline.cli import main


def test_version_command_succeeds() -> None:
    assert main(["version"]) == 0
