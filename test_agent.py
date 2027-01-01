"""Tests for the parts of the harness that go wrong quietly. Run with `pytest`.

No API key needed: `FakeClient` plays the model from a list of prepared replies.
"""

import copy
import time
from types import SimpleNamespace as Block

import pytest

import agent
import tools


class FakeClient:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests = []
        self.messages = self

    def create(self, **request):
        self.requests.append(copy.copy(request["messages"]))
        stop_reason, content = self.replies.pop(0)
        return Block(stop_reason=stop_reason, content=content)


def text(words):
    return Block(type="text", text=words)


def call(id, name, **tool_input):
    return Block(type="tool_use", id=id, name=name, input=tool_input)


def user(words="hi"):
    return [{"role": "user", "content": words}]


@pytest.fixture(autouse=True)
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "WORKSPACE", tmp_path.resolve())
    return tmp_path


def answer(monkeypatch, reply):
    def fake_input(_prompt):
        if isinstance(reply, type):
            raise reply
        return reply

    monkeypatch.setattr("builtins.input", fake_input)


def test_a_tool_result_goes_back_to_the_model(workspace):
    (workspace / "a.txt").write_text("hello")
    client = FakeClient(("tool_use", [call("1", "read_file", path="a.txt")]), ("end_turn", [text("done")]))
    messages = user()
    agent.run_turn(client, messages)
    assert client.requests[1][-1]["content"][0]["content"] == "hello"
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]


def test_a_declined_turn_is_forgotten():
    messages = user("earlier") + [{"role": "assistant", "content": [text("ok")]}] + user("declined")
    agent.run_turn(FakeClient(("refusal", [])), messages)
    assert [m["content"] for m in messages if m["role"] == "user"] == ["earlier"]


def test_an_empty_reply_is_not_stored():
    messages = user()
    agent.run_turn(FakeClient(("end_turn", [])), messages)
    assert messages == user()


def test_a_cut_off_tool_call_is_not_run(workspace, monkeypatch, capsys):
    answer(monkeypatch, "y")
    messages = user()
    agent.run_turn(FakeClient(("max_tokens", [call("1", "write_file", path="a.txt", content="half")])), messages)
    assert not (workspace / "a.txt").exists()
    assert messages[-1]["content"][0]["tool_use_id"] == "1"
    assert "cut off" in capsys.readouterr().out


def test_ctrl_c_answers_every_tool_call(monkeypatch):
    answer(monkeypatch, KeyboardInterrupt)
    calls = [call("1", "run_command", command="true"), call("2", "run_command", command="true")]
    messages = user()
    agent.run_turn(FakeClient(("tool_use", calls)), messages)
    assert [r["tool_use_id"] for r in messages[-1]["content"]] == ["1", "2"]
    assert all(r["is_error"] for r in messages[-1]["content"])


def test_ctrl_d_at_the_approval_question_means_no(workspace, monkeypatch):
    answer(monkeypatch, EOFError)
    client = FakeClient(("tool_use", [call("1", "write_file", path="a.txt", content="x")]), ("end_turn", [text("ok")]))
    agent.run_turn(client, user())
    assert not (workspace / "a.txt").exists()


def test_replacing_a_file_is_announced(workspace, monkeypatch, capsys):
    (workspace / "a.txt").write_text("old")
    answer(monkeypatch, "n")
    agent.approve("write_file", {"path": "b.txt", "content": "new"})
    assert "replaces" not in capsys.readouterr().out
    agent.approve("write_file", {"path": "a.txt", "content": "new"})
    assert "replaces" in capsys.readouterr().out


def test_paths_stay_in_the_workspace(workspace):
    (workspace / "link").symlink_to("/etc")
    for path in ("../x", "/etc/passwd", "link/passwd"):
        with pytest.raises(tools.ToolError):
            tools.dispatch("read_file", {"path": path})


def test_hidden_files_are_listed(workspace):
    (workspace / ".gitignore").write_text("venv")
    assert ".gitignore" in tools.list_files()


def test_reading_and_writing_back_changes_nothing(workspace):
    original = "eka\r\ntoka ä\r\n".encode()
    (workspace / "a.txt").write_bytes(original)
    tools.write_file("a.txt", tools.read_file("a.txt"))
    assert (workspace / "a.txt").read_bytes() == original

    (workspace / "latin.txt").write_bytes("päivä".encode("latin-1"))
    with pytest.raises(tools.ToolError, match="UTF-8"):
        tools.read_file("latin.txt")


def test_long_output_is_cut_and_says_so(workspace):
    (workspace / "big.txt").write_text("x" * (tools.MAX_OUTPUT + 1000))
    output = tools.dispatch("read_file", {"path": "big.txt"})
    assert len(output) < tools.MAX_OUTPUT + 200
    assert "cut" in output


def test_command_output_may_be_any_bytes():
    assert "exit code 0" in tools.run_command(r"printf '\344'")


def test_a_command_cannot_read_the_users_keyboard():
    assert tools.run_command("cat") == "exit code 0\n(no output)"


def test_a_timeout_stops_the_whole_command(workspace, monkeypatch):
    monkeypatch.setattr(tools, "COMMAND_TIMEOUT", 1, raising=False)
    started = time.monotonic()
    with pytest.raises(tools.ToolError, match="(?s)Stopped.*started"):
        tools.run_command("echo started; (sleep 2; touch survived) | cat")
    assert time.monotonic() - started < 1.9
    time.sleep(1.5)
    assert not (workspace / "survived").exists()
