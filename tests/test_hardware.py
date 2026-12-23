import subprocess

from tierserve import hardware


def test_reads_nvidia_smi(monkeypatch):
    line = "NVIDIA GeForce GTX 1650, 4096, 3937, 566.14, 3, 16, 51, 1485\n"
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, line, ""))
    gpu = hardware.gpu()
    assert gpu["name"] == "NVIDIA GeForce GTX 1650"
    assert (gpu["vram_mib"], gpu["free_mib"], gpu["driver"]) == (4096, 3937, "566.14")
    assert (gpu["pcie_gen"], gpu["pcie_width"], gpu["temperature_c"], gpu["clock_mhz"]) == (3, 16, 51, 1485)


def test_unreadable_fields_are_none(monkeypatch):
    line = "Some GPU, 4096, 3937, 566.14, [N/A], 16, 51, [Not Supported]\n"
    monkeypatch.setattr(hardware.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, line, ""))
    assert hardware.gpu()["pcie_gen"] is None and hardware.gpu()["clock_mhz"] is None


def test_no_nvidia_card(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(hardware.subprocess, "run", missing)
    assert hardware.gpu() is None


def test_bandwidths_are_plausible(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(bytes(64 << 20))
    assert 1e9 < hardware.ram_bandwidth(seconds=0.2, block=16 << 20) < 1e12
    assert 1e6 < hardware.ssd_bandwidth(path, seconds=0.2) < 1e11
