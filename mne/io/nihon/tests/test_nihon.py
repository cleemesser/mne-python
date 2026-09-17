# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import struct
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from mne.datasets import testing
from mne.io import read_raw_edf, read_raw_nihon
from mne.io.nihon import nihon
from mne.io.nihon.nihon import (
    _read_nihon_annotations,
    _read_nihon_header,
    _read_nihon_metadata,
)
from mne.io.tests.test_raw import _test_raw_reader

data_path = testing.data_path(download=False)


@testing.requires_testing_data
def test_nihon_eeg():
    """Test reading Nihon Kohden EEG files."""
    fname = data_path / "NihonKohden" / "MB0400FU.EEG"
    raw = read_raw_nihon(fname.as_posix(), preload=True)
    assert "RawNihon" in repr(raw)
    _test_raw_reader(read_raw_nihon, fname=fname, test_scaling=False)
    fname_edf = data_path / "NihonKohden" / "MB0400FU.EDF"
    raw_edf = read_raw_edf(fname_edf, preload=True)
    raw_edf.drop_channels(["Events/Markers"])

    assert raw._data.shape == raw_edf._data.shape
    assert raw.info["sfreq"] == raw_edf.info["sfreq"]
    # a couple of ch names differ in the EDF
    edf_ch_names = {"EEG Mark1": "$A2", "EEG Mark2": "$A1"}
    raw_edf.rename_channels(edf_ch_names)
    assert raw.ch_names == raw_edf.ch_names

    assert len(raw.annotations) == len(raw_edf.annotations)
    for an1, an2 in zip(raw.annotations, raw_edf.annotations):
        assert an1["onset"] == an2["onset"]
        assert an1["duration"] == an2["duration"]
        assert an1["description"] == an2["description"].rstrip()

    assert_allclose(raw.get_data(), raw_edf.get_data())

    with pytest.raises(ValueError, match="Not a valid Nihon Kohden EEG file"):
        raw = read_raw_nihon(fname_edf, preload=True)

    with pytest.raises(ValueError, match="Not a valid Nihon Kohden EEG file"):
        header, _ = _read_nihon_header(fname_edf)

    bad_fname = data_path / "eximia" / "text_eximia.nxe"

    msg = "No PNT file exists. Metadata will be blank"
    with pytest.warns(RuntimeWarning, match=msg):
        meta = _read_nihon_metadata(bad_fname)
        assert len(meta) == 0

    msg = "No LOG file exists. Annotations will not be read"
    with pytest.warns(RuntimeWarning, match=msg):
        annot = _read_nihon_annotations(bad_fname)
        assert all(len(x) == 0 for x in annot.values())

    # the nihon test file has $A1 and $A2 in it, which are not EEG
    assert "$A1" in raw.ch_names

    # assert that channels with $ are 'misc'
    picks = [ch for ch in raw.ch_names if ch.startswith("$")]
    ch_types = raw.get_channel_types(picks=picks)
    assert all(ch == "misc" for ch in ch_types)


@testing.requires_testing_data
def test_nihon_duplicate_channels(monkeypatch):
    """Test deduplication of channel names."""
    fname = data_path / "NihonKohden" / "MB0400FU.EEG"

    def return_channel_duplicates(fname):
        ch_names = nihon._default_chan_labels
        ch_names[1] = ch_names[0]
        return ch_names

    monkeypatch.setattr(nihon, "_read_21e_file", return_channel_duplicates)

    assert len(nihon._read_21e_file(fname)) > len(set(nihon._read_21e_file(fname)))
    msg = (
        "Channel names are not unique, found duplicates for: "
        "{'FP1'}. Applying running numbers for duplicates."
    )
    with pytest.warns(RuntimeWarning, match=msg):
        read_raw_nihon(fname)


@testing.requires_testing_data
def test_nihon_calibration():
    """Test handling of calibration factor and range in Nihon Kohden EEG files."""
    fname = data_path / "NihonKohden" / "DA00100E.EEG"
    raw = read_raw_nihon(fname, preload=True, encoding="cp936")

    Fp1_idx = raw.ch_names.index("Fp1")
    M1_idx = raw.ch_names.index("M1")
    M2_idx = raw.ch_names.index("M2")

    Fp1_info = raw.info["chs"][Fp1_idx]
    M1_info = raw.info["chs"][M1_idx]
    M2_info = raw.info["chs"][M2_idx]

    # M1, M2 are EEG channels, just like Fp1.
    # So they should have the same calibration factor and physical range.
    assert_allclose(M1_info["cal"], Fp1_info["cal"])
    assert_allclose(M2_info["cal"], Fp1_info["cal"])
    assert_allclose(M1_info["range"], Fp1_info["range"])
    assert_allclose(M2_info["range"], Fp1_info["range"])

    fname_edf = data_path / "NihonKohden" / "DA00100E.EDF"
    raw_edf = read_raw_edf(fname_edf, preload=True)
    raw_edf.drop_channels(["Events/Markers"])
    # a couple of ch names differ in the EDF
    edf_ch_names = {"EEG Mark1": "$M1", "EEG Mark2": "$M2"}
    raw_edf.rename_channels(edf_ch_names)

    assert raw.ch_names == raw_edf.ch_names
    assert raw._data.shape == raw_edf._data.shape
    assert raw.info["sfreq"] == raw_edf.info["sfreq"]

    assert_allclose(raw.get_data(), raw_edf.get_data())


def _make_minimal_v2_bytes(
    n_channels=261, n_samples=50, sfreq=1000, n_datablocks=1, n_waveform_blocks=1
):
    """Build a minimal EEG-1200A file with an extended-block (V2) channel table.

    The legacy datablock at 0x17FE is a stub with 1 channel and 1.0 s of
    data. The pointer chain 0x3EE -> +18 leads to the second block. The
    second block holds a waveform-block count (uint8 at +17) and one
    24-byte record per block from +20 on, whose uint32 at +0 points to a
    third block. A third block holds the sample rate (+40), the duration in
    0.1 s units (+44), the channel count (uint16 at +68), and the index
    table (uint16 at +72, stride 10). Its waveform data starts right after
    the table, so the next third block begins where that data ends. Each
    sample is (n_channels + 1) interleaved rows of sign-flipped int16
    values, and the last row is a stub event row.

    ``n_samples`` is per waveform block. The sample values run as one ramp
    across the blocks, so a file of several blocks holds the same values as
    one block of ``n_samples * n_waveform_blocks`` samples.
    """
    ctl_address, eb1, eb2, eb3 = 0x800, 0x2000, 0x2400, 0x2800
    block_bytes = 72 + n_channels * 10 + n_samples * (n_channels + 1) * 2
    data = bytearray(eb3 + n_waveform_blocks * block_bytes)

    def put(offset, fmt, value):
        data[offset : offset + struct.calcsize(fmt)] = struct.pack(fmt, value)

    device = b"EEG-1200A V01.00"
    data[0:16] = device
    data[0x81 : 0x81 + 16] = device
    put(0x91, "<B", 1)  # one control block
    put(0x92, "<I", ctl_address)
    put(ctl_address + 17, "<B", n_datablocks)
    for ii in range(n_datablocks):
        put(ctl_address + 18 + ii * 20, "<I", 0x17FE)
    put(0x17FE, "<B", 1)  # waveform block signature
    put(0x17FE + 0x1A, "<H", sfreq)
    put(0x17FE + 0x1C, "<I", 10)  # stub duration: 1.0 s
    put(0x17FE + 0x26, "<B", 1)  # stub channel count
    put(0x3EE, "<I", eb1)
    put(eb1 + 17, "<B", 1)  # one second-block record
    put(eb1 + 18, "<I", eb2)
    put(eb2 + 17, "<B", n_waveform_blocks)
    cols = np.arange(n_channels + 1)[None, :]
    for i_block in range(n_waveform_blocks):
        base = eb3 + i_block * block_bytes
        put(eb2 + 20 + i_block * 24, "<I", base)
        put(base + 40, "<I", sfreq)
        put(base + 44, "<I", n_samples * 10 // sfreq)
        put(base + 68, "<H", n_channels)
        for kk in range(n_channels):
            put(base + 72 + kk * 10, "<H", kk)
        samples = np.arange(i_block * n_samples, (i_block + 1) * n_samples)[:, None]
        sig = ((samples * 17 + cols * 313) % 60001 - 30000).astype("<i2")
        stored = (sig.astype("<u2") + np.uint16(0x8000)).astype("<u2")
        datastart = base + 72 + n_channels * 10
        data[datastart : base + block_bytes] = stored.tobytes()
    return bytes(data)


def _v2_labels():
    return [f"L{i}" for i in range(1024)]


def _write_stub_siblings(fname):
    """Write minimal .PNT and .LOG siblings so that the reader emits no warnings."""
    pnt_bytes = bytearray(0x60)
    pnt_bytes[0:16] = b"EEG-1200A V01.00"
    pnt_bytes[0x40:0x4E] = b"20260902120000"[:14]
    fname.with_suffix(".PNT").write_bytes(bytes(pnt_bytes))
    log_bytes = bytearray(0xA0)
    log_bytes[0:16] = b"EEG-1200A V01.00"
    log_bytes[0x91] = 0  # zero log blocks
    fname.with_suffix(".LOG").write_bytes(bytes(log_bytes))


def test_nihon_v2(tmp_path, monkeypatch):
    """Read an EEG-1200A file whose channel table is in the extended chain.

    This is a regression test. Before the fix, the reader used the stub
    uint8 channel count from the legacy datablock and returned a
    one-channel Raw with no error. This test needs no testing data.
    """
    monkeypatch.setattr(nihon, "_read_21e_file", lambda fname: _v2_labels())
    fname = tmp_path / "V2TEST.EEG"
    n_channels, n_samples = 261, 100
    fname.write_bytes(
        _make_minimal_v2_bytes(n_channels=n_channels, n_samples=n_samples)
    )
    _write_stub_siblings(fname)
    raw = read_raw_nihon(fname, preload=True)
    assert len(raw.ch_names) == n_channels  # not 1
    assert raw.ch_names == [f"L{i}" for i in range(n_channels)]
    assert raw.info["sfreq"] == 1000
    assert len(raw.times) == n_samples
    # decode with the same spec lookup the reader uses, per channel
    samples = np.arange(n_samples)[:, None]
    cols = np.arange(n_channels + 1)[None, :]
    dig = (samples * 17 + cols * 313) % 60001 - 30000
    want = np.empty((n_channels, n_samples))
    for ii in range(n_channels):
        specs = nihon._map_ch_to_specs(ii)  # the builder stores index ii
        want[ii] = (dig[:, ii] * specs["cal"] + specs["offset"]) * specs["unit"]
    assert_allclose(raw.get_data(), want, atol=1e-12)
    # lazy reading must use the same (extended) data start
    raw_lazy = read_raw_nihon(fname)
    assert_allclose(raw_lazy.get_data(start=10, stop=20), want[:, 10:20], atol=1e-12)


def test_nihon_units_by_electrode_index(tmp_path, monkeypatch):
    """Units follow the stored electrode index, not the channel name.

    Labels in the .21E table are not unique. Blank and repeated labels
    occur in real recordings. A lookup by name finds the first electrode
    with that name, so it can assign the wrong unit (uV instead of mV, a
    1000x error). In this test, electrode 0 (a uV input) has the same
    label as electrode 42 (a DC input), and electrodes 1 and 2 are blank.
    """
    labels = _v2_labels()
    labels[0] = labels[42] = "DC01"
    labels[1] = labels[2] = ""
    monkeypatch.setattr(nihon, "_read_21e_file", lambda fname: labels)
    fname = tmp_path / "V2UNITS.EEG"
    n_channels, n_samples = 80, 100
    fname.write_bytes(
        _make_minimal_v2_bytes(n_channels=n_channels, n_samples=n_samples)
    )
    _write_stub_siblings(fname)
    with pytest.warns(RuntimeWarning, match="not unique"):
        raw = read_raw_nihon(fname, preload=True)
    assert raw.ch_names[:4] == ["DC01-0", "-0", "-1", "L3"]
    assert raw.ch_names[42] == "DC01-1"
    uv_range = 3199.902 - -3200
    mv_range = 12002.56 - -12002.9
    ranges = [ch["range"] for ch in raw.info["chs"]]
    want = [
        mv_range if 42 <= ii <= 73 or ii in (76, 77) else uv_range
        for ii in range(n_channels)
    ]
    assert_allclose(ranges, want)
    # the data are scaled to match: uV inputs are 1000x smaller
    samples = np.arange(n_samples)[:, None]
    cols = np.arange(n_channels + 1)[None, :]
    dig = (samples * 17 + cols * 313) % 60001 - 30000
    for ii in (0, 1, 2, 42):
        specs = nihon._map_ch_to_specs(ii)
        want_ch = (dig[:, ii] * specs["cal"] + specs["offset"]) * specs["unit"]
        assert_allclose(raw.get_data(picks=[ii])[0], want_ch, atol=1e-12)
    assert (
        np.abs(raw.get_data(picks=[42])).max()
        > 100 * np.abs(raw.get_data(picks=[0])).max()
    )


def test_nihon_v2_truncated_raises(tmp_path, monkeypatch):
    """A V2 file whose data length does not match the stored duration must raise."""
    monkeypatch.setattr(nihon, "_read_21e_file", lambda fname: _v2_labels())
    fname = tmp_path / "V2TRUNC.EEG"
    fname.write_bytes(_make_minimal_v2_bytes(n_channels=8, n_samples=100)[:-2])
    with pytest.raises(ValueError, match="truncated"):
        read_raw_nihon(fname)


def test_nihon_v2_multidatablock_raises(tmp_path, monkeypatch):
    """A V2 extended table with more than one datablock must raise."""
    monkeypatch.setattr(nihon, "_read_21e_file", lambda fname: _v2_labels())
    fname = tmp_path / "V2MULTI.EEG"
    fname.write_bytes(
        _make_minimal_v2_bytes(n_channels=8, n_samples=100, n_datablocks=2)
    )
    with pytest.raises(NotImplementedError, match="datablocks"):
        read_raw_nihon(fname)


def test_nihon_v2_multiple_waveform_blocks(tmp_path, monkeypatch):
    """A stop/restart V2 file stores one waveform block per acquisition."""
    monkeypatch.setattr(nihon, "_read_21e_file", lambda fname: _v2_labels())
    n_ch, n_per_block = 8, 100
    one = tmp_path / "V2ONE.EEG"
    one.write_bytes(_make_minimal_v2_bytes(n_channels=n_ch, n_samples=n_per_block * 3))
    three = tmp_path / "V2THREE.EEG"
    three.write_bytes(
        _make_minimal_v2_bytes(
            n_channels=n_ch, n_samples=n_per_block, n_waveform_blocks=3
        )
    )
    for fname in (one, three):
        _write_stub_siblings(fname)

    raw_one = read_raw_nihon(one, preload=True)
    raw_three = read_raw_nihon(three, preload=True)
    assert raw_three.n_times == n_per_block * 3
    # the blocks hold the same samples as the one-block file, in order
    assert_array_equal(raw_three.get_data(), raw_one.get_data())

    # each seam between blocks is annotated, as it is for V1 datablocks
    onsets = [
        annot["onset"]
        for annot in raw_three.annotations
        if annot["description"] == "BAD boundary"
    ]
    assert_allclose(
        onsets, [(n_per_block - 0.5) / 1000, (2 * n_per_block - 0.5) / 1000]
    )

    # a read that crosses a seam must give the same samples as a whole read
    whole = raw_three.get_data()
    for start, stop in ((0, 150), (50, 250), (99, 101), (150, 300)):
        assert_array_equal(
            raw_three.get_data(start=start, stop=stop), whole[:, start:stop]
        )


def test_nihon_v2_waveform_block_gap_raises(tmp_path, monkeypatch):
    """A V2 waveform block that does not reach the next block must raise."""
    monkeypatch.setattr(nihon, "_read_21e_file", lambda fname: _v2_labels())
    data = bytearray(
        _make_minimal_v2_bytes(n_channels=8, n_samples=100, n_waveform_blocks=2)
    )
    # shorten the first block's stored duration; its region no longer matches
    struct.pack_into("<I", data, 0x2800 + 44, 5)
    fname = tmp_path / "V2GAP.EEG"
    fname.write_bytes(bytes(data))
    _write_stub_siblings(fname)
    with pytest.raises(ValueError, match="block 0"):
        read_raw_nihon(fname)


def _make_minimal_v1_bytes(n_channels=2, n_samples=100, sfreq=1000):
    """Build a minimal classic-layout (V1) EEG file with no extended chain.

    The datablock at 0x17FE holds a uint8 channel table (one uint8 index
    every 10 bytes). The waveform data starts after the table. Each sample
    is (n_channels + 1) interleaved rows of sign-flipped int16 values, and
    the last row is a stub event row.
    """
    ctl_address = 0x800
    datastart = 0x17FE + 0x27 + n_channels * 10
    data = bytearray(datastart + n_samples * (n_channels + 1) * 2)

    def put(offset, fmt, value):
        data[offset : offset + struct.calcsize(fmt)] = struct.pack(fmt, value)

    device = b"EEG-1100B V01.00"
    data[0:16] = device
    data[0x81 : 0x81 + 16] = device
    put(0x91, "<B", 1)  # one control block
    put(0x92, "<I", ctl_address)
    put(ctl_address + 17, "<B", 1)  # one datablock
    put(ctl_address + 18, "<I", 0x17FE)
    put(0x17FE, "<B", 1)  # waveform block signature
    put(0x17FE + 0x1A, "<H", sfreq)
    put(0x17FE + 0x1C, "<I", n_samples * 10 // sfreq)
    put(0x17FE + 0x26, "<B", n_channels)
    for kk in range(n_channels):
        put(0x17FE + 0x27 + kk * 10, "<B", kk)
    samples = np.arange(n_samples)[:, None]
    cols = np.arange(n_channels + 1)[None, :]
    sig = ((samples * 17 + cols * 313) % 60001 - 30000).astype("<i2")
    stored = (sig.astype("<u2") + np.uint16(0x8000)).astype("<u2")
    data[datastart:] = stored.tobytes()
    return bytes(data)


def _make_minimal_pnt(device=b"EEG-1100B V01.00"):
    pnt = bytearray(0x60)
    pnt[0:16] = device
    pnt[0x40:0x4E] = b"20260902120000"[:14]
    return bytes(pnt)


def _make_minimal_log(device=b"EEG-1100B V01.00"):
    log = bytearray(0xA0)
    log[0:16] = device
    log[0x91] = 0  # zero log blocks
    return bytes(log)


def test_nihon_sibling_case_fallback(tmp_path):
    """Lower-case .21e, .log, and .pnt siblings must be found.

    Before the fix, the lookup for .21E and .LOG was case-sensitive, and
    the lookup for .PNT was inconsistent. Recordings copied between systems
    with lower-case extensions lost their channel names and annotations
    with no warning, and the reader warned about a missing metadata file.
    """
    stem = tmp_path / "case"
    stem.with_suffix(".eeg").write_bytes(_make_minimal_v1_bytes())
    stem.with_suffix(".pnt").write_bytes(_make_minimal_pnt())
    stem.with_suffix(".log").write_bytes(_make_minimal_log())
    stem.with_suffix(".21e").write_text("[ELECTRODE]\n0=AAA\n1=BBB\n", encoding="ascii")
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a "not found" warning must not fire
        raw = read_raw_nihon(stem.with_suffix(".eeg"), preload=True)
    assert raw.ch_names == ["AAA", "BBB"]  # names came from the .21e
    assert raw.info["meas_date"].year == 2026  # date came from the .pnt
    assert raw.get_data().shape == (2, 100)


def test_nihon_sibling_uppercase_preferred(tmp_path):
    """When both cases exist, the upper-case sibling wins."""
    upper_only = tmp_path / "up.eeg"
    upper_only.write_bytes(_make_minimal_v1_bytes())
    (tmp_path / "up.PNT").write_bytes(_make_minimal_pnt())
    (tmp_path / "up.LOG").write_bytes(_make_minimal_log())
    (tmp_path / "up.21E").write_text("[ELECTRODE]\n0=UPPER\n1=BBB\n", encoding="ascii")
    try:
        (tmp_path / "up.21e").write_text("[ELECTRODE]\n0=lower\n1=BBB\n", "ascii")
    except FileExistsError:  # case-insensitive filesystem (macOS/Windows)
        pytest.skip("filesystem is case-insensitive; cannot create both cases")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        raw = read_raw_nihon(upper_only, preload=True)
    assert raw.ch_names[0] == "UPPER"  # canonical upper case wins
