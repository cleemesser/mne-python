# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

import struct

import pytest
from numpy.testing import assert_allclose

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


def _make_minimal_v2_bytes(n_channels=261, n_samples=4, sfreq=1000):
    """Build a minimal EEG-1200A file with an extended-block (V2) channel table.

    The legacy datablock at 0x17FE advertises 1 channel; the chain
    0x3EE -> +18 -> +20 carries the real count (uint16 at +68) and index
    table (uint16 at +72, stride 10), followed by the waveform data.
    """
    ctl_address, eb1, eb2, eb3 = 0x800, 0x2000, 0x2400, 0x2800
    data = bytearray(eb3 + 72 + n_channels * 10 + n_samples * (n_channels + 1) * 2)

    def put(offset, fmt, value):
        data[offset : offset + struct.calcsize(fmt)] = struct.pack(fmt, value)

    device = b"EEG-1200A V01.00"
    data[0:16] = device
    data[0x81 : 0x81 + 16] = device
    put(0x91, "<B", 1)  # one control block
    put(0x92, "<I", ctl_address)
    put(ctl_address + 17, "<B", 1)  # one datablock
    put(ctl_address + 18, "<I", 0x17FE)
    put(0x17FE, "<B", 1)  # waveform block signature
    put(0x17FE + 0x1A, "<H", sfreq)
    put(0x17FE + 0x1C, "<I", n_samples * 10 // sfreq)
    put(0x17FE + 0x26, "<B", 1)  # the stub count
    put(0x3EE, "<I", eb1)
    put(eb1 + 18, "<I", eb2)
    put(eb2 + 20, "<I", eb3)
    put(eb3 + 68, "<H", n_channels)
    for kk in range(n_channels):
        put(eb3 + 72 + kk * 10, "<H", kk)
    return bytes(data)


def test_nihon_v2_raises(tmp_path, monkeypatch):
    """Files with a V2 extended channel table must raise, not mis-parse.

    Regression test for the silent failure where an EEG-1200A file whose
    real channel table lives in the extended-block chain was parsed with
    the legacy uint8 stub count, yielding a one-channel Raw. No testing
    data required.
    """
    monkeypatch.setattr(nihon, "_read_21e_file", lambda fname: ["UNK"] * 1024)
    fname = tmp_path / "V2TEST.EEG"
    fname.write_bytes(_make_minimal_v2_bytes())
    with pytest.raises(NotImplementedError, match="extended channel table"):
        read_raw_nihon(fname)
    # the same bytes must also trip the low-level header reader
    with pytest.raises(NotImplementedError, match="extended channel table"):
        _read_nihon_header(fname)
