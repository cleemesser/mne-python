# Authors: The MNE-Python contributors.
# License: BSD-3-Clause
# Copyright the MNE-Python contributors.

from collections import OrderedDict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..._fiff.meas_info import create_info
from ..._fiff.utils import _mult_cal_one
from ...annotations import Annotations
from ...utils import _check_fname, fill_doc, logger, verbose, warn
from ..base import BaseRaw


def _ensure_path(fname):
    out = fname
    if not isinstance(out, Path):
        out = Path(out)
    return out


@fill_doc
def read_raw_nihon(
    fname: Path | str,
    preload: bool = False,
    *,
    encoding: str = "utf-8",
    verbose: bool | str | int | None = None,
) -> "RawNihon":
    """Reader for an Nihon Kohden EEG file.

    Parameters
    ----------
    fname : path-like
        Path to the Nihon Kohden data file (``.EEG``).
    preload : bool
        If True, all data are loaded at initialization.
    %(encoding_nihon)s

        .. versionadded:: 1.11
    %(verbose)s

    Returns
    -------
    raw : instance of RawNihon
        A Raw object containing Nihon Kohden data.
        See :class:`mne.io.Raw` for documentation of attributes and methods.

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods of RawNihon.
    """
    return RawNihon(fname, preload, encoding=encoding, verbose=verbose)


_valid_headers = [
    "EEG-1100A V01.00",
    "EEG-1100B V01.00",
    "EEG-1100C V01.00",
    "QI-403A   V01.00",
    "QI-403A   V02.00",
    "EEG-2100  V01.00",
    "EEG-2100  V02.00",
    "DAE-2100D V01.30",
    "DAE-2100D V02.00",
    "EEG-1200A V01.00",
]


def _sibling(fname, suffix):
    """Return the sibling file with *suffix*, in upper case or lower case.

    A sibling file shares the stem of the ``.EEG`` file and differs only in
    its extension. The extension is in upper case (``FOO.21E``) or lower
    case (``FOO.21e``). The case depends on how the files were copied
    between systems. This function looks for the upper-case name first and
    then for the lower-case name. If neither exists, it returns the
    upper-case path so that "not found" messages use the standard name.
    """
    upper = fname.with_suffix(suffix)
    if upper.exists():
        return upper
    lower = fname.with_suffix(suffix.lower())
    return lower if lower.exists() else upper


def _read_nihon_metadata(fname):
    metadata = {}
    fname = _ensure_path(fname)
    pnt_fname = _sibling(fname, ".PNT")
    if not pnt_fname.exists():
        warn("No PNT file exists. Metadata will be blank")
        return metadata
    logger.info("Found PNT file, reading metadata.")
    with open(pnt_fname) as fid:
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden PNT file ({version})")
        metadata["version"] = version

        # Read timestamp
        fid.seek(0x40)
        meas_str = np.fromfile(fid, "|S14", 1).astype("U14")[0]
        meas_date = datetime.strptime(meas_str, "%Y%m%d%H%M%S")
        meas_date = meas_date.replace(tzinfo=UTC)
        metadata["meas_date"] = meas_date

    return metadata


_default_chan_labels = [
    "FP1",
    "FP2",
    "F3",
    "F4",
    "C3",
    "C4",
    "P3",
    "P4",
    "O1",
    "O2",
    "F7",
    "F8",
    "T3",
    "T4",
    "T5",
    "T6",
    "FZ",
    "CZ",
    "PZ",
    "E",
    "PG1",
    "PG2",
    "A1",
    "A2",
    "T1",
    "T2",
]
_default_chan_labels += [f"X{i}" for i in range(1, 12)]
_default_chan_labels += [f"NA{i}" for i in range(1, 6)]
_default_chan_labels += [f"DC{i:02}" for i in range(1, 33)]
_default_chan_labels += ["BN1", "BN2", "Mark1", "Mark2"]
_default_chan_labels += [f"NA{i}" for i in range(6, 28)]
_default_chan_labels += ["X12/BP1", "X13/BP2", "X14/BP3", "X15/BP4"]
_default_chan_labels += [f"X{i}" for i in range(16, 166)]
_default_chan_labels += ["NA28", "Z"]

_encodings = ("utf-8", "latin1")


def _read_21e_file(fname):
    fname = _ensure_path(fname)
    e_fname = _sibling(fname, ".21E")
    _chan_labels = [x for x in _default_chan_labels]
    if e_fname.exists():
        # Read the 21E file and update the labels accordingly.
        logger.info("Found 21E file, reading channel names.")
        for enc in _encodings:
            try:
                with open(e_fname, encoding=enc) as fid:
                    keep_parsing = False
                    for line in fid:
                        if line.startswith("["):
                            if "ELECTRODE" in line or "REFERENCE" in line:
                                keep_parsing = True
                            else:
                                keep_parsing = False
                        elif keep_parsing is True:
                            idx, name = line.split("=")
                            idx = int(idx)
                            if idx >= len(_chan_labels):
                                n = idx - len(_chan_labels) + 1
                                _chan_labels.extend(["UNK"] * n)
                            _chan_labels[idx] = name.strip()
            except UnicodeDecodeError:
                pass
            else:
                break
        else:
            warn(
                f"Could not decode {e_fname} as one of {_encodings}; "
                f"Default channel names are chosen."
            )
    else:
        warn(
            f"Could not find {e_fname} containing channel definitions; "
            f"Default channel names are chosen."
        )

    return _chan_labels


# EEG-1200A extended-block ("V2") layout. A uint32 in the file header points
# to the first extended block. A pointer in the first block leads to the
# second block. The second block holds a count and one record per waveform
# block; each record points to a third block that carries the real channel
# table. Files use this layout when the recording has more than 255
# channels, which the uint8 channel count in the legacy datablock cannot
# hold. A stop/restart session stores one waveform block per acquisition.
_V2_EXT_POINTER = 0x3EE  # uint32 in the file header -> first extended block
_V2_EB2_POINTER = 18  # uint32 in the first block -> second block
_V2_EB2_N_BLOCKS = 17  # uint8 in the second block: number of waveform blocks
_V2_EB2_TABLE = 20  # waveform-block records start here in the second block
_V2_EB2_RECORD_SIZE = 24  # bytes per record; the uint32 at +0 -> third block
_V2_SFREQ = 40  # uint32 in the third block: sampling rate (Hz)
_V2_DURATION = 44  # uint32 in the third block: record duration (0.1 s)
_V2_N_CHANNELS = 68  # uint16 in the third block: number of signal channels
_V2_CHAN_TABLE = 72  # channel records start here in the third block
_CHAN_RECORD_SIZE = 10  # bytes per channel record (V1 and V2 alike)
_V2_CHAN_RECORD_U16 = _CHAN_RECORD_SIZE // 2  # uint16 words per record


def _read_nihon_v2_channel_block(fid, filesize):
    """Read the EEG-1200A extended-block (V2) waveform blocks, if present.

    Some EEG-1200A files store the channel table in a chain of extended
    blocks (see the ``_V2_*`` offsets above). The second block holds a
    uint8 count of waveform blocks and one fixed-size record per block.
    The uint32 at the start of a record points to a third block, which
    holds that block's channel count and one record per channel. The first
    uint16 of each channel record is the electrode index, and the waveform
    data starts right after the channel table. In these files, the uint8
    channel count in the legacy datablock header is a stub, often 1. That
    count cannot hold the more than 255 channels that these files carry.

    A third block also stores its own sample rate and its own record
    duration in units of 0.1 s. These two fields mirror the ``+0x1A`` and
    ``+0x1C`` fields of the legacy datablock header. A recording that the
    operator stopped and restarted stores one waveform block per
    acquisition, so the blocks are the V2 equivalent of the V1 datablocks.
    The caller compares each stored duration with the size of the region
    that the block occupies.

    Returns
    -------
    blocks : list of dict | None
        One dict per waveform block, in file order, with the keys
        ``block_start``, ``n_channels``, ``datastart``, ``channels``,
        ``sfreq`` and ``n_samples``. None if the file has no valid
        extended-block chain.
    """
    fid.seek(_V2_EXT_POINTER)
    ext_block = int(np.fromfile(fid, np.uint32, 1)[0])
    if not 0 < ext_block < filesize:
        return None
    fid.seek(ext_block + _V2_EB2_POINTER)
    second_block = int(np.fromfile(fid, np.uint32, 1)[0])
    if not 0 < second_block < filesize:
        return None
    fid.seek(second_block + _V2_EB2_N_BLOCKS)
    n_blocks = int(np.fromfile(fid, np.uint8, 1)[0])
    if n_blocks == 0:
        return None
    blocks = []
    for i_block in range(n_blocks):
        fid.seek(second_block + _V2_EB2_TABLE + i_block * _V2_EB2_RECORD_SIZE)
        third_block = int(np.fromfile(fid, np.uint32, 1)[0])
        if not 0 < third_block < filesize:
            return None
        fid.seek(third_block + _V2_N_CHANNELS)
        n_channels = int(np.fromfile(fid, np.uint16, 1)[0])
        datastart = third_block + _V2_CHAN_TABLE + n_channels * _CHAN_RECORD_SIZE
        if n_channels == 0 or datastart >= filesize:
            return None
        fid.seek(third_block + _V2_CHAN_TABLE)
        # the electrode index is the first uint16 of each channel record
        table = np.fromfile(fid, np.uint16, _V2_CHAN_RECORD_U16 * n_channels)
        if table.size < _V2_CHAN_RECORD_U16 * n_channels:
            return None
        fid.seek(third_block + _V2_SFREQ)
        sfreq = int(np.fromfile(fid, np.uint32, 1)[0])
        fid.seek(third_block + _V2_DURATION)
        duration = int(np.fromfile(fid, np.uint32, 1)[0])
        blocks.append(
            {
                "block_start": third_block,
                "n_channels": n_channels,
                "datastart": datastart,
                "channels": table[::_V2_CHAN_RECORD_U16].astype(np.int64).tolist(),
                "sfreq": sfreq,
                "n_samples": duration * sfreq // 10,
            }
        )
    return blocks


def _read_nihon_header(fname):
    # Read the Nihon Kohden EEG file header
    fname = _ensure_path(fname)
    _chan_labels = _read_21e_file(fname)
    header: dict[str, Any] = {}
    logger.info(f"Reading header from {fname}")
    with open(fname) as fid:
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden EEG file ({version})")

        fid.seek(0x0081)
        control_block = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if control_block not in _valid_headers:
            raise ValueError(
                f"Not a valid Nihon Kohden EEG file (control block {version})"
            )

        fid.seek(0x17FE)
        waveform_sign = np.fromfile(fid, np.uint8, 1)[0]
        if waveform_sign != 1:
            raise ValueError("Not a valid Nihon Kohden EEG file (waveform block)")
        header["version"] = version

        fid.seek(0x0091)
        n_ctlblocks = np.fromfile(fid, np.uint8, 1)[0]
        header["n_ctlblocks"] = n_ctlblocks
        controlblocks = []
        for i_ctl_block in range(n_ctlblocks):
            t_controlblock = {}
            fid.seek(0x0092 + i_ctl_block * 20)
            t_ctl_address = np.fromfile(fid, np.uint32, 1)[0]
            t_controlblock["address"] = t_ctl_address
            fid.seek(t_ctl_address + 17)
            n_datablocks = np.fromfile(fid, np.uint8, 1)[0]
            t_controlblock["n_datablocks"] = n_datablocks
            t_controlblock["datablocks"] = []
            for i_data_block in range(n_datablocks):
                t_datablock = {}
                fid.seek(t_ctl_address + i_data_block * 20 + 18)
                t_data_address = np.fromfile(fid, np.uint32, 1)[0]
                t_datablock["address"] = t_data_address

                fid.seek(t_data_address + 0x26)
                t_n_channels = np.fromfile(fid, np.uint8, 1)[0].astype(np.int64)
                t_datablock["n_channels"] = t_n_channels

                t_channels = []
                t_indices = []
                for i_ch in range(t_n_channels):
                    fid.seek(t_data_address + 0x27 + (i_ch * 10))
                    t_idx = int(np.fromfile(fid, np.uint8, 1)[0])
                    t_indices.append(t_idx)
                    t_channels.append(_chan_labels[t_idx])

                t_datablock["channels"] = t_channels
                t_datablock["ch_indices"] = t_indices

                fid.seek(t_data_address + 0x1C)
                t_record_duration = np.fromfile(fid, np.uint32, 1)[0].astype(np.int64)
                t_datablock["duration"] = t_record_duration

                fid.seek(t_data_address + 0x1A)
                sfreq = np.fromfile(fid, np.uint16, 1)[0] & 0x3FFF
                t_datablock["sfreq"] = sfreq.astype(np.int64)

                t_datablock["n_samples"] = np.int64(t_record_duration * sfreq // 10)
                t_datablock["datastart"] = t_data_address + 0x27 + (t_n_channels * 10)
                t_controlblock["datablocks"].append(t_datablock)
            controlblocks.append(t_controlblock)
        header["controlblocks"] = controlblocks

        # Some EEG-1200A files keep the real channel table in an extended
        # block chain. In these files, the legacy datablock header holds a
        # stub channel count (as low as 1) and a stub duration, and the
        # waveform data starts after the extended table. Parse such files
        # from the extended block. Raise an error only for layouts that
        # this reader cannot represent faithfully.
        filesize = fname.stat().st_size
        v2 = _read_nihon_v2_channel_block(fid, filesize)
        if v2 is not None:
            n_datablocks = controlblocks[0]["n_datablocks"] if controlblocks else 0
            if n_datablocks != 1:
                raise NotImplementedError(
                    f"File {fname} combines the EEG-1200A extended channel "
                    f"table with {n_datablocks} datablocks; this layout "
                    "combination is not supported."
                )
            stub = controlblocks[0]["datablocks"][0]
            datablocks = []
            for i_block, t_v2 in enumerate(v2):
                # a block's samples run up to the next block's header, or to
                # the end of the file for the last block
                end = (
                    v2[i_block + 1]["block_start"]
                    if i_block + 1 < len(v2)
                    else filesize
                )
                n_rows, remainder = divmod(
                    end - t_v2["datastart"], (t_v2["n_channels"] + 1) * 2
                )
                if (
                    t_v2["n_samples"] == 0
                    or remainder != 0
                    or n_rows != t_v2["n_samples"]
                ):
                    raise ValueError(
                        f"File {fname} has an extended channel table but the "
                        f"stored duration of block {i_block} "
                        f"({t_v2['n_samples']} samples) does not match its "
                        f"waveform region ({n_rows} samples, {remainder} "
                        "bytes left over); the file is truncated, still "
                        "recording, or uses an unsupported layout."
                    )
                v2_channels = []
                for i_ch in t_v2["channels"]:
                    if i_ch >= len(_chan_labels):  # indices reach 323 on real files
                        _chan_labels.extend(  # extend the labels as for .21E
                            ["UNK"] * (i_ch - len(_chan_labels) + 1)
                        )
                    v2_channels.append(_chan_labels[i_ch])
                t_datablock = dict(stub)
                t_datablock["address"] = t_v2["block_start"]
                t_datablock["n_channels"] = t_v2["n_channels"]
                t_datablock["channels"] = v2_channels
                t_datablock["ch_indices"] = list(t_v2["channels"])
                t_datablock["sfreq"] = t_v2["sfreq"]
                t_datablock["n_samples"] = t_v2["n_samples"]
                t_datablock["duration"] = t_v2["n_samples"] * 10 // t_v2["sfreq"]
                t_datablock["datastart"] = t_v2["datastart"]
                datablocks.append(t_datablock)
            controlblocks[0]["datablocks"] = datablocks
            controlblocks[0]["n_datablocks"] = len(datablocks)
            logger.info(
                f"Reading EEG-1200A extended channel table: "
                f"{len(datablocks)} waveform block(s), "
                f"{datablocks[0]['n_channels']} channels, "
                f"{sum(t['n_samples'] for t in datablocks)} samples"
            )

    # Now check that every data block has the same channels and sfreq
    chans = []
    sfreqs = []
    nsamples = []
    for t_ctl in header["controlblocks"]:
        for t_dtb in t_ctl["datablocks"]:
            chans.append(t_dtb["channels"])
            sfreqs.append(t_dtb["sfreq"])
            nsamples.append(t_dtb["n_samples"])
    for i_elem in range(1, len(chans)):
        if chans[0] != chans[i_elem]:
            raise ValueError("Channel names in datablocks do not match")
        if sfreqs[0] != sfreqs[i_elem]:
            raise ValueError("Sample frequency in datablocks do not match")
    header["ch_names"] = chans[0]
    header["ch_indices"] = header["controlblocks"][0]["datablocks"][0]["ch_indices"]
    header["sfreq"] = sfreqs[0]
    header["n_samples"] = np.sum(nsamples)

    # TODO: Support more than one controlblock and more than one datablock
    if header["n_ctlblocks"] != 1:
        raise NotImplementedError(
            "I dont know how to read more than one "
            "control block for this type of file :("
        )
    if header["controlblocks"][0]["n_datablocks"] > 1:  # ty: ignore[unsupported-operator]
        # Multiple blocks, check that they all have the same kind of data
        datablocks = header["controlblocks"][0]["datablocks"]
        block_0 = datablocks[0]
        for t_block in datablocks[1:]:
            if block_0["n_channels"] != t_block["n_channels"]:
                raise ValueError(
                    "Cannot read NK file with different number of channels "
                    "in each datablock"
                )
            if block_0["channels"] != t_block["channels"]:
                raise ValueError(
                    "Cannot read NK file with different channels in each datablock"
                )
            if block_0["sfreq"] != t_block["sfreq"]:
                raise ValueError(
                    "Cannot read NK file with different sfreq in each datablock"
                )

    return header, _chan_labels


def _read_event_log_block(fid, t_block, version):
    empty_logs = np.empty(0, dtype="|S45")

    fid.seek(0x92 + t_block * 20)
    data = np.fromfile(fid, np.uint32, 1)
    if data.size == 0 or data[0] == 0:
        return empty_logs
    t_blk_address = data[0]

    fid.seek(t_blk_address + 0x1)
    data = np.fromfile(fid, "|S16", 1).astype("U16")
    if data.size == 0 or data[0] != version:
        warn(f"Event log version mismatch: expected '{version}', got '{data}'")

    fid.seek(t_blk_address + 0x12)
    data = np.fromfile(fid, np.uint8, 1)
    if data.size == 0:
        return empty_logs
    n_logs = data[0]

    fid.seek(t_blk_address + 0x14)
    return np.fromfile(fid, "|S45", n_logs)


def _parse_event_log(event_log):
    t_desc = event_log[:20]
    hour, minute, second = (
        int(event_log[20:22]),
        int(event_log[22:24]),
        int(event_log[24:26]),
    )
    t_onset = hour * 3600 + minute * 60 + second
    return t_desc, t_onset


def _parse_sub_event_log(sub_event_log):
    t_sub_desc = sub_event_log[:20]
    t_sub_onset = int(sub_event_log[24:30]) / 1e6
    return t_sub_desc, t_sub_onset


def _read_nihon_annotations(fname, encoding="utf-8"):
    fname = _ensure_path(fname)
    log_fname = _sibling(fname, ".LOG")
    if not log_fname.exists():
        warn("No LOG file exists. Annotations will not be read")
        return dict(onset=[], duration=[], description=[])
    logger.info("Found LOG file, reading events.")
    with open(log_fname) as fid:
        version = np.fromfile(fid, "|S16", 1).astype("U16")[0]
        if version not in _valid_headers:
            raise ValueError(f"Not a valid Nihon Kohden LOG file ({version})")

        fid.seek(0x91)
        n_logblocks = np.fromfile(fid, np.uint8, 1)[0]
        all_onsets = []
        all_descriptions = []
        may_have_sub_blocks = n_logblocks <= 21
        for t_block in range(n_logblocks):
            t_logs = _read_event_log_block(fid, t_block, version)
            t_sub_logs = None
            if may_have_sub_blocks:
                t_sub_logs = _read_event_log_block(fid, t_block + 22, version)

            for li, t_log in enumerate(t_logs):
                t_desc, t_onset = _parse_event_log(t_log)
                if t_sub_logs is not None and t_sub_logs.size == t_logs.size:
                    t_sub_desc, t_sub_onset = _parse_sub_event_log(t_sub_logs[li])
                    t_desc += t_sub_desc
                    t_onset += t_sub_onset

                t_desc = t_desc.rstrip(b"\x00")
                try:
                    t_desc = t_desc.decode(encoding)
                except UnicodeDecodeError:
                    warn(f"Could not decode log as {encoding}")
                    continue

                all_onsets.append(t_onset)
                all_descriptions.append(t_desc)

        annots = dict(
            onset=all_onsets,
            duration=[0] * len(all_onsets),
            description=all_descriptions,
        )
    return annots


def _map_ch_to_type(ch_name):
    ch_type_pattern = OrderedDict(
        [("stim", ("Mark",)), ("misc", ("DC", "NA", "Z", "$")), ("bio", ("X",))]
    )
    for key, kinds in ch_type_pattern.items():
        if any(kind in ch_name for kind in kinds):
            return key
    return "eeg"


def _map_ch_to_specs(ch_idx):
    """Get the physical range and unit of a channel from its electrode index.

    The electrode index is the position of the channel in the ``.21E``
    electrode table. The file stores this index for each channel. This
    function does not look up the unit by channel name. Names in that
    table are not unique, because blank and repeated labels occur in real
    recordings. A lookup by name can return the wrong electrode, and so
    the wrong unit, which is a 1000x error.
    """
    unit_mult = 1e-3
    phys_min = -12002.9
    phys_max = 12002.56
    dig_min = -32768
    if (ch_idx < 42 or ch_idx > 73) and ch_idx not in [76, 77]:
        unit_mult = 1e-6
        phys_min = -3200
        phys_max = 3199.902
    t_range = phys_max - phys_min
    cal = t_range / 65535
    offset = phys_min - (dig_min * cal)

    out = dict(
        unit=unit_mult,
        phys_min=phys_min,
        phys_max=phys_max,
        dig_min=dig_min,
        cal=cal,
        offset=offset,
    )
    return out


@fill_doc
class RawNihon(BaseRaw):
    """Raw object from a Nihon Kohden EEG file.

    Parameters
    ----------
    fname : path-like
        Path to the Nihon Kohden data ``.eeg`` file.
    preload : bool
        If True, all data are loaded at initialization.
    %(encoding_nihon)s

        .. versionadded:: 1.11
    %(verbose)s

    See Also
    --------
    mne.io.Raw : Documentation of attributes and methods.
    """

    @verbose
    def __init__(self, fname, preload=False, *, encoding="utf-8", verbose=None):
        fname = _check_fname(fname, "read", True, "fname")
        data_name = fname.name
        logger.info(f"Loading {data_name}")

        header, _ = _read_nihon_header(fname)
        metadata = _read_nihon_metadata(fname)

        # n_chan = len(header['ch_names']) + 1
        sfreq = header["sfreq"]
        # data are multiplexed int16
        ch_names = header["ch_names"]
        ch_types = [_map_ch_to_type(x) for x in ch_names]

        info = create_info(ch_names, sfreq, ch_types)
        n_samples = header["n_samples"]

        if "meas_date" in metadata:
            with info._unlock():
                info["meas_date"] = metadata["meas_date"]

        # units come from the electrode index, not the name (names are not unique)
        chs = [_map_ch_to_specs(idx) for idx in header["ch_indices"]]
        cal = np.array([x["cal"] for x in chs], float)[:, np.newaxis]
        offsets = np.array([x["offset"] for x in chs], float)[:, np.newaxis]
        gains = np.array([x["unit"] for x in chs], float)[:, np.newaxis]

        raw_extras = dict(cal=cal, offsets=offsets, gains=gains, header=header)
        # Cache-sized blocks are 1.8x faster on a 106 MB file.
        for datablock in header["controlblocks"][0]["datablocks"]:
            datablock["max_block_samples"] = max(
                1, 1024**2 // 2 // (datablock["n_channels"] + 1)
            )
        for i_ch, t_chs in enumerate(chs):
            t_range = t_chs["phys_max"] - t_chs["phys_min"]
            info["chs"][i_ch]["range"] = t_range
            info["chs"][i_ch]["cal"] = 1 / t_range

        super().__init__(
            info,
            preload=preload,
            last_samps=(n_samples - 1,),
            filenames=[fname.as_posix()],
            orig_format="short",
            raw_extras=[raw_extras],
        )

        # Get annotations from LOG file
        annots = _read_nihon_annotations(fname, encoding)

        # Annotate acquisition skips
        controlblock = header["controlblocks"][0]
        cur_sample = 0
        if controlblock["n_datablocks"] > 1:
            for i_block in range(controlblock["n_datablocks"] - 1):
                t_block = controlblock["datablocks"][i_block]
                cur_sample = cur_sample + t_block["n_samples"]
                cur_tpoint = (cur_sample - 0.5) / t_block["sfreq"]
                # Add annotations as in append raw
                annots["onset"].append(cur_tpoint)
                annots["duration"].append(0.0)
                annots["description"].append("BAD boundary")
                annots["onset"].append(cur_tpoint)
                annots["duration"].append(0.0)
                annots["description"].append("EDGE boundary")

        annotations = Annotations(**annots, orig_time=info["meas_date"])
        self.set_annotations(annotations)

    def _read_segment_file(self, data, idx, fi, start, stop, cals, mult):
        """Read a chunk of raw data."""
        # For now we assume one control block
        header = self._raw_extras[fi]["header"]

        # Get the original cal, offsets and gains
        cal = self._raw_extras[fi]["cal"]
        offsets = self._raw_extras[fi]["offsets"]
        gains = self._raw_extras[fi]["gains"]

        # get the right datablock
        datablocks = header["controlblocks"][0]["datablocks"]
        ends = np.cumsum([t["n_samples"] for t in datablocks])

        start_block = np.where(start < ends)[0][0]
        stop_block = np.where(stop <= ends)[0][0]

        if start_block != stop_block:
            # Recursive call for each block independently. `ends` holds the
            # absolute sample index one past each block, so a block supplies
            # samples up to its own end or to the end of the request,
            # whichever comes first.
            new_start = start
            sample_start = 0
            for t_block_idx in range(start_block, stop_block + 1):
                new_stop = min(stop, int(ends[t_block_idx]))
                samples_to_read = new_stop - new_start
                sample_stop = sample_start + samples_to_read

                self._read_segment_file(
                    data[:, sample_start:sample_stop],
                    idx,
                    fi,
                    new_start,
                    new_stop,
                    cals,
                    mult,
                )

                # Update variables for next loop
                sample_start = sample_stop
                new_start = new_stop
        else:
            datablock = datablocks[start_block]

            n_channels = datablock["n_channels"] + 1
            datastart = datablock["datastart"]

            # Compute start offset based on the beginning of the block
            rel_start = start
            if start_block != 0:
                rel_start = start - ends[start_block - 1]
            start_offset = datastart + rel_start * n_channels * 2

            # Decode a few MB at a time: each step below builds a temporary the
            # size of the block, so reading the whole request at once pushes
            # them all out of cache.
            n_times = stop - start
            n_block = datablock["max_block_samples"]
            with open(self.filenames[fi], "rb") as fid:
                fid.seek(start_offset)
                for sample_start in range(0, n_times, n_block):
                    n_read = min(n_block, n_times - sample_start)
                    block_data = np.fromfile(fid, "<u2", n_read * n_channels) + 0x8000
                    block_data = block_data.astype(np.int16)
                    block_data = block_data.reshape(n_channels, -1, order="F")
                    block_data = block_data[:-1] * cal  # cast to float64
                    block_data += offsets
                    block_data *= gains
                    data_view = data[:, sample_start : sample_start + n_read]
                    _mult_cal_one(data_view, block_data, idx, cals, mult)
