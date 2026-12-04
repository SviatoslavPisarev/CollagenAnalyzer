"""Write small synthetic ND2 (version 3) files for tests.

Used to check the iPad annotator's own ND2 reader (annotator/nd2.js) against the `nd2` package that the
desktop app uses. The layout follows the `nd2` package's reader: a file signature chunk, named chunks
(magic 0x0ABECEDA, name length, data length, name, data), a chunk map, and the 40-byte trailer.
Metadata is in Nikon's "CLX lite variant" binary encoding.
"""
import struct
import zlib

import numpy as np

MAGIC = 0x0ABECEDA


# ---------------------------------------------------------------- CLX lite variant encoder
def _name(t, name):
    n = (name + "\0").encode("utf-16-le")
    return bytes([t, len(n) // 2]) + n


def lv(name, value):
    """One item. dict -> LEVEL, list -> LEVEL of unnamed items, bool, int (uint32), float, str, bytes."""
    if isinstance(value, dict) or isinstance(value, list):
        items = value.items() if isinstance(value, dict) else [("", v) for v in value]
        children = b"".join(lv(k, v) for k, v in items)
        head = _name(11, name)
        length = len(head) + 12 + len(children)
        return head + struct.pack("<IQ", len(items), length) + children + b"\0" * (8 * len(items))
    if isinstance(value, bool):
        return _name(1, name) + bytes([value])
    if isinstance(value, Int64):
        return _name(5, name) + struct.pack("<Q", int(value))
    if isinstance(value, int):
        return _name(3, name) + struct.pack("<I", value)
    if isinstance(value, float):
        return _name(6, name) + struct.pack("<d", value)
    if isinstance(value, str):
        return _name(8, name) + (value + "\0").encode("utf-16-le")
    if isinstance(value, (bytes, bytearray)):
        return _name(9, name) + struct.pack("<Q", len(value)) + bytes(value)
    raise TypeError(type(value))


class Int64(int):
    pass


def compressed(inner):
    return bytes([76, 0]) + b"\0" * 10 + zlib.compress(inner)


# ---------------------------------------------------------------- file
def _chunk(name, data, name_len=None):
    nb = name.encode("ascii")
    name_len = name_len or len(nb)
    nb = nb + b"\0" * (name_len - len(nb))
    return struct.pack("<IIQ", MAGIC, name_len, len(data)) + nb + data


def write_nd2(path, frames, loops, px=0.1, z_step=0.5, comp=1, bits=16, lossless=False, pad=0,
              compress_meta=False):
    """frames: array (n_seq, H, W, comp) in sequence order (outer loop slowest).
    loops: list of (type, count[, extra]) outermost first; type 1 T, 2 XY, 4 Z, 8 NE-time.
    For XY an extra dict {"valid": [..]}; for NE-time {"periods": [counts], "valid": [..]}."""
    frames = np.asarray(frames)
    n, h, w = frames.shape[:3]
    dt = np.uint8 if bits == 8 else np.uint16
    bypc = 1 if bits == 8 else 2
    width_bytes = w * comp * bypc + pad
    out = bytearray(_chunk("ND2 FILE SIGNATURE CHUNK NAME01!", b"Ver3.0".ljust(64, b"\0")))
    out += b"\0" * (4096 - len(out))
    cmap = []

    def add(name, data, name_len=None, align=True):
        nonlocal out
        cmap.append((name, len(out), len(data)))
        out += _chunk(name, data, name_len)
        if align and len(out) % 4096:
            out += b"\0" * (4096 - len(out) % 4096)

    for i in range(n):
        img = frames[i].astype(dt).reshape(h, w * comp).tobytes()
        if pad:
            rows = [img[r * w * comp * bypc:(r + 1) * w * comp * bypc] + b"\0" * pad for r in range(h)]
            img = b"".join(rows)
        data = zlib.compress(img) if lossless else img
        add(f"ImageDataSeq|{i}!", struct.pack("<d", i * 100.0) + data, name_len=4072)

    attrs = lv("SLxImageAttributes", dict(
        uiWidth=w, uiWidthBytes=width_bytes, uiHeight=h, uiComp=comp, uiBpcInMemory=bits,
        uiBpcSignificant=12 if bits == 16 else 8, uiSequenceCount=n, uiTileWidth=w, uiTileHeight=h,
        eCompression=0 if lossless else 2, dCompressionParam=0.0, ePixelType=1, uiVirtualComponents=comp))
    add("ImageAttributesLV!", attrs)

    def level(i):
        if i >= len(loops):
            return None
        t, count, *extra = loops[i]
        extra = extra[0] if extra else {}
        exp = dict(eType=t)
        if t == 4:
            exp["uLoopPars"] = dict(uiCount=count, dZStep=z_step, dZLow=0.0, dZHigh=z_step * (count - 1),
                                    dZHome=0.0, bZInverted=False, iType=1)
        elif t == 1:
            exp["uLoopPars"] = dict(uiCount=count, dStart=0.0, dPeriod=1000.0, dDuration=0.0)
        elif t == 2:
            pts = [dict(dPosX=float(k), dPosY=0.0, dPosZ=0.0, dPFSOffset=-1.0) for k in range(count)]
            exp["uLoopPars"] = dict(bUseZ=False, bRelativeXY=False, Points=pts, uiCount=count)
            if "valid" in extra:
                exp["pItemValid"] = bytes(extra["valid"])
        elif t == 8:
            per = extra["periods"]
            exp["uLoopPars"] = dict(uiCount=len(per), pPeriod=[dict(uiCount=c, dStart=0.0, dPeriod=1000.0,
                                                                     dDuration=0.0) for c in per],
                                    pPeriodValid=bytes(extra.get("valid", [1] * len(per))))
        nxt = level(i + 1)
        if nxt is not None:
            exp["ppNextLevelEx"] = [nxt]
        return exp

    exp = lv("SLxExperiment", level(0) or dict(eType=0))
    add("ImageMetadataLV!", compressed(exp) if compress_meta else exp)
    meta = lv("SLxPictureMetadata", dict(
        dCalibration=px, bCalibrated=True, dObjectiveMag=60.0, dObjectiveNA=1.4,
        sPicturePlanes=dict(uiCount=comp, uiCompCount=comp, sPlaneNew={f"a{c}": dict(   # one channel per component
            uiCompCount=1, uiColor=0xFFFFFF, sDescription=f"ch{c}", sizeObjFullName="obj",
            pFluorescentProbe=dict(
                m_ExcitationSpectrum=dict(uiCount=1, pPoint=[dict(dWavelength=488.0, dTValue=1.0, eType=1)]),
                m_EmissionSpectrum=dict(uiCount=1, pPoint=[dict(dWavelength=488.0, dTValue=1.0, eType=1)])))
            for c in range(comp)})))
    add("ImageMetadataSeqLV|0!", meta)
    add("ImageCalibrationLV|0!", lv("SLxCalibration", dict(dCalibration=px, bCalibrated=True)))

    # chunk map + trailer
    sig = b"ND2 CHUNK MAP SIGNATURE 0000001!"
    body = b"".join(nm.encode() + struct.pack("<QQ", off, size) for nm, off, size in cmap)
    body += sig + struct.pack("<QQ", 0, 0)
    loc = len(out)
    out += _chunk("ND2 FILEMAP SIGNATURE NAME 0001!", body)
    out += sig + struct.pack("<Q", loc)
    with open(path, "wb") as f:
        f.write(out)
    return path
