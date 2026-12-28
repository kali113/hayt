#!/usr/bin/env python3
"""Generates tiny real RDNA2 VS+PS DXBC/XDAT/XBCH/FSSM shader containers as C byte arrays.
Uses only our minimal 3-instruction pass-through VS and 7-instruction root-constant PS."""
import struct, zlib, hashlib, os

XDAT_OFFSET = 0x18
KIND_NATIVE = 0x0D
XBCH_VERSION = 3
FSSM_VERSION = 0x101
FSSM_HEADER = 0x10
GRAPHICS_SLOT_COUNT = 6
SLOT_VS = 0x28
SLOT_PS = 0x30
SLOT_CS = 0x60
ALL_SLOTS = [0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x48, 0x60]
ABSENT = 0xDEADBEEFDEADBEEF
RECORD_SIZE = 0x54
RECORD_FLAGS = 0x14
FLAG_WAVE32 = 1 << 5
RECORD_LAYOUT = 0x28
RECORD_USED = 0x30
RECORD_COUNTS = 0x38
RECORD_REGS = 0x50
ENTRY_SIZE = 20

VS_INPUTS = 0x24
VS_INPUT_COUNT = 0xC4
PS_PATCHES = 0x14C
MRTS = 8
PATCH_BYTES = 4 + 10 * 10 * 4
STAGE_DATA = PS_PATCHES + MRTS * PATCH_BYTES


def pad4(b: bytes) -> bytes:
    rem = len(b) % 4
    return b + (b"\x00" * (4 - rem) if rem else b"")


def sig_part(semantic: str, sys_value: int) -> bytes:
    b = bytearray()
    b += struct.pack("<II", 1, 8)
    b += struct.pack("<IIIIII", 0, 40, 0, sys_value, 3, 0)
    b += bytes([0x0F, 0x0F, 0, 0])
    b += struct.pack("<I", 0)
    b += semantic.encode("ascii") + b"\x00"
    return pad4(bytes(b))


def empty_stage_data() -> bytes:
    data = bytearray(STAGE_DATA)
    for mrt in range(MRTS):
        at = PS_PATCHES + mrt * PATCH_BYTES
        data[at : at + 4] = struct.pack("<I", 0xFFFFFFFF)
    return bytes(data)


def make_fssm(stage_slot: int, code: bytes, vgprs: int, wave32: bool, layout_entries=(), vs_inputs=()) -> bytes:
    payload = bytearray(struct.pack("<Q", GRAPHICS_SLOT_COUNT))
    payload.extend(b"\x00" * (SLOT_CS + 8 - len(payload)))
    for s in ALL_SLOTS:
        payload[s : s + 8] = struct.pack("<Q", ABSENT)

    record = len(payload)
    payload[stage_slot : stage_slot + 8] = struct.pack("<Q", record)

    stage_data = bytearray(empty_stage_data())
    if vs_inputs:
        for i, (usage, row, mask, vgpr) in enumerate(vs_inputs):
            at = VS_INPUTS + i * 5
            stage_data[at : at + 5] = bytes([usage, row, mask, vgpr, 0])
        stage_data[VS_INPUT_COUNT : VS_INPUT_COUNT + 4] = struct.pack("<I", len(vs_inputs))

    layout_bytes = bytearray()
    for (root_raw, table_off, sgprs, base_reg, user_data, slot) in layout_entries:
        layout_bytes += struct.pack("<IIIIBBH", root_raw, table_off, sgprs, base_reg, user_data, slot, 0)

    layout_at = record + RECORD_SIZE + len(stage_data) + len(code)
    code_at = record + RECORD_SIZE + len(stage_data)

    rec = bytearray(RECORD_SIZE)
    rec[0:8] = struct.pack("<Q", code_at)
    rec[8:16] = struct.pack("<Q", len(code))
    rec[RECORD_FLAGS : RECORD_FLAGS + 4] = struct.pack("<I", FLAG_WAVE32 if wave32 else 0)
    if layout_entries:
        rec[RECORD_LAYOUT : RECORD_LAYOUT + 8] = struct.pack("<Q", layout_at)
        rec[RECORD_COUNTS : RECORD_COUNTS + 4] = struct.pack("<I", len(layout_entries))
    rec[RECORD_REGS : RECORD_REGS + 4] = struct.pack("<I", vgprs | (31 << 20))

    payload.extend(rec)
    payload.extend(stage_data)
    payload.extend(code)
    payload.extend(layout_bytes)

    out = bytearray(b"FSSM")
    out += struct.pack("<IQ", FSSM_VERSION, len(payload))
    out += payload
    return bytes(out)


def make_xbch(unpacked: bytes) -> bytes:
    stream = zlib.compress(unpacked, 6)
    return b"XBCH" + struct.pack("<IQQ", XBCH_VERSION, len(stream), len(unpacked)) + stream


def make_dxil_part(blobs) -> bytes:
    out = bytearray(XDAT_OFFSET)
    out += b"XDAT"
    out += struct.pack("<II", len(blobs), 0x24)
    offset = len(out) + 12 * len(blobs)
    for kind, blob in blobs:
        out += struct.pack("<III", kind, offset, len(blob))
        offset += len(blob)
    for _, blob in blobs:
        out += blob
    return bytes(out)


def make_dxbc(parts) -> bytes:
    header_size = 32 + 4 * len(parts)
    offsets = []
    cur = header_size
    body = bytearray()
    for fourcc, data in parts:
        offsets.append(cur)
        body += fourcc + struct.pack("<I", len(data)) + data
        cur += 8 + len(data)
    total = header_size + len(body)
    out = bytearray(b"DXBC")
    out += b"\x00" * 16
    out += struct.pack("<III", 1, total, len(parts))
    for off in offsets:
        out += struct.pack("<I", off)
    out += body
    out[4:20] = hashlib.md5(out[20:]).digest()
    return bytes(out)


def fmt_c_array(name: str, data: bytes) -> str:
    lines = [f"static const unsigned char {name}[] = {{"]
    for i in range(0, len(data), 16):
        chunk = ", ".join(f"0x{b:02x}" for b in data[i : i + 16])
        lines.append(f"    {chunk},")
    lines.append("};")
    lines.append(f"static const unsigned int {name}_len = {len(data)};")
    return "\n".join(lines)


def main():
    vs_code = struct.pack("<3I", 0xF80008CF, 0x07060504, 0xBF810000)
    vs_fssm = make_fssm(SLOT_VS, vs_code, vgprs=8, wave32=False, vs_inputs=[(6, 0, 0xF, 4)])
    vs_dxil = make_dxil_part([(KIND_NATIVE, make_xbch(vs_fssm))])
    vs_dxbc = make_dxbc([
        (b"ISG1", sig_part("POSITION", 0)),
        (b"OSG1", sig_part("SV_Position", 1)),
        (b"DXIL", vs_dxil),
    ])

    ps_code = struct.pack(
        "<7I",
        0x7E080200,  # v_mov_b32 v4, s0
        0x7E0A0201,  # v_mov_b32 v5, s1
        0x7E0C0202,  # v_mov_b32 v6, s2
        0x7E0E0203,  # v_mov_b32 v7, s3
        0xF800180F,
        0x07060504,  # exp mrt0, v4, v5, v6, v7 done vm
        0xBF810000,  # s_endpgm
    )
    # RootType::Constants == 0, sgprs=4, base_reg=0, user_data=0, slot=0
    ps_fssm = make_fssm(SLOT_PS, ps_code, vgprs=8, wave32=False, layout_entries=[(0, 0, 4, 0, 0, 0)])
    ps_dxil = make_dxil_part([(KIND_NATIVE, make_xbch(ps_fssm))])
    ps_dxbc = make_dxbc([
        (b"ISG1", sig_part("SV_Position", 1)),
        (b"OSG1", sig_part("SV_Target", 64)),
        (b"DXIL", ps_dxil),
    ])

    out_path = os.path.join(os.path.dirname(__file__), "rdna2_shaders.h")
    with open(out_path, "w") as f:
        f.write("/* Auto-generated by gen_rdna2_shaders.py — minimal RDNA2 VS + PS DXBC containers. */\n")
        f.write(fmt_c_array("k_vs_dxbc", vs_dxbc) + "\n\n")
        f.write(fmt_c_array("k_ps_dxbc", ps_dxbc) + "\n")
    print(f"Wrote {out_path}: vs={len(vs_dxbc)} bytes, ps={len(ps_dxbc)} bytes")


if __name__ == "__main__":
    main()
